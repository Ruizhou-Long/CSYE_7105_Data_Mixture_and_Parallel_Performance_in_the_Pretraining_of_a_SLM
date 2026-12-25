#!/usr/bin/env python3
"""
prep_data.py  --  download, tokenize and check FineWeb-Edu sample-10BT (GPT-2 tokens, uint16).

Sub-commands
  download   fetch sample/10BT/*.parquet from Hugging Face (run it inside an sbatch job, NOT on the login node)
  tokenize   parquet -> uint16 token shards, N worker processes
  verify     check the shards against the token_count column of the dataset
  diagnose   look at the documents whose token count differs from the dataset's token_count
  make-val   cut a ~10M-token validation file and list the training shards
  proxy-sets choose the training shards and the random validation documents of the proxy runs (not a sub-parser: python prep_data.py proxy-sets ...)

Design of `tokenize`
  * A task = (parquet file, row groups a..b, part). Small row groups are merged until a task holds about
    --docs-per-task documents; a row group larger than that is split into parts.
  * Every task writes its own file  <out>/<file stem>_rg<A>-<B>_p<PART>.bin  (uint16, one <|endoftext|> after
    every document) plus a small .json file with its statistics.
  * The content of a task's output depends only on the task, never on the number of worker processes, so
    --workers 1 and --workers 16 give byte-identical files. That is the consistency check of preprocessing.
  * Finished tasks are skipped, so a job killed by the time limit can simply be resubmitted.
  * summary.json records workers, wall-clock time, tokens/s and the CPU model: this is the serial reference
    point (--workers 1 --limit-tasks 5) and the parallel measurement.
  * --drop-list FILE.npz (arrays file_idx, row) skips those documents (exact duplicate texts, written by the
    notebook); the file number is the first three digits of the parquet name, the row counts from 0 inside the file.
"""
import argparse
import glob
import json
import math
import os
import socket
import sys
import time
from multiprocessing import Pool

import numpy as np


EOT = 50256          # GPT-2 <|endoftext|>
VOCAB = 50257
BATCH = 1000         # documents per read batch (docs-per-task must be a multiple of it)

_enc = None
_drop_key = None     # sorted keys file*10**8+row of the documents to skip (set by _init_worker)


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def _init_worker(drop_list=None):
    global _enc, _drop_key
    import tiktoken
    _enc = tiktoken.get_encoding("gpt2")
    if drop_list:
        z = np.load(drop_list)
        _drop_key = np.sort(z["file_idx"].astype(np.int64) * 10**8 + z["row"].astype(np.int64))


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def out_name(path, rg_a, rg_b, part):
    return f"{stem(path)}_rg{rg_a:04d}-{rg_b:04d}_p{part:03d}"


def atomic_write_bytes(path, writer):
    tmp = f"{path}.tmp{os.getpid()}"
    writer(tmp)
    os.replace(tmp, path)


def cmd_download(a):
    """Download the sample-10BT files of FineWeb-Edu from Hugging Face into --out and check that all 14 parquet files are there."""
    from huggingface_hub import snapshot_download
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    snapshot_download(
        repo_id="HuggingFaceFW/fineweb-edu",
        repo_type="dataset",
        local_dir=a.out,
        allow_patterns=a.pattern,
        max_workers=a.workers,
    )
    files = sorted(glob.glob(os.path.join(a.out, "sample", "10BT", "*.parquet")))
    total = sum(os.path.getsize(f) for f in files)
    print(f"downloaded {len(files)} files, {total / 1e9:.2f} GB, {time.time() - t0:.0f} s")
    if a.pattern == "sample/10BT/*" and len(files) != 14:
        print("WARNING: expected 14 parquet files in sample/10BT", file=sys.stderr)


def list_tasks(src, docs_per_task, max_files=None):
    """Cut the parquet files into tasks of about docs_per_task documents: row groups that are too big are split, small neighbours are merged."""
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(src, "*.parquet")))
    if max_files:
        files = files[:max_files]
    if not files:
        raise SystemExit(f"no parquet files found in {src}")
    tasks = []
    for f in files:
        md = pq.ParquetFile(f).metadata
        sizes = [md.row_group(i).num_rows for i in range(md.num_row_groups)]
        i = 0
        while i < len(sizes):
            if sizes[i] > docs_per_task:                       # big row group: split into parts
                for part in range(math.ceil(sizes[i] / docs_per_task)):
                    tasks.append((f, i, i + 1, part))
                i += 1
            else:                                              # small row groups: merge neighbours
                j, tot = i, 0
                while j < len(sizes) and tot + sizes[j] <= docs_per_task:
                    tot += sizes[j]
                    j += 1
                tasks.append((f, i, j, 0))
                i = j
    return tasks


def run_task(args):
    path, rg_a, rg_b, part, out_dir, docs_per_task = args
    import pyarrow.parquet as pq
    name = out_name(path, rg_a, rg_b, part)
    bin_path = os.path.join(out_dir, name + ".bin")
    meta_path = os.path.join(out_dir, name + ".json")
    if os.path.exists(bin_path) and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        meta["skipped"] = True
        return meta

    t0 = time.time()
    pf = pq.ParquetFile(path)
    split = (rg_b - rg_a == 1) and pf.metadata.row_group(rg_a).num_rows > docs_per_task
    first_batch = part * (docs_per_task // BATCH) if split else 0
    last_batch = first_batch + docs_per_task // BATCH if split else None   # exclusive
    chunks, docs, tok_wo_eot, expected, mismatch, dropped = [], 0, 0, 0, 0, 0
    # documents to skip inside this task: rows of the file, counted from 0
    fi = int(os.path.basename(path)[:3])
    first_row = sum(pf.metadata.row_group(g).num_rows for g in range(rg_a))
    dropset = set()
    if _drop_key is not None:
        n_rows = sum(pf.metadata.row_group(g).num_rows for g in range(rg_a, rg_b))
        lo, hi = np.searchsorted(_drop_key, [fi * 10**8 + first_row, fi * 10**8 + first_row + n_rows])
        dropset = set((_drop_key[lo:hi] - fi * 10**8).tolist())
    consumed = 0                                   # documents read so far from the row groups of this task
    reader = pf.iter_batches(batch_size=BATCH, row_groups=list(range(rg_a, rg_b)), columns=["text", "token_count"])
    for i, batch in enumerate(reader):
        n_b = batch.num_rows
        if i < first_batch:
            consumed += n_b
            continue
        if last_batch is not None and i >= last_batch:
            break
        texts = batch.column("text").to_pylist()
        counts = batch.column("token_count").to_pylist()
        for j, (text, cnt) in enumerate(zip(texts, counts)):
            if first_row + consumed + j in dropset:
                dropped += 1
                continue
            ids = _enc.encode_ordinary(text)
            ids.append(EOT)
            chunks.append(np.asarray(ids, dtype=np.uint16))
            docs += 1
            tok_wo_eot += len(ids) - 1
            expected += int(cnt)
            if len(ids) - 1 != int(cnt):
                mismatch += 1
        consumed += n_b
    arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint16)
    atomic_write_bytes(bin_path, lambda p: arr.tofile(p))
    meta = {
        "name": name, "file": os.path.basename(path), "rg_start": rg_a, "rg_end": rg_b, "part": part,
        "docs": docs, "tokens": int(arr.size), "tokens_wo_eot": tok_wo_eot,
        "token_count_sum": expected, "mismatch_docs": mismatch, "dropped": dropped,
        "seconds": round(time.time() - t0, 3), "host": socket.gethostname(),
    }

    def _write_meta(p):
        with open(p, "w") as fh:
            fh.write(json.dumps(meta))
    atomic_write_bytes(meta_path, _write_meta)
    meta["skipped"] = False
    return meta


def cmd_tokenize(a):
    """Tokenise the parquet files with the GPT-2 byte-pair encoding in a pool of worker processes (one task = a block of documents) and write one uint16 shard per task, with a manifest."""
    if a.docs_per_task % BATCH:
        raise SystemExit(f"--docs-per-task must be a multiple of {BATCH}")
    os.makedirs(a.out, exist_ok=True)
    tasks = list_tasks(a.src, a.docs_per_task, a.max_files)
    if a.limit_tasks:
        tasks = tasks[: a.limit_tasks]
    jobs = [(f, ra, rb, p, a.out, a.docs_per_task) for (f, ra, rb, p) in tasks]
    print(f"{len(jobs)} tasks, {a.workers} worker process(es), host {socket.gethostname()}, cpu {cpu_model()}", flush=True)

    t0 = time.time()
    done_tokens, done = 0, 0
    metas = []
    with Pool(a.workers, initializer=_init_worker, initargs=(a.drop_list,)) as pool:
        for meta in pool.imap_unordered(run_task, jobs, chunksize=1):
            metas.append(meta)
            done += 1
            done_tokens += meta["tokens"]
            if done % 10 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"[{done}/{len(jobs)}] {done_tokens / 1e6:.1f}M tokens, {el:.0f} s, {done_tokens / max(el, 1e-9) / 1e3:.0f}k tokens/s", flush=True)
    wall = time.time() - t0

    metas.sort(key=lambda m: m["name"])
    fresh = [m for m in metas if not m["skipped"]]
    with open(os.path.join(a.out, "manifest.jsonl"), "w") as f:
        for m in metas:
            f.write(json.dumps(m) + "\n")
    summary = {
        "workers": a.workers, "tasks": len(jobs), "tasks_run": len(fresh), "docs_per_task": a.docs_per_task,
        "wall_seconds": round(wall, 2),
        "docs_dropped": sum(m.get("dropped", 0) for m in fresh), "drop_list": a.drop_list,
        "tokens_run": sum(m["tokens"] for m in fresh),
        "tokens_per_second": round(sum(m["tokens"] for m in fresh) / max(wall, 1e-9), 1),
        "sum_task_seconds": round(sum(m["seconds"] for m in fresh), 2),
        "host": socket.gethostname(), "cpu": cpu_model(),
    }
    with open(os.path.join(a.out, f"summary_w{a.workers}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


def load_manifest(d):
    path = os.path.join(d, "manifest.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found; run tokenize first")
    with open(path) as f:
        return [json.loads(line) for line in f]


def cmd_verify(a):
    metas = load_manifest(a.out)
    bad = 0
    tokens = docs = expected = tok_wo = mism = 0
    for m in metas:
        p = os.path.join(a.out, m["name"] + ".bin")
        if not os.path.exists(p) or os.path.getsize(p) != 2 * m["tokens"]:
            print("size problem:", m["name"])
            bad += 1
        tokens += m["tokens"]; docs += m["docs"]; expected += m["token_count_sum"]
        tok_wo += m["tokens_wo_eot"]; mism += m["mismatch_docs"]
    print(f"shards {len(metas)}  docs {docs}  tokens incl. EOT {tokens}  tokens w/o EOT {tok_wo}")
    print(f"token_count column sum {expected}  diff {tok_wo - expected} ({(tok_wo - expected) / max(expected, 1):+.4%})")
    print(f"documents whose token count differs from the dataset's token_count: {mism} ({mism / max(docs, 1):.4%})")
    print("(informational only: in FineWeb-Edu the token_count column is not exact; tiktoken and the HF tokenizer "
          "agree with each other, see `diagnose`. Our own counts are the ones that matter.)")
    # id range check on a few shards (use --all for everything)
    names = [m["name"] for m in metas] if a.all else [m["name"] for m in metas[:3]]
    for n in names:
        arr = np.memmap(os.path.join(a.out, n + ".bin"), dtype=np.uint16, mode="r")
        if arr.size and int(arr.max()) >= VOCAB:
            print("id out of range in", n); bad += 1
    print("PROBLEMS:", bad)
    if bad:
        sys.exit(1)


def cmd_diagnose(a):
    """Compare our token counts with the dataset's token_count on the first --docs documents of one file.
    Prints the documents with the largest differences, plus simple features that may explain them."""
    import re
    import pyarrow.parquet as pq
    import tiktoken
    path = os.path.join(a.src, a.file + ".parquet")
    enc = tiktoken.get_encoding("gpt2")
    hf = None
    try:
        from tokenizers import Tokenizer
        hf = Tokenizer.from_pretrained("gpt2")
    except Exception as e:                                       # optional second opinion
        print("note: HF `tokenizers` not available (pip install tokenizers):", type(e).__name__)
    n = tk_match = hf_match = 0
    sum_chars_all = 0
    rows = []                                                    # one row per differing document
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH, columns=["text", "token_count"]):
        for text, cnt in zip(batch.column("text").to_pylist(), batch.column("token_count").to_pylist()):
            if n >= a.docs:
                break
            n += 1
            cnt = int(cnt)
            sum_chars_all += len(text)
            ours = len(enc.encode_ordinary(text))
            hf_len = len(hf.encode(text, add_special_tokens=False).ids) if hf is not None else None
            tk_match += ours == cnt
            hf_match += hf_len == cnt if hf_len is not None else 0
            if ours != cnt:
                ws = max((len(m) for m in re.findall(r"\s+", text)), default=0)
                rows.append(dict(i=n - 1, ours=ours, ds=cnt, diff=ours - cnt, hf=hf_len, chars=len(text),
                                 newlines=text.count("\n"), max_ws=ws,
                                 nonascii=sum(ord(c) > 127 for c in text), special="<|endoftext|>" in text))
        if n >= a.docs:
            break
    print(f"docs {n}: tiktoken equals token_count in {tk_match} ({tk_match / n:.2%})")
    if hf is not None:
        print(f"HF tokenizers equals token_count in {hf_match} ({hf_match / n:.2%})")
    if not rows:
        return
    diffs = [r["diff"] for r in rows]
    print(f"differing docs: {len(rows)}; diff min {min(diffs)}, max {max(diffs)}, mean {sum(diffs) / len(diffs):+.1f}")
    print(f"mean chars: differing docs {sum(r['chars'] for r in rows) / len(rows):.0f} vs all docs {sum_chars_all / n:.0f}")
    print(f"differing docs containing non-ASCII: {sum(r['nonascii'] > 0 for r in rows)}/{len(rows)}; "
          f"with a literal <|endoftext|>: {sum(r['special'] for r in rows)}; "
          f"with a whitespace run >= 8: {sum(r['max_ws'] >= 8 for r in rows)}")
    print(f"\nlargest {a.show} differences:")
    for r in sorted(rows, key=lambda r: -abs(r["diff"]))[: a.show]:
        print(f"  doc {r['i']}: ours {r['ours']}, dataset {r['ds']}, HF {r['hf']}, diff {r['diff']:+d}, chars {r['chars']}, "
              f"newlines {r['newlines']}, max whitespace run {r['max_ws']}, non-ASCII chars {r['nonascii']}")


def cmd_make_val(a):
    """Take the first --tokens tokens of the shards of the validation file as val.bin and list all the other shards in train_shards.txt."""
    metas = load_manifest(a.out)
    val_file = a.val_file
    val_shards = [m for m in metas if m["file"].startswith(val_file)]
    if not val_shards:
        raise SystemExit(f"no shards from {val_file}")
    need, parts = a.tokens, []
    for m in val_shards:
        if need <= 0:
            break
        arr = np.fromfile(os.path.join(a.out, m["name"] + ".bin"), dtype=np.uint16)
        parts.append(arr[:need]); need -= parts[-1].size
    val = np.concatenate(parts)
    val.tofile(os.path.join(a.out, "val.bin"))
    train = [m["name"] + ".bin" for m in metas if not m["file"].startswith(val_file)]
    with open(os.path.join(a.out, "train_shards.txt"), "w") as f:
        f.write("\n".join(train) + "\n")
    print(f"val.bin: {val.size} tokens from {val_file}; train shards listed: {len(train)} "
          f"({sum(m['tokens'] for m in metas if not m['file'].startswith(val_file)) / 1e9:.2f}B tokens)")


def main():
    """Command-line entry of prep_data.py: one sub-command per step (download, tokenize, verify, diagnose, make-val, proxy-sets)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download"); d.add_argument("--out", required=True); d.add_argument("--workers", type=int, default=8)
    d.add_argument("--pattern", default="sample/10BT/*", help='e.g. "sample/10BT/000_00000.parquet" to test with one file')
    d.set_defaults(fn=cmd_download)

    t = sub.add_parser("tokenize")
    t.add_argument("--src", required=True, help="folder with the parquet files, e.g. <out>/sample/10BT")
    t.add_argument("--out", required=True)
    t.add_argument("--workers", type=int, default=1)
    t.add_argument("--docs-per-task", type=int, default=20000)
    t.add_argument("--max-files", type=int, default=None)
    t.add_argument("--limit-tasks", type=int, default=None, help="only the first K tasks (serial reference point)")
    t.add_argument("--drop-list", default=None, help="npz with file_idx and row of documents to skip (exact duplicate texts)")
    t.set_defaults(fn=cmd_tokenize)

    v = sub.add_parser("verify"); v.add_argument("--out", required=True); v.add_argument("--all", action="store_true")
    v.set_defaults(fn=cmd_verify)

    g = sub.add_parser("diagnose")
    g.add_argument("--src", required=True); g.add_argument("--file", default="000_00000")
    g.add_argument("--docs", type=int, default=5000); g.add_argument("--show", type=int, default=8)
    g.set_defaults(fn=cmd_diagnose)

    m = sub.add_parser("make-val"); m.add_argument("--out", required=True)
    m.add_argument("--tokens", type=int, default=10_000_000)
    m.add_argument("--val-file", default="013_00000")
    m.set_defaults(fn=cmd_make_val)

    a = ap.parse_args()
    a.fn(a)


# ----------------------------------------------------------------------------------------------------------
# python prep_data.py proxy-sets: the training shards and the random validation documents of the proxy runs
# ----------------------------------------------------------------------------------------------------------


def load_manifest_proxy(d):
    with open(os.path.join(d, "manifest.jsonl")) as f:
        return [json.loads(line) for line in f]


def proxy_sets_main():
    ap = argparse.ArgumentParser(description=_DOC_PROXY, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens-dir", required=True)
    ap.add_argument("--cpu-shards", type=int, default=20)
    ap.add_argument("--gpu-shards", type=int, default=70)
    ap.add_argument("--val-tokens", type=int, default=10_000_000)
    ap.add_argument("--val-file", default="013_00000")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    metas = sorted(load_manifest_proxy(a.tokens_dir), key=lambda m: m["name"])
    train = [m for m in metas if not m["file"].startswith(a.val_file)]
    val = [m for m in metas if m["file"].startswith(a.val_file)]
    if a.gpu_shards > len(train) or a.cpu_shards > a.gpu_shards:
        raise SystemExit(f"need cpu-shards <= gpu-shards <= {len(train)} training shards")
    rng = np.random.default_rng(a.seed)

    # training shards: one random order; the CPU list is the first part of it, so it is a subset of the GPU list
    order = rng.permutation(len(train))
    lists = {"proxy_cpu_shards.txt": a.cpu_shards, "proxy_gpu_shards.txt": a.gpu_shards}
    per_file = {}
    for fname, k in lists.items():
        chosen = sorted(train[i]["name"] for i in order[:k])
        with open(os.path.join(a.tokens_dir, fname), "w") as f:
            f.write("\n".join(n + ".bin" for n in chosen) + "\n")
        per_file[fname] = {}
        for i in order[:k]:
            per_file[fname][train[i]["file"]] = per_file[fname].get(train[i]["file"], 0) + 1

    # validation: whole documents drawn at random from the shards of the validation file
    arrays, docs = [], []
    for si, m in enumerate(val):
        arr = np.fromfile(os.path.join(a.tokens_dir, m["name"] + ".bin"), dtype=np.uint16)
        arrays.append(arr)
        eot = np.flatnonzero(arr == EOT)
        starts = np.concatenate([[0], eot[:-1] + 1])
        docs += [(si, int(s), int(e) + 1) for s, e in zip(starts, eot)]      # a document includes its end-of-text token
    order = rng.permutation(len(docs))
    pieces, total = [], 0
    for i in order:
        si, s, e = docs[i]
        pieces.append(arrays[si][s:e])
        total += e - s
        if total >= a.val_tokens:
            break
    np.concatenate(pieces).astype(np.uint16).tofile(os.path.join(a.tokens_dir, "val_random.bin"))

    summary = dict(seed=a.seed, cpu_shards=a.cpu_shards, gpu_shards=a.gpu_shards, shards_per_file=per_file,
                   val_documents=len(pieces), val_tokens=int(total), val_documents_available=len(docs))
    with open(os.path.join(a.tokens_dir, "proxy_sets.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


_DOC_PROXY = """
prep_data.py proxy-sets -- choose the training shards and the validation documents for the proxy (CPU) and GPU runs.

Why: the first training shard comes from only 4 crawls and the first 10M tokens of the last file from only 3
different crawls (notebook chapter 5), so a run that reads "the first shard" trains and validates on different
slices of time. Here the training shards are drawn at random from all training files, and the validation
documents are drawn at random from the validation file. Everything is reproducible from --seed.

Writes into --tokens-dir:
  proxy_cpu_shards.txt   --cpu-shards random training shards (names of the .bin files, one per line)
  proxy_gpu_shards.txt   --gpu-shards random training shards (the CPU list is a subset of the GPU list)
  val_random.bin         random whole documents of the validation file, at least --val-tokens tokens (uint16)
  proxy_sets.json        what was chosen: seed, shards per file, number of validation documents and tokens
"""


if __name__ == "__main__":
    if sys.argv[1:2] == ["proxy-sets"]:          # the one command that is not a sub-parser of main()
        sys.argv.pop(1)
        proxy_sets_main()
    else:
        main()
