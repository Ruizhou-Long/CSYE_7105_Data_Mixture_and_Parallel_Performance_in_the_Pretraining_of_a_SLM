#!/usr/bin/env python3
"""
label_topics.py -- give every document a topic: the 24 WebOrganizer topics (classifier WebOrganizer/TopicClassifier, on GPUs), and what goes around it.

  python label_topics.py dask ...    the labeling of the whole corpus, scheduled by Dask over several GPU workers; writes one small .npz per task and a Dask report
  python label_topics.py merge ...   the label files -> one labels_all.npz (file, row, top-1 topic, probabilities) next to topics.json
  python label_topics.py stats ...   statistics of the labeling run (throughput, topic shares, agreement checks)

Every definition below was moved UNCHANGED from label_topics.py, dask_label.py, merge_labels.py and labeling_stats.py (the move was checked against the original scripts, see the README). The only edits:
the three main() functions are dask_main, merge_main and stats_main and take their --help text from the _DOC_* strings at the end; the functions of the old
label_topics module that dask_label.py used as LT.<name> are now called directly; load() of merge_labels.py is load_labels(). Left out: the old command line of
label_topics.py (it read the jsonl parts of sample_docs.py, a script that no longer exists; the dask command replaced it) and its function read_docs.
"""
import argparse
import copy
import glob
import json
import os
import random
import socket
import sys
import threading
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq


# ----------------------------------------------------------------------------------------------------------
# the library: the classifier, how a document is fed to it, the prediction
# ----------------------------------------------------------------------------------------------------------


MODEL = "WebOrganizer/TopicClassifier"


def to_page(d):
    return f"{d['url']}\n\n{d['text']}"


def predict(model_fn, input_ids, batch_size):
    """input_ids: list of token-id lists. model_fn(list of token-id lists) -> numpy probabilities (batch x classes).
    Documents are processed in order of length (less padding) and returned in the original order."""
    n = len(input_ids)
    order = sorted(range(n), key=lambda i: len(input_ids[i]))
    out = None
    for s in range(0, n, batch_size):
        idx = order[s:s + batch_size]
        p = model_fn([input_ids[i] for i in idx])
        if out is None:
            out = np.zeros((n, p.shape[1]), dtype=np.float16)
        out[idx] = p.astype(np.float16)
    return out


README_PAGE = "http://www.example.com\n\nHow to build a computer from scratch? Here are the components you need..."


def rebuild_buffers(model):
    """transformers 5 builds a model on the 'meta' device and fills in only the weights that are in the checkpoint.
    Buffers that are NOT in the checkpoint (position ids, rotary inv_freq, ...) stay uninitialised for this older
    remote code, which gave position ids like -66146619542077441 and an IndexError. Fix: build a fresh model the
    normal way (real buffers) and copy ITS buffers into the loaded model. Returns (copied, not matched)."""
    from transformers import AutoModelForSequenceClassification
    cfg = copy.deepcopy(model.config)
    fresh = AutoModelForSequenceClassification.from_config(cfg, trust_remote_code=True)
    fresh_buffers = dict(fresh.named_buffers())
    copied, missed = 0, []
    for name, buf in model.named_buffers():
        if name in fresh_buffers and fresh_buffers[name].shape == buf.shape:
            buf.data.copy_(fresh_buffers[name].data.to(buf.dtype))
            copied += 1
        else:
            missed.append(name)
    return copied, missed


def patch_missing_methods(model):
    """transformers 5 removed helpers of the old ModuleUtilsMixin that this remote code still calls
    (the first one failed with: 'NewModel' object has no attribute 'get_extended_attention_mask').
    They are added only if they are missing, so with transformers 4 nothing changes."""
    import torch

    def get_extended_attention_mask(self, attention_mask, input_shape=None, device=None, dtype=None):
        dtype = dtype or next(self.parameters()).dtype
        ext = attention_mask[:, None, None, :].to(dtype=dtype)           # [batch, 1, 1, seq]
        return (1.0 - ext) * torch.finfo(dtype).min                      # 0 where visible, very negative where padding

    def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
        if head_mask is None:
            return [None] * num_hidden_layers
        raise NotImplementedError("head_mask is not used here")

    patched = []
    for m in model.modules():
        cls = type(m)
        if cls.__name__ == "NewModel":
            for name, fn in (("get_extended_attention_mask", get_extended_attention_mask), ("get_head_mask", get_head_mask)):
                if not hasattr(m, name):
                    setattr(cls, name, fn)
                    patched.append(name)
    return patched


def sanity_check(model, tok, labels):
    """The model card says this page is 'Hardware'. A wrong or garbage model fails here, before any long run."""
    import torch
    model.eval()
    ids = tok([README_PAGE], truncation=True, max_length=512)["input_ids"]
    enc = tok.pad({"input_ids": ids}, return_tensors="pt")
    with torch.no_grad():
        p = model(**enc).logits.float().softmax(-1)[0]
    top = labels[int(p.argmax())]
    if not bool(torch.isfinite(p).all()) or top != "Hardware":
        raise RuntimeError(f"model sanity check failed: the model card's example should be 'Hardware', got '{top}' "
                           f"(p={float(p.max()):.2f}). Uninitialised buffers? run debug_model.py. "
                           f"(set SKIP_MODEL_SANITY=1 to skip this check)")
    print(f"model sanity check ok: the model card's example -> {top} ({float(p.max()):.2f})", flush=True)


def make_model_fn(dtype, device="cuda"):
    """Load the WebOrganizer topic classifier (fp16 or fp32, on the GPU) and return (tokenizer, fn, labels), where fn(batch of token ids) gives the
    probabilities of the 24 topics for each document."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)     # no interactive 'run custom code?' prompt
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, trust_remote_code=True, use_memory_efficient_attention=False)
    copied, missed = rebuild_buffers(model)
    print(f"buffers rebuilt: {copied} copied" + (f", not matched: {missed}" if missed else ""), flush=True)
    patched = patch_missing_methods(model)
    if patched:
        print(f"methods added for transformers 5: {patched}", flush=True)
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    if not os.environ.get("SKIP_MODEL_SANITY"):
        sanity_check(model, tok, labels)                                    # on the CPU, in fp32
    model = (model.half() if dtype == "fp16" else model.float()).to(device).eval()

    @torch.no_grad()
    def fn(batch_ids):
        """The probabilities of the 24 topics for a batch of token-id lists."""
        enc = tok.pad({"input_ids": batch_ids}, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        return model(**enc).logits.float().softmax(-1).cpu().numpy()
    return tok, fn, labels


def tokenize(tok, pages, max_len, chunk=4096):
    ids = []
    for s in range(0, len(pages), chunk):
        ids.extend(tok(pages[s:s + chunk], truncation=True, max_length=max_len)["input_ids"])
    return ids


# ----------------------------------------------------------------------------------------------------------
# python label_topics.py dask: the whole corpus over several GPU workers
# ----------------------------------------------------------------------------------------------------------


MOD = 10000
GPU_LOCK = threading.Lock()        # one thread at a time on the GPU
_MODEL = {}
_MODEL_LOCK = threading.Lock()


def get_model(dtype):
    """Load the classifier once per worker process."""
    with _MODEL_LOCK:
        if dtype not in _MODEL:
            _MODEL[dtype] = make_model_fn(dtype)
        return _MODEL[dtype]


def bucket_of(doc_id):
    return zlib.crc32(doc_id.encode("utf-8")) % MOD


def label_task(spec):
    t_start = time.time()
    name = f"{spec['mode']}_t{spec['thr']}_f{spec['fidx']:02d}_rg{spec['rg_a']:04d}-{spec['rg_b']:04d}"
    out_path = os.path.join(spec["out_dir"], "labels", name + ".npz")
    info = {"name": name, "mode": spec["mode"], "host": socket.gethostname(), "pid": os.getpid(),
            "t_start": t_start, "docs": 0, "read": 0.0, "tokenize": 0.0, "gpu_wait": 0.0, "gpu": 0.0, "write": 0.0,
            "skipped": False}
    if os.path.exists(out_path):
        info["skipped"] = True
        info["t_end"] = time.time()
        return info

    # 1) read the row groups and keep the sampled documents
    pf = pq.ParquetFile(spec["path"])
    md = pf.metadata
    row = sum(md.row_group(i).num_rows for i in range(spec["rg_a"]))
    rows, pages = [], []
    for rg in range(spec["rg_a"], spec["rg_b"]):
        for b in pf.iter_batches(batch_size=1000, row_groups=[rg], columns=["id", "url", "text"]):
            ids = b.column("id").to_pylist()
            urls = b.column("url").to_pylist()
            texts = b.column("text").to_pylist()
            for k, doc_id in enumerate(ids):
                take = bucket_of(doc_id) < spec["thr"] if spec["mode"] == "sample" else (row + k < spec["nval"])
                if take:
                    rows.append(row + k)
                    pages.append(to_page({"url": urls[k], "text": texts[k][: spec["max_chars"]]}))
            row += len(ids)
    info["read"] = time.time() - t_start

    # 2) tokenize and classify
    if pages:
        tok, fn, _ = get_model(spec["dtype"])
        t1 = time.time()
        ids = tokenize(tok, pages, spec["max_len"])
        info["tokenize"] = time.time() - t1
        n_tokens = np.array([len(x) for x in ids], dtype=np.int32)
        t2 = time.time()
        with GPU_LOCK:
            t3 = time.time()
            probs = predict(fn, ids, spec["bs"])
            info["gpu"] = time.time() - t3
        info["gpu_wait"] = t3 - t2
        p = probs.astype(np.float32)
        if not np.isfinite(p).all() or np.abs(p.sum(1) - 1).max() > 0.05:
            raise RuntimeError(f"{name}: the classifier output is not a probability distribution "
                               f"(fp16 problem? rerun with --dtype fp32)")
    else:
        probs = np.zeros((0, 24), dtype=np.float16)
        n_tokens = np.zeros(0, dtype=np.int32)

    # 3) write the result (atomic)
    t4 = time.time()
    tmp = out_path + f".tmp{os.getpid()}.npz"
    np.savez(tmp, f=np.full(len(rows), spec["fidx"], dtype=np.int16), r=np.array(rows, dtype=np.int32),
             probs=probs, n_tokens=n_tokens)
    os.replace(tmp, out_path)
    info["write"] = time.time() - t4
    info["docs"] = len(rows)
    info["tokens"] = int(n_tokens.sum())
    info["t_end"] = time.time()
    return info


def build_tasks(a):
    """Cut the corpus into tasks of a few parquet row groups: the validation documents first, then the sample (shuffled, so that a run cut short
    still covers all files). Returns the tasks, the number of validation documents and the threshold of the hash bucket that selects the sample."""
    files = sorted(glob.glob(os.path.join(a.src, "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet files in {a.src}")
    thr = int(round(a.pct * MOD / 100))
    val = np.fromfile(os.path.join(a.tokens_dir, "val.bin"), dtype=np.uint16)
    nval = int((val == 50256).sum())
    common = dict(out_dir=a.out, thr=thr, nval=nval, max_len=a.max_len, bs=a.bs, dtype=a.dtype, max_chars=a.max_chars)
    val_tasks, sample_tasks = [], []
    for fidx, path in enumerate(files):
        md = pq.ParquetFile(path).metadata
        sizes = [md.row_group(i).num_rows for i in range(md.num_row_groups)]
        if os.path.basename(path).startswith(a.val_file):
            need, n_rg = nval, 0
            while need > 0 and n_rg < len(sizes):
                need -= sizes[n_rg]
                n_rg += 1
            for s in range(0, n_rg, a.rg_per_task):
                val_tasks.append(dict(common, mode="val", path=path, fidx=fidx, rg_a=s, rg_b=min(s + a.rg_per_task, n_rg)))
        else:
            for s in range(0, len(sizes), a.rg_per_task):
                sample_tasks.append(dict(common, mode="sample", path=path, fidx=fidx, rg_a=s,
                                         rg_b=min(s + a.rg_per_task, len(sizes))))
    random.Random(0).shuffle(sample_tasks)      # finished tasks are then spread over all files, even if the run is cut short
    return val_tasks + sample_tasks, nval, thr


def summarize(results, wall, n_workers):
    """Summary of a labelling run: tasks done and skipped, documents per second, seconds in each phase, the busy fraction of the GPUs and the work of each host."""
    done = [r for r in results if not r["skipped"]]
    docs = sum(r["docs"] for r in done)
    tot = {k: sum(r[k] for r in done) for k in ("read", "tokenize", "gpu_wait", "gpu", "write")}
    per_host = {}
    for r in done:
        h = per_host.setdefault(r["host"], {"tasks": 0, "docs": 0, "gpu_seconds": 0.0})
        h["tasks"] += 1
        h["docs"] += r["docs"]
        h["gpu_seconds"] += r["gpu"]
    s = {"tasks": len(results), "tasks_run": len(done), "tasks_skipped": len(results) - len(done), "docs": docs,
         "wall_seconds": round(wall, 1), "docs_per_second": round(docs / max(wall, 1e-9), 1),
         "workers_seen": n_workers, "seconds_in_phases": {k: round(v, 1) for k, v in tot.items()},
         "gpu_busy_fraction": round(tot["gpu"] / max(wall * max(n_workers, 1), 1e-9), 3),
         "per_host": {h: {k: round(v, 1) if isinstance(v, float) else v for k, v in d.items()} for h, d in per_host.items()}}
    return s


def run_client(a):
    """Label the documents on a Dask cluster (a running scheduler, or a local one with --local): submit the tasks, collect the results as they
    finish, print the progress and save the Dask performance report."""
    from distributed import Client, LocalCluster, as_completed, performance_report
    os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    cluster = None
    if a.local:
        cluster = LocalCluster(n_workers=1, threads_per_worker=a.threads, processes=False)
        client = Client(cluster)
    else:
        client = Client(scheduler_file=a.scheduler_file)
        print(f"waiting for at least {a.min_workers} worker(s) ...", flush=True)
        client.wait_for_workers(a.min_workers, timeout=a.wait)
    print("dashboard:", client.dashboard_link, flush=True)

    tasks, nval, thr = build_tasks(a)
    if a.limit_tasks:
        tasks = tasks[: a.limit_tasks]
    n_val = sum(t["mode"] == "val" for t in tasks)
    print(f"{len(tasks)} tasks ({n_val} validation, {len(tasks) - n_val} sample), bucket threshold {thr}/{MOD} "
          f"({a.pct}%), {nval} validation documents", flush=True)

    results, workers_seen = [], 0
    t0 = time.time()
    report = a.report or os.path.join(a.out, "dask_report.html")
    with performance_report(filename=report):
        futures = client.map(label_task, tasks, pure=False, retries=2)
        for i, fut in enumerate(as_completed(futures), 1):
            results.append(fut.result())
            if i % 25 == 0 or i == len(tasks):
                workers_seen = max(workers_seen, len(client.scheduler_info()["workers"]))
                done = [r for r in results if not r["skipped"]]
                docs = sum(r["docs"] for r in done)
                el = time.time() - t0
                print(f"[{i}/{len(tasks)}] {docs:,} documents, {el:.0f} s, {docs / max(el, 1e-9):.0f} docs/s, "
                      f"{workers_seen} worker(s)", flush=True)
    wall = time.time() - t0

    summary = summarize(results, wall, workers_seen)
    summary.update(pct=a.pct, report=report, dtype=a.dtype, max_len=a.max_len, rg_per_task=a.rg_per_task)
    with open(os.path.join(a.out, "timings.json"), "w") as f:
        json.dump(sorted(results, key=lambda r: r["t_start"]), f)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    if a.local:
        client.close()
        cluster.close()
    else:
        client.shutdown()                      # stops the scheduler and the workers, so their Slurm jobs end


def run_check(a):
    """fp16 against fp32 and 512 against 2048 tokens, on 256 documents of the sample. No Dask."""
    files = sorted(glob.glob(os.path.join(a.src, "*.parquet")))
    thr = int(round(a.pct * MOD / 100))
    pf = pq.ParquetFile(files[0])
    pages = []
    for rg in range(pf.metadata.num_row_groups):
        for b in pf.iter_batches(batch_size=1000, row_groups=[rg], columns=["id", "url", "text"]):
            for doc_id, u, t in zip(b.column("id").to_pylist(), b.column("url").to_pylist(), b.column("text").to_pylist()):
                if bucket_of(doc_id) < thr:
                    pages.append(to_page({"url": u, "text": t[: a.max_chars]}))
        if len(pages) >= 256:
            break
    pages = pages[:256]
    print(f"{len(pages)} documents")
    tok, fn16, labels = make_model_fn("fp16")
    print(f"{len(labels)} topics: {labels}")
    ids = tokenize(tok, pages, a.max_len)
    t0 = time.time()
    p16 = predict(fn16, ids, a.bs).astype(np.float32)
    dt = time.time() - t0
    print(f"fp16: {len(pages) / dt:.0f} docs/s on this GPU (includes warm-up), finite: {np.isfinite(p16).all()}, "
          f"probabilities sum to 1: {np.abs(p16.sum(1) - 1).max() < 0.05}")
    _, fn32, _ = make_model_fn("fp32")
    p32 = predict(fn32, ids, a.bs).astype(np.float32)
    print(f"fp16 vs fp32: same top topic for {(p16.argmax(1) == p32.argmax(1)).mean():.1%}, "
          f"mean |p diff| {np.abs(p16 - p32).mean():.4f}")
    long_ids = tokenize(tok, pages, 2048)
    plong = predict(fn16, long_ids, max(8, a.bs // 4)).astype(np.float32)
    print(f"{a.max_len} vs 2048 tokens: same top topic for {(p16.argmax(1) == plong.argmax(1)).mean():.1%}")
    top = np.bincount(p16.argmax(1), minlength=len(labels))
    for i in np.argsort(-top)[:8]:
        print(f"  {labels[i]:<22} {top[i]}")


def dask_main():
    """Command-line entry of `label_topics.py dask`: reads the options and labels the corpus with a Dask cluster of GPU workers (see _DOC_DASK)."""
    ap = argparse.ArgumentParser(description=_DOC_DASK, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="/scratch/long.ru/project/data/fineweb-edu/sample/10BT")
    ap.add_argument("--tokens-dir", default="/scratch/long.ru/project/data/tokens")
    ap.add_argument("--out", default="/scratch/long.ru/project/work/02_topic_labeling/results")
    ap.add_argument("--pct", type=float, default=100.0)
    ap.add_argument("--rg-per-task", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-chars", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--val-file", default="013_00000")
    ap.add_argument("--scheduler-file")
    ap.add_argument("--min-workers", type=int, default=1)
    ap.add_argument("--wait", type=float, default=7200, help="seconds to wait for the first worker")
    ap.add_argument("--report", default=None)
    ap.add_argument("--limit-tasks", type=int, default=None)
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--threads", type=int, default=2, help="threads of the local worker")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return run_check(a)
    if not a.local and not a.scheduler_file:
        raise SystemExit("give --scheduler-file, or --local for a smoke test")
    run_client(a)


# ----------------------------------------------------------------------------------------------------------
# python label_topics.py merge: the label files -> labels_all.npz
# ----------------------------------------------------------------------------------------------------------


TOPICS = ['Adult', 'Art & Design', 'Software Dev.', 'Crime & Law', 'Education & Jobs', 'Hardware', 'Entertainment',
          'Social Life', 'Fashion & Beauty', 'Finance & Business', 'Food & Dining', 'Games', 'Health', 'History',
          'Home & Hobbies', 'Industrial', 'Literature', 'Politics', 'Religion', 'Science & Tech.', 'Software',
          'Sports & Fitness', 'Transportation', 'Travel']


def load_labels(path):
    z = np.load(path)
    return os.path.basename(path).startswith("val_"), z["f"], z["r"], z["probs"], z["n_tokens"]


def merge_main():
    ap = argparse.ArgumentParser(description=_DOC_MERGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="/scratch/long.ru/project/work/02_topic_labeling/results/labels")
    ap.add_argument("--out", default="/scratch/long.ru/project/work/02_topic_labeling/results/merged")
    ap.add_argument("--src", default="/scratch/long.ru/project/data/fineweb-edu/sample/10BT")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(a.labels, "*.npz")))
    print(f"{len(files)} label files", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        parts = pool.map(load_labels, files, chunksize=20)
    is_val = np.concatenate([np.full(len(p[2]), p[0]) for p in parts])
    f = np.concatenate([p[1] for p in parts]).astype(np.int8)
    r = np.concatenate([p[2] for p in parts]).astype(np.int32)
    probs = np.concatenate([p[3] for p in parts]).astype(np.float16)
    ntok = np.concatenate([p[4] for p in parts]).astype(np.int16)
    del parts
    print(f"loaded {len(r):,} documents in {time.time() - t0:.0f} s", flush=True)

    # ---- checks
    key = f.astype(np.int64) * 10**8 + r
    n_unique = len(np.unique(key))
    p32 = probs.astype(np.float32)
    finite = np.isfinite(p32).all(axis=1)
    sums = p32.sum(axis=1)
    bad_sum = int((np.abs(sums - 1) > 0.05).sum())
    print(f"duplicates (same file and row twice): {len(key) - n_unique}")
    print(f"rows with non-finite probabilities: {int((~finite).sum())}")
    print(f"rows whose probabilities do not sum to 1 (tolerance 0.05): {bad_sum}")
    print("classes in the output:", probs.shape[1], "(expected 24)")

    try:
        import pyarrow.parquet as pq
        parq = sorted(glob.glob(os.path.join(a.src, "*.parquet")))
        print("\ncoverage per parquet file (labeled documents / rows in the file):")
        for i, p in enumerate(parq):
            n_rows = pq.ParquetFile(p).metadata.num_rows
            n_lab = int((f == i).sum())
            n_val = int(((f == i) & is_val).sum())
            tag = "  (validation file: only the documents inside val.bin)" if n_val else ""
            print(f"  file {i:2d} {os.path.basename(p):18s} {n_lab:>8,} / {n_rows:>8,}  {n_lab / n_rows:6.1%}{tag}")
    except Exception as e:                                    # coverage is a convenience check
        print("coverage check skipped:", type(e).__name__, e)

    # ---- sort by (file, row), top-2 and save
    order = np.lexsort((r, f))
    f, r, probs, ntok, is_val = f[order], r[order], probs[order], ntok[order], is_val[order]
    p32 = probs.astype(np.float32)
    srt = np.argsort(-p32, axis=1)[:, :2]
    top1, top2 = srt[:, 0].astype(np.uint8), srt[:, 1].astype(np.uint8)
    idx = np.arange(len(top1))
    conf1 = p32[idx, top1].astype(np.float16)
    conf2 = p32[idx, top2].astype(np.float16)
    np.savez(os.path.join(a.out, "labels_all.npz"), f=f, r=r, top1=top1, conf1=conf1, top2=top2, conf2=conf2,
             ntok=ntok, is_val=is_val)
    np.save(os.path.join(a.out, "probs_all.npy"), probs)
    with open(os.path.join(a.out, "topics.json"), "w") as fh:
        json.dump(TOPICS, fh)

    # ---- first look
    n = len(top1)
    cnt = np.bincount(top1, minlength=24)
    print(f"\ndocuments: {n:,} ({int(is_val.sum()):,} validation)")
    print("topic shares (documents, most probable topic):")
    for i in np.argsort(-cnt):
        print(f"  {TOPICS[i]:<20} {cnt[i]:>9,}  {cnt[i] / n:6.2%}")
    c = conf1.astype(np.float32)
    print(f"\nconfidence of the top topic: mean {c.mean():.3f}, median {np.median(c):.3f}; "
          f"below 0.5: {(c < 0.5).mean():.1%}, below 0.7: {(c < 0.7).mean():.1%}")
    print("saved to", a.out)


# ----------------------------------------------------------------------------------------------------------
# python label_topics.py stats
# ----------------------------------------------------------------------------------------------------------


def stats_main():
    ap = argparse.ArgumentParser(description=_DOC_STATS, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="/scratch/long.ru/project/work/02_topic_labeling/results")
    a = ap.parse_args()
    with open(os.path.join(a.dir, "timings.json")) as f:
        recs = [r for r in json.load(f) if not r.get("skipped")]
    t0 = min(r["t_start"] for r in recs)
    t1 = max(r["t_end"] for r in recs)
    wall = t1 - t0
    docs = sum(r["docs"] for r in recs)

    workers = {}
    for r in recs:
        workers.setdefault((r["host"], r["pid"]), []).append(r)
    rows = []
    for (host, pid), rs in workers.items():
        s, e = min(x["t_start"] for x in rs), max(x["t_end"] for x in rs)
        gpu = sum(x["gpu"] for x in rs)
        d = sum(x["docs"] for x in rs)
        rows.append(dict(host=host, pid=pid, start=s - t0, end=e - t0, window=e - s, tasks=len(rs), docs=d, gpu=gpu,
                         util=gpu / (e - s), gpu_rate=d / gpu, rate=d / (e - s)))
    rows.sort(key=lambda x: x["start"])

    print(f"wall clock {wall:,.0f} s ({wall / 3600:.2f} h), {docs:,} documents, {docs / wall:,.0f} documents/s overall, "
          f"{len(recs)} tasks, {len(rows)} workers (host, process)\n")
    print(f"{'worker':>3} {'host':8} {'starts at':>10} {'ends at':>9} {'window':>8} {'tasks':>6} {'docs':>10} "
          f"{'GPU busy':>9} {'docs/s':>8} {'docs/s on GPU':>14}")
    for i, x in enumerate(rows):
        print(f"{i:>3} {x['host']:8} {x['start']:>9,.0f}s {x['end']:>8,.0f}s {x['window']:>7,.0f}s {x['tasks']:>6} "
              f"{x['docs']:>10,} {x['util']:>8.1%} {x['rate']:>8.0f} {x['gpu_rate']:>14.0f}")

    gpu_total = sum(x["gpu"] for x in rows)
    window_total = sum(x["window"] for x in rows)
    print("\nspeedup against one GPU (the same work on a single worker that is always busy):")
    print(f"  GPU seconds in total {gpu_total:,.0f} s ({gpu_total / 3600:.2f} GPU-hours)  ->  one GPU alone: about {gpu_total / 3600:.1f} h")
    print(f"  measured wall clock {wall / 3600:.2f} h  ->  speedup {gpu_total / wall:.2f}x")
    print(f"  average number of workers present: {window_total / wall:.2f}")
    print(f"  GPU busy while present: {gpu_total / window_total:.1%}   (efficiency of the whole run on 4 GPUs: "
          f"{gpu_total / (4 * wall):.1%}, lower because workers joined late)")
    ph = {k: sum(r[k] for r in recs) for k in ("read", "tokenize", "gpu_wait", "gpu", "write")}
    print("\ntime in the phases, summed over all tasks (seconds, share of the GPU time):")
    for k, v in ph.items():
        print(f"  {k:9s} {v:>10,.0f}  {v / ph['gpu']:>6.1%}")
    print("  gpu_wait is the time a task waited for the GPU lock: large = the GPU is the bottleneck (good), "
          "tokenize/read are hidden behind it by the second thread")

    # workers over time + cumulative documents
    bins = np.arange(0, wall + 300, 300)
    active = np.zeros(len(bins) - 1)
    for x in rows:
        active += ((bins[:-1] < x["end"]) & (bins[1:] > x["start"])).astype(float)
    cum = np.zeros(len(bins) - 1)
    for r in recs:
        cum[np.searchsorted(bins, r["t_end"] - t0, side="right") - 1:] += r["docs"]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
        ax[0].step(bins[:-1] / 3600, active, where="post")
        ax[0].set_xlabel("hours since start"); ax[0].set_ylabel("workers present"); ax[0].set_title("Workers over time")
        ax[1].plot(bins[:-1] / 3600, cum / 1e6)
        ax[1].set_xlabel("hours since start"); ax[1].set_ylabel("million documents labeled"); ax[1].set_title("Progress")
        fig.tight_layout()
        fig.savefig(os.path.join(a.dir, "workers_over_time.png"), dpi=130)
        print("\nsaved", os.path.join(a.dir, "workers_over_time.png"))
    except Exception as e:
        print("plot skipped:", e)

    # nvidia-smi logs (one per worker job)
    logs = sorted(glob.glob(os.path.join(a.dir, "dask", "gpu_*.csv")))
    if logs:
        print("\nnvidia-smi (sampled every 15 s):")
        for p in logs:
            util, mem = [], []
            with open(p) as fh:
                next(fh, None)
                for line in fh:
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) >= 4:
                        try:
                            util.append(float(parts[2].replace("%", "").strip()))
                            mem.append(float(parts[3].replace("MiB", "").strip()))
                        except ValueError:
                            pass
            if util:
                u = np.array(util)
                print(f"  {os.path.basename(p):28s} samples {len(u):>5}  utilization mean {u.mean():5.1f}%  "
                      f"idle (<5%) {np.mean(u < 5):5.1%}  peak memory {max(mem):,.0f} MiB")


# ----------------------------------------------------------------------------------------------------------
# the help texts of the three commands
# ----------------------------------------------------------------------------------------------------------


_DOC_DASK = """
label_topics.py dask -- label a hash sample of FineWeb-Edu with the WebOrganizer topic classifier on several GPUs,
scheduled by Dask, and write a Dask performance report.

How the work is split
    task = a few consecutive parquet row groups (--rg-per-task, 1000 documents each) of one file.
    The task itself reads those row groups, keeps the documents with crc32(id) % 10000 < 100 * pct, tokenizes, runs the
    classifier and writes ONE small .npz file. The task returns only timings. Because every task writes its own file,
    a restarted run skips the finished tasks.
    File 013_00000 is the validation file: it is NOT sampled for training. Only its first rows (the documents inside
    val.bin) are labeled, as "val" tasks.

Dask layout (one Slurm job each)
    scheduler + this client : 1 CPU job   (python label_topics.py dask ...)
    GPU workers             : 4 jobs, 1 V100 each (dask worker --scheduler-file ...), 2 threads per worker: while one
                              thread uses the GPU (a lock allows one at a time) the other reads and tokenizes the next task.

Modes
    --check        no Dask: compare fp16 with fp32 and 512 with 2048 tokens on 256 documents (run this first, 1 GPU)
    --local        a one-process Dask "cluster" in this process (smoke test inside one GPU session, has a dashboard)
    (default)      connect to a running scheduler (--scheduler-file)

Output in --out
    labels/<mode>_t<threshold>_f<file>_rg<a>-<b>.npz   f, r (file, row), probs (float16, docs x 24), n_tokens
    topics.json, timings.json, summary.json, dask_report.html
"""


_DOC_MERGE = """
label_topics.py merge -- merge the per-task label files written by label_topics.py dask, check them, and save compact arrays.

Input : <labels>/*.npz   (f, r, probs float16 [docs x 24], n_tokens), one per Dask task
Output: <out>/labels_all.npz  sorted by (file, row):
            f (int8), r (int32)            which document: parquet file index and row in that file
            top1, top2 (uint8)             most and second most probable topic
            conf1, conf2 (float16)         their probabilities
            ntok (int16)                   classifier tokens used (at most 512)
            is_val (bool)                  document of the validation file
        <out>/probs_all.npy  float16 [docs x 24], same order
        <out>/topics.json    the 24 topic names in label order
Checks printed: number of documents, duplicates, non-finite or non-normalised rows, coverage of every parquet file.
"""


_DOC_STATS = """
label_topics.py stats -- parallel-performance numbers of the Dask labeling run, from timings.json and the nvidia-smi logs.

    python label_topics.py stats --dir /scratch/long.ru/project/work/02_topic_labeling/results

timings.json has one record per Dask task: host, pid, t_start, t_end and the seconds spent reading, tokenizing, waiting
for the GPU, on the GPU, and writing. A "worker" is one (host, pid). Workers joined at different times (some GPU jobs
waited in the queue), so the run is NOT a controlled 1-2-3-4 GPU scaling experiment; this script reports what happened
and what it means.
Output: a table per worker, the speedup against one GPU, and workers_over_time.png
"""


COMMANDS = {"dask": dask_main, "merge": merge_main, "stats": stats_main}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python label_topics.py {dask|merge|stats} [options]   (python label_topics.py <command> --help)")
        sys.exit(2)
    COMMANDS[sys.argv.pop(1)]()
