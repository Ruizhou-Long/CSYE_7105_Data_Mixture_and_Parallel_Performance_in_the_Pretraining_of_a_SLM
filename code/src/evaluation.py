#!/usr/bin/env python3
"""
evaluation.py -- the targets that do NOT come from the training corpus: the evaluation sets, and the scoring of trained proxy models on them.

  python evaluation.py fetch ...   download the evaluation sets (Hugging Face) as small jsonl files: ARC-Easy, ARC-Challenge, HellaSwag, PIQA, SciQ, MMLU (multiple choice),
                                 WikiText-103, AG News, IMDB, arXiv abstracts, HumanEval (text of other domains)
  python evaluation.py run ...     score model.pt files: for every multiple-choice task the bits per byte of the right answer (and the accuracy), for every text domain
                                 the bits per byte; the result is eval.json next to model.pt

The scoring functions do not depend on PyTorch; only the thin wrapper around the model does (make_logprob_fn, load_model, evaluate_model).
Every definition below was moved UNCHANGED from eval_models.py and fetch_eval_data.py (the move was checked against the original scripts, see the README); the two main() functions are now
run_main and fetch_main, load_model imports GPT from llm.py, and --help takes its text from _DOC_RUN and _DOC_FETCH.
"""
import argparse
import glob
import json
import math
import os
import pickle
import sys
import time

import numpy as np


# ----------------------------------------------------------------------------------------------------------
# the set-up: environment of the allocator, the tasks, the constants
# ----------------------------------------------------------------------------------------------------------


os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")        # batches of every length: the default allocator fragments the 32 GB and fails


MC_TASKS = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "sciq", "mmlu"]
OOD_TASKS = ["wikitext103", "ag_news", "imdb", "arxiv_abstracts", "code_humaneval"]
LN2 = math.log(2)


# ----------------------------------------------------------------------------------------------------------
# scoring (no PyTorch needed)
# ----------------------------------------------------------------------------------------------------------


def load_jsonl(path, limit=None, seed=0):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if limit and len(rows) > limit:
        rows = [rows[i] for i in sorted(np.random.default_rng(seed).choice(len(rows), limit, replace=False))]
    return rows


def build_mc_items(rows, enc, max_len):
    """One item per (question, choice): the tokens (the context cut from the LEFT so that everything fits in max_len), where the answer starts, its bytes."""
    items = []
    for q, r in enumerate(rows):
        ctx = enc.encode_ordinary(r["context"])
        for j, ch in enumerate(r["choices"]):
            cont = enc.encode_ordinary(ch)
            keep = max_len - len(cont)
            c = ctx[-keep:] if keep > 0 else []
            toks = ([50256] if not c else []) + c + cont                    # an empty context starts with the end-of-text token
            start = len(toks) - len(cont)
            items.append(dict(q=q, j=j, toks=toks[-max_len:], start=max(1, start - max(0, len(toks) - max_len)), nbytes=max(1, len(ch.encode("utf-8")))))
    return items


def aggregate_mc(rows, items, logprobs):
    """logprobs[i] = the log-probability of every token of items[i] after the first (len(toks) - 1 numbers). Returns bpb of the right answer, acc, acc_norm."""
    n_choice = [len(r["choices"]) for r in rows]
    ll = [np.zeros(n) for n in n_choice]
    nb = [np.zeros(n) for n in n_choice]
    for it, lp in zip(items, logprobs):
        ll[it["q"]][it["j"]] = float(np.sum(lp[it["start"] - 1:]))           # the answer tokens are predicted from the positions start - 1 ...
        nb[it["q"]][it["j"]] = it["nbytes"]
    bpb, acc, accn = [], [], []
    for q, r in enumerate(rows):
        y = int(r["label"])
        bpb.append(-ll[q][y] / (LN2 * nb[q][y]))
        acc.append(float(np.argmax(ll[q]) == y))
        accn.append(float(np.argmax(ll[q] / nb[q]) == y))
    return dict(n=len(rows), bpb=float(np.mean(bpb)), acc=float(np.mean(acc)), acc_norm=float(np.mean(accn)))


def token_bytes(enc, n=50304):
    """The number of bytes of every token (the end-of-text token and the padding ids count 0)."""
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if i == 50256:
            continue
        try:
            out[i] = len(enc.decode_bytes([i]))
        except Exception:
            out[i] = 0
    return out


def text_windows(texts, enc, ctx, max_tokens, tb=None):
    """Windows of ctx + 1 tokens (non-overlapping inputs) of the TEXTS PACKED into one stream with the end-of-text token between them. Returns (tokens, bytes of the predicted
    tokens): the end-of-text tokens are neither counted in the bytes nor in the loss."""
    tb = token_bytes(enc) if tb is None else tb
    stream = [50256]
    for t in texts:
        stream += enc.encode_ordinary(t) + [50256]
        if len(stream) > max_tokens + ctx + 2:
            break
    wins = []
    for a in range(0, len(stream) - ctx, ctx):
        w = stream[a:a + ctx + 1]
        if len(w) == ctx + 1 and len(wins) * ctx < max_tokens:
            wins.append((w, int(sum(tb[t] for t in w[1:] if t != 50256))))
    return wins


def aggregate_text(wins, logprobs):
    """Bits per byte of a text domain from the log-probabilities of its windows: total negative log-likelihood / (ln 2 x number of bytes). End-of-
    text tokens are not counted."""
    if not wins:
        return None
    nll, ntok = 0.0, 0
    for (w, _), lp in zip(wins, logprobs):
        keep = np.array(w[1:]) != 50256
        nll -= float(np.sum(np.asarray(lp)[keep]))
        ntok += int(keep.sum())
    nbytes = sum(b for _, b in wins)
    return dict(windows=len(wins), tokens=ntok, bpb=nll / (LN2 * nbytes), loss_per_token=nll / ntok)


def run_logprobs(seqs, logprob_fn, token_budget=16384):
    """seqs: lists of tokens. logprob_fn(list of lists) -> list of arrays (log-prob of tokens 1.. of every sequence). Sorted by length, batched by a token budget."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = [None] * len(seqs)
    i = 0
    while i < len(order):
        L = len(seqs[order[min(len(order) - 1, i)]])
        b = max(1, token_budget // max(L, 1))
        grp = order[i:i + b]
        L = max(len(seqs[k]) for k in grp)
        b = max(1, token_budget // L)
        grp = order[i:i + b]
        for k, lp in zip(grp, logprob_fn([seqs[k] for k in grp])):
            out[k] = lp
        i += len(grp)
    return out


# ----------------------------------------------------------------------------------------------------------
# the model wrapper (PyTorch)
# ----------------------------------------------------------------------------------------------------------


def make_logprob_fn(model, device):
    """Return fn(batch): the log-probability that the model gives to every next token of every sequence of the batch (fp16 on a GPU, a chunk of
    about 4,096 tokens at a time)."""
    import torch

    @torch.no_grad()
    def fn(batch):
        """Pad the batch, run the model and return, for each sequence, the log-probabilities of its tokens 2 to n."""
        L = max(len(s) for s in batch)
        x = torch.zeros(len(batch), L - 1, dtype=torch.long)
        y = torch.zeros(len(batch), L - 1, dtype=torch.long)
        for i, s in enumerate(batch):
            x[i, :len(s) - 1] = torch.tensor(s[:-1])
            y[i, :len(s) - 1] = torch.tensor(s[1:])
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):        # on a CPU node (a test) the same code runs in fp32
            lg = model.logits(x)
        B, T, V = lg.shape
        step = max(1, 4096 // T)                                                                     # about 4,096 tokens at a time in float32 (0.8 GB), not all of them (3.3 GB)
        lp = torch.cat([-torch.nn.functional.cross_entropy(lg[r:r + step].float().reshape(-1, V), y[r:r + step].reshape(-1), reduction="none").view(-1, T)
                        for r in range(0, B, step)]).cpu().numpy()
        del lg
        return [lp[i, :len(s) - 1] for i, s in enumerate(batch)]
    return fn


def load_model(path, device):
    """Build the GPT of a checkpoint from the summary file next to it and load its weights; returns the model (eval mode, on the device) and its context length."""
    import torch
    from llm import GPT
    d = os.path.dirname(path)
    s = {}
    for f in sorted(glob.glob(os.path.join(d, "summary_n*.json"))):
        s = json.load(open(f))
    cfg = dict(vocab=s.get("vocab", 50304), ctx=s.get("ctx", 512), d=s.get("d_model", 512), n_layer=s.get("layers", 8), n_head=s.get("heads", 8))
    model = GPT(**cfg)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval(), cfg["ctx"]


def prepare(data, enc, ctx, max_ood_tokens, cache):
    """The tokenised questions and text windows. Tokenising 120,000 questions takes about a minute: it is done once and kept in a pickle next to the data, the models of a swarm share it."""
    if cache and os.path.exists(cache):
        try:
            prep = pickle.load(open(cache, "rb"))
            if prep["ctx"] == ctx:
                return prep
        except Exception:
            pass
    tb = token_bytes(enc)
    prep = dict(ctx=ctx, mc={n: (rows, build_mc_items(rows, enc, ctx + 1)) for n, rows in data["mc"].items()},
                ood={n: text_windows(texts, enc, ctx, max_ood_tokens, tb) for n, texts in data["ood"].items()})
    if cache:
        tmp = f"{cache}.{os.getpid()}.tmp"
        pickle.dump(prep, open(tmp, "wb"))
        os.replace(tmp, cache)                                   # atomic: a worker that reads it at the same moment sees the old file or the new one
    return prep


def evaluate_model(path, a, enc, data, device, prepared=None):
    """Score one checkpoint on the multiple-choice tasks and the text domains (bits per byte and normalised accuracy); returns the results as a dictionary."""
    import torch
    model, ctx = load_model(path, device)
    fn = make_logprob_fn(model, device)
    prep = prepared if (prepared is not None and prepared["ctx"] == ctx) else prepare(data, enc, ctx, a.max_ood_tokens, None)
    budget = 8192 if device.type == "cuda" else 4096
    res = dict(model=path, mc={}, ood={})
    t0 = time.time()
    for name, (rows, items) in prep["mc"].items():
        lps = run_logprobs([it["toks"] for it in items], fn, token_budget=budget)
        res["mc"][name] = aggregate_mc(rows, items, lps)
    for name, wins in prep["ood"].items():
        if not wins:
            print(f"   {name}: no window (the text is shorter than one context): skipped", flush=True)
            continue
        lps = run_logprobs([w for w, _ in wins], fn, token_budget=budget)
        res["ood"][name] = aggregate_text(wins, lps)
    res["mc_bpb_mean"] = float(np.mean([v["bpb"] for v in res["mc"].values()])) if res["mc"] else None
    res["mc_acc_norm_mean"] = float(np.mean([v["acc_norm"] for v in res["mc"].values()])) if res["mc"] else None
    res["ood_bpb_mean"] = float(np.mean([v["bpb"] for v in res["ood"].values()])) if res["ood"] else None
    res["seconds"] = round(time.time() - t0, 1)
    return res


def run_main():
    """Command-line entry of `evaluation.py run`: evaluates one checkpoint, or all checkpoints under --root, and writes eval.json next to each (finished ones are skipped unless --redo)."""
    ap = argparse.ArgumentParser(description=_DOC_RUN, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--limit", type=int, default=None, help="at most this many questions per task (a random, fixed subset)")
    ap.add_argument("--max-ood-tokens", type=int, default=400000)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    import tiktoken
    import torch
    enc = tiktoken.get_encoding("gpt2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    data = dict(mc={}, ood={})
    for n in MC_TASKS:
        p = os.path.join(a.data_dir, f"{n}.jsonl")
        if os.path.exists(p):
            data["mc"][n] = load_jsonl(p, a.limit)
    for n in OOD_TASKS:
        p = os.path.join(a.data_dir, f"{n}.jsonl")
        if os.path.exists(p):
            data["ood"][n] = [r["text"] for r in load_jsonl(p, a.limit)]
    print(f"tasks: {[(k, len(v)) for k, v in data['mc'].items()]} | text: {[(k, len(v)) for k, v in data['ood'].items()]}", flush=True)
    models = [a.model] if a.model else sorted(glob.glob(os.path.join(a.root, "*", "model.pt")))
    todo = [m for m in models if a.redo or not os.path.exists(os.path.join(os.path.dirname(m), "eval.json" if not a.limit else "eval_limited.json"))]
    prepared = None
    if todo:
        t0 = time.time()
        cache = os.path.join(a.data_dir, f"_prepared_v2_ctx512_lim{a.limit or 0}_ood{a.max_ood_tokens}.pkl")
        prepared = prepare(data, enc, 512, a.max_ood_tokens, cache)
        print(f"tokenised data ready in {time.time() - t0:.0f} s ({cache})", flush=True)
    for m in models:
        out = os.path.join(os.path.dirname(m), "eval.json" if not a.limit else "eval_limited.json")
        if os.path.exists(out) and not a.redo:
            continue
        res = evaluate_model(m, a, enc, data, device, prepared)
        json.dump(res, open(out, "w"), indent=1)
        print(f"{m}: mc bpb {res['mc_bpb_mean']:.4f} acc_norm {res['mc_acc_norm_mean']:.3f} | ood bpb {res['ood_bpb_mean']:.4f} | {res['seconds']} s", flush=True)
        print("   ", {k: round(v["bpb"], 3) for k, v in {**res["mc"], **res["ood"]}.items()}, flush=True)


# ----------------------------------------------------------------------------------------------------------
# python evaluation.py fetch: the evaluation sets
# ----------------------------------------------------------------------------------------------------------


def arc(r):
    labels = list(r["choices"]["label"])
    return dict(context=f"Question: {r['question']}\nAnswer:", choices=[" " + t for t in r["choices"]["text"]], label=labels.index(r["answerKey"]))


def hellaswag(r):
    ctx = r["ctx"]
    return dict(context=ctx, choices=[" " + e for e in r["endings"]], label=int(r["label"]))


def piqa(r):
    return dict(context=f"Question: {r['goal']}\nAnswer:", choices=[" " + r["sol1"], " " + r["sol2"]], label=int(r["label"]))


def sciq(r):
    ch = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
    return dict(context=f"Question: {r['question']}\nAnswer:", choices=[" " + c for c in ch], label=0)


def mmlu(r):
    return dict(context=f"Question: {r['question']}\nAnswer:", choices=[" " + c for c in r["choices"]], label=int(r["answer"]), subject=r.get("subject"))


MC = [("arc_easy", ("allenai/ai2_arc", "ARC-Easy"), "test", arc), ("arc_challenge", ("allenai/ai2_arc", "ARC-Challenge"), "test", arc),
      ("hellaswag", ("Rowan/hellaswag",), "validation", hellaswag), ("piqa", ("ybisk/piqa",), "validation", piqa),
      ("piqa", ("baber/piqa",), "validation", piqa), ("sciq", ("allenai/sciq",), "test", sciq), ("mmlu", ("cais/mmlu", "all"), "test", mmlu)]


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"  {os.path.basename(path)}: {len(rows):,} lines", flush=True)


def fetch_main():
    """Command fetch: download the multiple-choice tasks and the text domains that serve as targets (Hugging Face datasets) and save each as a
    .jsonl file in --out-dir. The ones that fail are reported."""
    ap = argparse.ArgumentParser(description=_DOC_FETCH, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    try:
        from datasets import load_dataset
    except Exception as e:
        sys.exit(f"the 'datasets' package is not available here: {e}")
    done, failed = set(), []
    for name, args, split, fmt in MC:
        if name in done:
            continue
        if os.path.exists(os.path.join(a.out_dir, f"{name}.jsonl")):
            print(f"  {name}: already there"); done.add(name); continue
        try:
            ds = load_dataset(*args, split=split)
            rows = []
            for r in ds:
                x = fmt(r)
                x["task"] = name
                rows.append(x)
            write(os.path.join(a.out_dir, f"{name}.jsonl"), rows)
            done.add(name)
        except Exception as e:
            failed.append((name, args[0], str(e)[:160]))
            print(f"  FAILED {name} ({args[0]}): {str(e)[:160]}", flush=True)
    extra = [("ag_news", ("fancyzhx/ag_news",), "test", lambda r: r["text"], 3000), ("imdb", ("stanfordnlp/imdb",), "test", lambda r: r["text"], 2000),
             ("arxiv_abstracts", ("gfissore/arxiv-abstracts-2021",), "train[:4000]", lambda r: r["abstract"], 4000),
             ("code_humaneval", ("openai/openai_humaneval",), "test", lambda r: r["prompt"] + r["canonical_solution"], 200)]
    for name, args, split, fn, limit in extra:
        path = os.path.join(a.out_dir, f"{name}.jsonl")
        if os.path.exists(path):
            print(f"  {name}: already there"); continue
        try:
            ds = load_dataset(*args, split=split)
            write(path, [dict(task=name, text=fn(r)) for i, r in enumerate(ds) if i < limit])
        except Exception as e:
            failed.append((name, args[0], str(e)[:160]))
            print(f"  FAILED {name} ({args[0]}): {str(e)[:160]}", flush=True)
    for name, args, split, key in [("wikitext103", ("Salesforce/wikitext", "wikitext-103-raw-v1"), "test", "text"),
                                   ("paloma_c4_100_domains", ("allenai/paloma", "c4_100_domains"), "val", "text"), ("paloma_m2d2_wikipedia", ("allenai/paloma", "m2d2_wikipedia_unsplit"), "val", "text")]:
        if os.path.exists(os.path.join(a.out_dir, f"{name}.jsonl")):
            print(f"  {name}: already there"); continue
        try:
            ds = load_dataset(*args, split=split)
            rows, cur = [], []
            for r in ds:
                t = r[key]
                if name == "wikitext103":                                 # lines of a few sentences: join them into passages of at least ~1,500 characters
                    if t.startswith(" = ") and not t.startswith(" = = "):
                        if sum(map(len, cur)) > 1500:
                            rows.append(dict(task=name, text="".join(cur)))
                        cur = []
                    cur.append(t)
                else:
                    rows.append(dict(task=name, text=t, domain=r.get("subdomain") or r.get("source")))
            if name == "wikitext103" and sum(map(len, cur)) > 1500:
                rows.append(dict(task=name, text="".join(cur)))
            write(os.path.join(a.out_dir, f"{name}.jsonl"), rows)
        except Exception as e:
            failed.append((name, args[0], str(e)[:160]))
            print(f"  FAILED {name} ({args[0]}): {str(e)[:160]}", flush=True)
    print(f"\ndone: {sorted(done)}; failed: {[f[0] for f in failed]}")
    if failed and not done:
        print("nothing could be downloaded: the compute nodes may have no access to the hub; download on a login node or locally and copy the folder")


# ----------------------------------------------------------------------------------------------------------
# the help texts of the two commands
# ----------------------------------------------------------------------------------------------------------


_DOC_RUN = """
evaluation.py run -- evaluate trained proxy models (model.pt of train_gpu.py --save-model) on targets that do not come from the training corpus, as the papers do:

  multiple-choice tasks (ARC-Easy, ARC-Challenge, HellaSwag, PIQA, SciQ, MMLU), in the CLOSE form that works for small models (DataDecide, WebOrganizer):
      the question is the context, each answer a continuation, scored by its log-likelihood.  Per task: bpb = bits per byte of the RIGHT answer (continuous, low is
      good), acc = the answer with the highest likelihood is right, acc_norm = the same with the likelihood divided by the bytes of the answer.
  text of other domains (WikiText-103, AG News, IMDB, arXiv abstracts, HumanEval code): bits per byte of the text, in windows of the context length.

  python evaluation.py run --root results/swarm/chk025 --data-dir /scratch/long.ru/project/data/eval          every <root>/*/model.pt -> <root>/*/eval.json (done ones are skipped)
  python evaluation.py run --model results/pool_smoke/model.pt --data-dir ... --limit 200                      one model, a few questions (a quick test)
The scoring does not depend on PyTorch (functions below), only the thin model wrapper does.
"""


_DOC_FETCH = """
evaluation.py fetch -- download the evaluation sets for the proxy models, as small jsonl files in OUT_DIR (needs a connection to the Hugging Face hub).

Two kinds, as in the papers:
  * multiple-choice tasks, scored by the LIKELIHOOD of the right answer (DataDecide, WebOrganizer): one line per question, {"task", "context", "choices", "label"}
        ARC-Easy, ARC-Challenge, HellaSwag, PIQA, SciQ, MMLU
  * text of other domains, scored by perplexity (Paloma): one line per text, {"task", "text"}
        WikiText-103 (test), and the Paloma sets when the account may read them
Every dataset is tried alone: a failure is reported and the others go on; a file that already exists is not downloaded again. Nothing is trained or evaluated here.
Text of other domains (none of them is a web crawl of the kind we train on): WikiText-103 (encyclopedia), AG News (news), IMDB (reviews), arXiv abstracts (science),
HumanEval (code); the Paloma sets need a Hugging Face login and the acceptance of their terms on the website, they are tried and skipped when refused.

  python evaluation.py fetch --out-dir /scratch/long.ru/project/data/eval
"""


COMMANDS = {"fetch": fetch_main, "run": run_main}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python evaluation.py {fetch|run} [options]   (python evaluation.py <command> --help)")
        sys.exit(2)
    COMMANDS[sys.argv.pop(1)]()
