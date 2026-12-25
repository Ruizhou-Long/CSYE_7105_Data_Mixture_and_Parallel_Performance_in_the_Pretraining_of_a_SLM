#!/usr/bin/env python3
"""
pools.py -- the topic pools: the 24 topics and the 7 macro-groups, the files that hold the documents of each topic, and the sampler that turns a
mixture into training sequences.

  taxonomy   TOPIC_NAMES, GROUPS, GROUP_NAMES, TOPIC_TO_GROUP, group_shares     the 24 WebOrganizer topics and the 7 groups used for the mixtures
  sampling   load_meta, largest_remainder, expand_group_weights, parse_weights, PoolSampler
             a mixture -> an exact number of sequences per topic -> batches (no sequence repeated)
  commands   python pools.py index ...   the document index doc_index.npz: one row per training document (shard, offset, length, topic, scores); file 013 is left out
             python pools.py mixset ...  a training token file with a given topic-group mixture, drawn from the whole corpus (the 8M CPU stage)
             python pools.py build ...   split the deduplicated corpus into one token file per topic (the 24 pools)
             python pools.py val ...     the stratified validation set (the same number of tokens for every topic); its shards are reserved
             python pools.py check ...   check the sampler: realised shares, no repeats, speed

Every definition below was moved UNCHANGED from topic_groups.py, pool_sampler.py, build_topic_pools.py, make_topic_val.py, make_mix_set.py and
build_doc_index.py (the move was checked against the original scripts, see the README). The only edits: the five main() functions got the names sampler_check, build_main, val_main, mixset_main and
index_main, and take their --help text from the docstrings that are kept below as _DOC_CHECK, _DOC_BUILD, _DOC_VAL, _DOC_MIXSET and _DOC_INDEX;
build() of make_mix_set.py is build_mixset().
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np


# ----------------------------------------------------------------------------------------------------------
# the taxonomy: 24 topics, 7 macro-groups
# ----------------------------------------------------------------------------------------------------------


TOPIC_NAMES = ["Adult", "Art & Design", "Software Dev.", "Crime & Law", "Education & Jobs", "Electronics & Hardware", "Entertainment",
               "Social Life", "Fashion & Beauty", "Finance & Business", "Food & Dining", "Games", "Health", "History & Geography",
               "Home & Hobbies", "Industrial", "Literature", "Politics", "Religion", "Science, Math & Tech.", "Software",
               "Sports & Fitness", "Transportation", "Travel & Tourism"]

GROUPS = {
    "science":  [19],                                  # Science, Math & Technology
    "health":   [12],
    "edu":      [4],                                   # Education & Jobs
    "humanities": [13, 16, 18],                        # History & Geography, Literature, Religion
    "society":  [17, 3, 7],                            # Politics, Crime & Law, Social Life
    "industry": [9, 15, 5, 2, 20, 22],                 # Finance & Business, Industrial, Electronics & Hardware, Software Dev., Software, Transportation
    "life":     [14, 10, 8, 23, 21, 6, 11, 1, 0],      # Home & Hobbies, Food, Fashion, Travel, Sports, Entertainment, Games, Art & Design, Adult
}
GROUP_NAMES = list(GROUPS)
TOPIC_TO_GROUP = np.full(24, -1, dtype=np.int64)
for gi, ids in enumerate(GROUPS.values()):
    TOPIC_TO_GROUP[ids] = gi
assert (TOPIC_TO_GROUP >= 0).all() and sorted(sum(GROUPS.values(), [])) == list(range(24)), "every topic must be in exactly one group"


def group_shares(topic_share):
    """Token share of each group from the 24 topic shares."""
    topic_share = np.asarray(topic_share, dtype=np.float64)
    return np.array([topic_share[ids].sum() for ids in GROUPS.values()])


# ----------------------------------------------------------------------------------------------------------
# the sampler: a mixture -> sequences of the pools
# ----------------------------------------------------------------------------------------------------------


SHIFT = 40
MASK = (1 << SHIFT) - 1
BLOCK_SEQ = 131072          # a pool is read in blocks of this many sequences (128 MB for 512 tokens) when the run needs a good part of it
BLOCK_DENSITY = 0.005       # ... that is, when the run takes at least this share of the sequences of the pool (and more than BLOCK_MIN_SEQ of them)
BLOCK_MIN_SEQ = 1000


def load_meta(pools_dir):
    with open(os.path.join(pools_dir, "pools_meta.json")) as f:
        return json.load(f)


def largest_remainder(total, w):
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    raw = total * w
    cnt = np.floor(raw).astype(np.int64)
    extra = int(total - cnt.sum())
    if extra > 0:
        cnt[np.argsort(-(raw - cnt), kind="stable")[:extra]] += 1
    return cnt


def expand_group_weights(w7, pool_tokens):
    """7 group weights -> 24 topic weights; inside a group the topics keep the proportions of their pools."""
    pt = np.asarray(pool_tokens, dtype=np.float64)
    w24 = np.zeros(24)
    for g, ids in enumerate(GROUPS.values()):
        w24[ids] = w7[g] * pt[ids] / pt[ids].sum()
    return w24


def parse_weights(spec, pool_tokens):
    """Turn a mixture given as 'natural', 'balanced' or a comma-separated list of 24 topic weights or 7 group weights into 24 topic weights that add up to 1 (ValueError otherwise)."""
    pt = np.asarray(pool_tokens, dtype=np.float64)
    if spec in (None, "natural"):
        return pt / pt.sum()
    if spec == "balanced":
        return np.full(24, 1 / 24)
    w = np.array([float(x) for x in str(spec).split(",")])
    if len(w) == 24:
        pass
    elif len(w) == len(GROUPS):
        w = expand_group_weights(w, pt)
    else:
        raise ValueError(f"a weight list needs 24 or {len(GROUPS)} numbers, not {len(w)}")
    if abs(w.sum() - 1) > 1e-4 or (w < 0).any():
        raise ValueError(f"the weights must be >= 0 and add up to 1 (sum {w.sum():.6f})")
    return w / w.sum()


class PoolSampler:
    def __init__(self, pools_dir, ctx, weights24, total_seqs, seed):
        """Plan the whole run: how many sequences each topic gives (largest remainder of the weights), which ones (drawn without replacement, so no
        data repeats) and in which order (shuffled)."""
        self.ctx = ctx
        self.paths = [os.path.join(pools_dir, f"pool_{t:02d}.bin") for t in range(24)]
        self.maps = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.paths]
        self.n_seq = np.array([max(0, (len(m) - 1) // ctx) for m in self.maps], dtype=np.int64)       # windows of ctx + 1 tokens that start every ctx tokens
        self.counts = largest_remainder(total_seqs, weights24)
        over = np.flatnonzero(self.counts > self.n_seq)
        if len(over):
            raise ValueError("the mixture asks for more sequences than the pool holds (it would repeat data): " +
                             ", ".join(f"topic {t}: {int(self.counts[t]):,} > {int(self.n_seq[t]):,}" for t in over))
        rng = np.random.default_rng([int(seed), 7])
        parts = []
        for t in range(24):
            k = int(self.counts[t])
            if k:
                parts.append((np.int64(t) << SHIFT) | rng.choice(int(self.n_seq[t]), size=k, replace=False).astype(np.int64))
        codes = np.concatenate(parts)
        self.plan = codes[rng.permutation(len(codes))]
        self.cache, self._mat = None, None

    def batch_indices(self, step, batch):
        return self.plan[step * batch:(step + 1) * batch]

    def _read(self, codes, block_seq=None):
        """The sequences of the codes, as (len, ctx + 1) tokens. A topic of which the run needs a good part is read FORWARD in big blocks (a few hundred MB/s from the network
        file system); reading the sequences one by one was latency-bound (about 2 ms each: 16 minutes for the 0.25B tokens of one run, 65 minutes for 1B)."""
        block_seq = block_seq or BLOCK_SEQ
        out = np.empty((len(codes), self.ctx + 1), dtype=np.uint16)
        topics, seqs = codes >> SHIFT, codes & MASK
        ar = np.arange(self.ctx + 1, dtype=np.int64)
        for t in np.unique(topics):
            t = int(t)
            sel = np.flatnonzero(topics == t)
            sel = sel[np.argsort(seqs[sel], kind="stable")]               # increasing position in the pool: the file is read forward
            sq = seqs[sel]
            if len(sq) >= BLOCK_DENSITY * self.n_seq[t] and len(sq) > BLOCK_MIN_SEQ:
                i = 0
                while i < len(sq):
                    lo = (int(sq[i]) // block_seq) * block_seq
                    hi = min(lo + block_seq, int(self.n_seq[t]))
                    j = int(np.searchsorted(sq, hi, side="left"))
                    blk = np.fromfile(self.paths[t], dtype=np.uint16, count=(hi - lo) * self.ctx + 1, offset=2 * lo * self.ctx)
                    for k in range(i, j, 16384):
                        e = min(k + 16384, j)
                        out[sel[k:e]] = blk[(sq[k:e, None] - lo) * self.ctx + ar[None, :]]
                    i = j
            else:
                for i in range(0, len(sel), 8192):
                    b = sel[i:i + 8192]
                    out[b] = self.maps[t][seqs[b, None] * self.ctx + ar[None, :]]
        return out

    def get(self, codes):
        w = self._read(np.asarray(codes))
        return w[:, :-1].astype(np.int64), w[:, 1:].astype(np.int64)

    def materialize(self, rank, world, steps, batch):
        """All the sequences of this rank for all the steps, in RAM: (steps, batch // world, ctx + 1) uint16 = 2 bytes per token."""
        per = batch // world
        pos = (np.arange(steps, dtype=np.int64)[:, None] * batch + rank * per + np.arange(per, dtype=np.int64)[None, :]).reshape(-1)
        self.cache = self._read(self.plan[pos]).reshape(steps, per, self.ctx + 1)
        self._mat = (rank, world)

    def batch_for(self, step, rank, world):
        assert self._mat == (rank, world), "materialize() was called for another rank / world size"
        w = self.cache[step]
        return w[:, :-1].astype(np.int64), w[:, 1:].astype(np.int64)

    def shares(self):
        return self.counts / self.counts.sum()


def sampler_check():
    """Command check: build the sampling plan of a mixture and test it: no sequence twice, the wanted shares are reached, and the slices of the
    ranks do not overlap."""
    ap = argparse.ArgumentParser(description=_DOC_CHECK, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools-dir", required=True)
    ap.add_argument("--weights", default="natural")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--world", type=int, default=2, help="the check reads the slices of all the ranks and compares them")
    a = ap.parse_args()
    meta = load_meta(a.pools_dir)
    w = parse_weights(a.weights, meta["tokens"])
    t0 = time.time()
    s = PoolSampler(a.pools_dir, a.ctx, w, a.steps * a.batch, a.seed)
    print(f"plan of {len(s.plan):,} sequences in {time.time() - t0:.2f} s; pools hold {int(s.n_seq.sum()):,} sequences of {a.ctx} tokens")
    print("no sequence twice:", len(np.unique(s.plan)) == len(s.plan))
    print("wanted share / got share (first 6 topics):", [(round(float(x), 4), round(float(y), 4)) for x, y in zip(w[:6], s.shares()[:6])])
    t0 = time.time()
    seen = []
    for r in range(a.world):
        s.materialize(r, a.world, a.steps, a.batch)
        seen.append(s.cache.copy())
    dt = time.time() - t0
    print(f"materialised {a.world} ranks x {a.steps} steps x {a.batch // a.world} sequences = {a.world * a.steps * a.batch // a.world * (a.ctx + 1):,} tokens in {dt:.2f} s")
    full = np.concatenate(seen, axis=1)                                                 # (steps, batch, ctx + 1): the ranks side by side
    ref = s._read(s.plan[:a.steps * a.batch]).reshape(a.steps, a.batch, a.ctx + 1)
    print("the slices of the ranks together equal the whole batches:", bool(np.array_equal(full, ref)))
    first = s.plan[0]
    t, q = int(first >> SHIFT), int(first & MASK)
    print("first sequence read back from its pool equals the plan:", bool(np.array_equal(ref[0, 0], s.maps[t][q * a.ctx:q * a.ctx + a.ctx + 1])))
    s2 = PoolSampler(a.pools_dir, a.ctx, w, a.steps * a.batch, a.seed)
    print("same seed -> same plan:", bool(np.array_equal(s.plan, s2.plan)))


# ----------------------------------------------------------------------------------------------------------
# python pools.py build: one token file per topic
# ----------------------------------------------------------------------------------------------------------


_G = {}


def _init(index_path, tokens_dir, keep_path):
    z = np.load(index_path)
    _G["names"] = [str(n) for n in z["shard_names"]]
    _G["sid"], _G["off"], _G["ln"], _G["topic"] = z["shard_id"], z["offset"].astype(np.int64), z["length"].astype(np.int64), z["topic"].astype(np.int64)
    _G["keep"] = np.load(keep_path)
    _G["tokens_dir"] = tokens_dir


def _work(task):
    """Write the tokens of the given shards into the pool files at their offsets. Returns {topic: tokens}."""
    shards, out_dir, offsets = task                       # offsets[(shard, topic)] -> byte offset... in tokens
    done = {}
    fds = {}
    try:
        for s in shards:
            docs = np.flatnonzero(_G["keep"] & (_G["sid"] == s))
            if len(docs) == 0:
                continue
            off, ln, tp = _G["off"][docs], _G["ln"][docs], _G["topic"][docs]
            mm = np.memmap(os.path.join(_G["tokens_dir"], _G["names"][s] + ".bin"), dtype=np.uint16, mode="r")
            cl = np.cumsum(ln)
            start = cl - ln
            pos = np.arange(int(cl[-1]), dtype=np.int64) - np.repeat(start, ln) + np.repeat(off, ln)       # positions of all the tokens of the kept documents
            toks = np.asarray(mm[pos])
            tpt = np.repeat(tp, ln)
            order = np.argsort(tpt, kind="stable")                                                           # the documents of a topic keep their order
            toks, tpt = toks[order], tpt[order]
            counts = np.bincount(tpt, minlength=24)
            ends = np.cumsum(counts)
            for t in np.flatnonzero(counts):
                if t not in fds:
                    fds[t] = os.open(os.path.join(out_dir, f"pool_{t:02d}.bin"), os.O_WRONLY)
                a = int(ends[t] - counts[t])
                os.pwrite(fds[t], toks[a:int(ends[t])].tobytes(), 2 * int(offsets[(s, int(t))]))
                done[int(t)] = done.get(int(t), 0) + int(counts[t])
            del mm
    finally:
        for fd in fds.values():
            os.close(fd)
    return done


def build_main():
    ap = argparse.ArgumentParser(description=_DOC_BUILD, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens-dir", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--reserved", nargs="+", required=True, help="reserved_shards.txt of pools.py val (one or more)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--min-score", type=float, default=0.0, help="keep only documents whose float educational score is at least this (3.5 = int_score >= 4)")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    z = np.load(a.index)
    names = [str(n) for n in z["shard_names"]]
    sid, ln, topic = z["shard_id"], z["length"].astype(np.int64), z["topic"].astype(np.int64)
    reserved = set()
    for p in a.reserved:
        reserved |= {line.strip() for line in open(p) if line.strip()}
    res_ids = np.array([i for i, n in enumerate(names) if n in reserved], dtype=np.int64)
    keep = ~np.isin(sid, res_ids)
    if a.min_score > 0:
        keep &= z["score"].astype(np.float32) >= a.min_score
    keep_path = os.path.join(a.out, "_keep.npy")
    np.save(keep_path, keep)
    shards = np.array(sorted(set(sid[keep].tolist())), dtype=np.int64)
    # tokens of every (shard, topic) -> the offset of every block inside its pool file (shard order)
    assert int(topic[keep].max()) < 24, "a document has a topic id above 23 (not labeled?): the offsets would be wrong"
    cnt = np.bincount(sid[keep] * 24 + topic[keep], weights=ln[keep], minlength=len(names) * 24).astype(np.int64).reshape(len(names), 24)
    offsets = {}
    for t in range(24):
        run = 0
        for s in shards:
            offsets[(int(s), t)] = run
            run += int(cnt[s, t])
    total_t = cnt[shards].sum(axis=0)
    print(f"{len(shards)} shards used ({len(res_ids)} reserved ones excluded), {int(total_t.sum()):,} tokens, min score {a.min_score}")
    for t in range(24):
        with open(os.path.join(a.out, f"pool_{t:02d}.bin"), "wb") as f:
            f.truncate(2 * int(total_t[t]))
    tasks = [([int(s) for s in shards[w::a.workers]], a.out, offsets) for w in range(a.workers)]
    got = np.zeros(24, dtype=np.int64)
    with Pool(a.workers, initializer=_init, initargs=(a.index, a.tokens_dir, keep_path)) as pool:
        for d in pool.imap_unordered(_work, tasks):
            for t, n in d.items():
                got[t] += n
    os.remove(keep_path)
    assert (got == total_t).all(), f"written tokens differ from the index: {got.tolist()} against {total_t.tolist()}"
    for t in range(24):
        assert os.path.getsize(os.path.join(a.out, f"pool_{t:02d}.bin")) == 2 * int(total_t[t])
    docs_t = np.bincount(topic[keep], minlength=24)
    meta = dict(tokens=[int(x) for x in total_t], documents=[int(x) for x in docs_t], topic_names=TOPIC_NAMES, shards=len(shards), reserved_excluded=int(len(res_ids)),
                min_score=a.min_score, total_tokens=int(total_t.sum()), seconds=round(time.time() - t0, 1))
    with open(os.path.join(a.out, "pools_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    share = total_t / total_t.sum()
    print(f"done in {meta['seconds']} s; pools (tokens, share):")
    for t in range(24):
        print(f"  {t:2d} {TOPIC_NAMES[t]:<24}{int(total_t[t]):>15,}{share[t]:>9.3%}")


# ----------------------------------------------------------------------------------------------------------
# python pools.py val: the stratified validation set
# ----------------------------------------------------------------------------------------------------------


EOT = 50256


def val_main():
    """Command val: build the stratified validation set, the same number of windows for each of the 24 topics, taken from shards that are not used
    for training."""
    ap = argparse.ArgumentParser(description=_DOC_VAL, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens-dir", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--windows-per-topic", type=int, default=312, help="windows of --ctx tokens per topic (312 x 128 = 39,936 tokens)")
    ap.add_argument("--max-doc-tokens", type=int, default=512)
    ap.add_argument("--n-val-shards", type=int, default=48)
    ap.add_argument("--exclude-lists", nargs="*", default=["proxy_cpu_shards.txt", "proxy_gpu_shards.txt"])
    ap.add_argument("--margin", type=float, default=1.5, help="every topic must have this many times the tokens it needs in the reserved shards")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--name", default="val_topics")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    z = np.load(a.index)
    names = [str(n) for n in z["shard_names"]]
    sid, off, ln, topic = z["shard_id"], z["offset"], z["length"], z["topic"]
    used = set()
    for lst in a.exclude_lists:
        p = os.path.join(a.tokens_dir, lst)
        if os.path.exists(p):
            used |= {os.path.basename(line.strip())[:-4] for line in open(p) if line.strip()}
    eligible = [i for i, n in enumerate(names) if n not in used]
    order = rng.permutation(eligible)
    need = a.windows_per_topic * a.ctx
    n = a.n_val_shards
    while True:                                        # take more shards until every topic has at least --margin x the tokens it needs
        chosen = np.sort(order[:n])
        in_val = np.isin(sid, chosen)
        avail = np.bincount(topic[in_val], weights=np.minimum(ln[in_val], a.max_doc_tokens), minlength=256)[:24]
        if (avail >= a.margin * need).all() or n >= len(order):
            break
        n += 8
    print(f"{len(chosen)} reserved shards (of {len(eligible)} that no training pool uses); tokens available per topic (documents cut at {a.max_doc_tokens}): "
          f"min {avail.min():,.0f}, need {need:,}")
    if (avail < need).any():
        raise SystemExit(f"topics {np.flatnonzero(avail < need).tolist()} do not have enough tokens in the reserved shards")

    maps = {}
    def tokens_of(i):
        s = int(sid[i])
        if s not in maps:
            maps[s] = np.memmap(os.path.join(a.tokens_dir, names[s] + ".bin"), dtype=np.uint16, mode="r")     # only the pages that are read
        o, l = int(off[i]), int(ln[i])
        if l > a.max_doc_tokens:
            return np.concatenate([maps[s][o:o + a.max_doc_tokens - 1], [EOT]]).astype(np.uint16)   # the first part of a long document, then a marker
        return maps[s][o:o + l]

    blocks, info = [], []
    for t in range(24):
        cand = np.flatnonzero(in_val & (topic == t))
        cand = cand[rng.permutation(len(cand))]
        out, got, docs = [], 0, 0
        for i in cand:
            piece = tokens_of(i)
            out.append(piece)
            got += len(piece)
            docs += 1
            if got >= need:
                break
        block = np.concatenate(out)[:need]
        blocks.append(block)
        info.append(dict(topic=t, start=t * need, windows=a.windows_per_topic, documents=docs, tokens=int(len(block))))
    arr = np.concatenate(blocks + [np.array([EOT], dtype=np.uint16)])
    arr.tofile(os.path.join(a.out_dir, a.name + ".bin"))
    shard_list = [names[i] for i in chosen]
    with open(os.path.join(a.out_dir, "reserved_shards.txt"), "w") as f:
        f.write("\n".join(shard_list) + "\n")
    meta = dict(ctx=a.ctx, windows_per_topic=a.windows_per_topic, tokens_per_topic=need, topics=info, reserved_shards=len(chosen), seed=a.seed)
    with open(os.path.join(a.out_dir, a.name + ".json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{a.name}.bin: {len(arr):,} tokens, 24 blocks of {need:,}; documents per topic: {[d['documents'] for d in info]}")


# ----------------------------------------------------------------------------------------------------------
# python pools.py mixset: a training file with a given topic-group mixture (CPU stage)
# ----------------------------------------------------------------------------------------------------------


def build_mixset(sid, off, ln, topic, score, names, tokens_dir, reserved_ids, weights, n_tokens, seed, min_score=0, natural_topic_share=None):
    """Returns (token array of n_tokens + 1, report)."""
    rng = np.random.default_rng(seed)
    ok = ~np.isin(sid, reserved_ids) & (score >= min_score)
    if natural_topic_share is None:
        natural_topic_share = np.bincount(topic[~np.isin(sid, reserved_ids)], weights=ln[~np.isin(sid, reserved_ids)], minlength=256)[:24].astype(np.float64)
    natural_topic_share = natural_topic_share / natural_topic_share.sum()
    # integer token budget of every topic, adding up to exactly n_tokens + 1 (largest-remainder rounding)
    raw = np.zeros(24)
    for g, ids in enumerate(GROUPS.values()):
        within = natural_topic_share[ids] / natural_topic_share[ids].sum()
        raw[ids] = (n_tokens + 1) * weights[g] * within
    target_t = np.floor(raw).astype(np.int64)
    extra = (n_tokens + 1) - int(target_t.sum())
    target_t[np.argsort(-(raw - target_t))[:extra]] += 1
    chosen, takes, repeats = [], [], 0
    for t in range(24):
        remaining = int(target_t[t])
        if remaining <= 0:
            continue
        cand = np.flatnonzero(ok & (topic == t))
        if len(cand) == 0:
            raise SystemExit(f"no documents of topic {t} satisfy the conditions")
        mean_len = ln[cand].mean()
        taken = np.zeros(len(cand), dtype=bool)                       # documents of this topic that are already in the file
        first_pass = True
        while remaining > 0:
            free = np.flatnonzero(~taken)
            if len(free) == 0:                                        # every document of the topic is used: a new pass, from here on tokens are repeats
                taken[:] = False
                free, first_pass = np.arange(len(cand)), False
            k = int(min(len(free), np.ceil(remaining / mean_len * 1.2) + 2))
            sel = free[rng.choice(len(free), size=k, replace=False)]   # random documents that are not in the file yet
            pick = cand[sel]
            cs = np.cumsum(ln[pick].astype(np.int64))
            cut = min(int(np.searchsorted(cs, remaining)) + 1, len(pick))
            take = ln[pick[:cut]].astype(np.int64)
            if take.sum() >= remaining:
                take[-1] -= take.sum() - remaining                    # the last document is cut so that the topic gets exactly its budget
            taken[sel[:cut]] = True                                   # (documents drawn but not needed stay available)
            if not first_pass:
                repeats += int(take.sum())
            remaining -= int(take.sum())
            chosen.append(pick[:cut]); takes.append(take)
    docs, take = np.concatenate(chosen), np.concatenate(takes)
    perm = rng.permutation(len(docs))                                 # mix the topics
    docs, take = docs[perm], take[perm]
    maps, parts = {}, []
    for i, tk in zip(docs, take):
        s_ = int(sid[i])
        if s_ not in maps:
            maps[s_] = np.memmap(os.path.join(tokens_dir, names[s_] + ".bin"), dtype=np.uint16, mode="r")      # a mixture needs a few KB from each of many shards
        o, l, tk = int(off[i]), int(ln[i]), int(tk)
        parts.append(maps[s_][o:o + l] if tk >= l else np.concatenate([maps[s_][o:o + tk - 1], np.array([EOT], dtype=np.uint16)]))
    arr = np.concatenate(parts)
    assert len(arr) == n_tokens + 1, (len(arr), n_tokens + 1)
    got_t = np.bincount(topic[docs], weights=take, minlength=256)[:24]
    got_g = np.array([got_t[ids].sum() for ids in GROUPS.values()]) / got_t.sum()
    report = dict(tokens=int(len(arr)), documents=int(len(docs)), seed=seed, min_int_score=min_score, weights=[float(w) for w in weights],
                  group_share_wanted=[float(w) for w in weights], group_share_got=[round(float(x), 5) for x in got_g],
                  repeated_tokens=int(repeats), topic_tokens=[int(x) for x in got_t], topic_target=[int(x) for x in target_t])
    return arr, report


def mixset_main():
    """Command-line entry of `pools.py mixset`: builds the training sequences of one mixture (--weights or --natural) from the document index; the reserved validation shards are not used."""
    ap = argparse.ArgumentParser(description=_DOC_MIXSET, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens-dir", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--reserved", required=True, help="reserved_shards.txt of pools.py val")
    ap.add_argument("--weights", type=float, nargs="*", default=None, help=f"{len(GROUP_NAMES)} weights, order: {', '.join(GROUP_NAMES)}")
    ap.add_argument("--natural", action="store_true", help="the natural proportions of the groups")
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--min-int-score", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    z = np.load(a.index)
    names = [str(n) for n in z["shard_names"]]
    reserved = {line.strip() for line in open(a.reserved) if line.strip()}
    reserved_ids = np.array([i for i, n in enumerate(names) if n in reserved], dtype=np.int64)
    sid, off, ln, topic, score = z["shard_id"], z["offset"], z["length"], z["topic"], z["int_score"]
    topic_tokens = np.bincount(topic[~np.isin(sid, reserved_ids)], weights=ln[~np.isin(sid, reserved_ids)], minlength=256)[:24]
    if a.natural:
        w = np.array([topic_tokens[ids].sum() for ids in GROUPS.values()]) / topic_tokens.sum()
    else:
        w = np.array(a.weights, dtype=np.float64)
        if len(w) != len(GROUP_NAMES) or abs(w.sum() - 1) > 1e-6:
            raise SystemExit(f"need {len(GROUP_NAMES)} weights that add up to 1")
    arr, rep = build_mixset(sid, off, ln, topic, score, names, a.tokens_dir, reserved_ids, w, a.tokens, a.seed, a.min_int_score)
    arr.tofile(a.out)
    rep["seconds"] = round(time.time() - t0, 1)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(rep, f, indent=1)
    print(f"{a.out}: {rep['tokens']:,} tokens, {rep['documents']:,} documents, repeated tokens {rep['repeated_tokens']:,}, {rep['seconds']} s")
    print("group shares wanted:", [round(float(x), 3) for x in w])
    print("group shares got   :", rep["group_share_got"])


# ----------------------------------------------------------------------------------------------------------
# python pools.py index: the document index
# ----------------------------------------------------------------------------------------------------------


UNLABELED = 255
G = {}          # state shared with the worker processes (fork)


def row_group_rows(parquet_path):
    import pyarrow.parquet as pq
    md = pq.ParquetFile(parquet_path).metadata
    return np.array([md.row_group(i).num_rows for i in range(md.num_row_groups)], dtype=np.int64)


def read_scores(parquet_path, rg_start, rg_end):
    import pyarrow.parquet as pq
    t = pq.ParquetFile(parquet_path).read_row_groups(list(range(rg_start, rg_end)), columns=["score", "int_score", "token_count"])
    return (t.column("score").to_numpy().astype(np.float32), t.column("int_score").to_numpy().astype(np.int16),
            t.column("token_count").to_numpy().astype(np.int64))


def process_shard(meta):
    name = meta["name"]
    file_idx = int(meta["file"][:3])
    cum = G["rg_cum"][file_idx]
    first_row, end_row = int(cum[meta["rg_start"]]), int(cum[meta["rg_end"]])
    rows = np.arange(first_row, end_row, dtype=np.int64)
    drop = G["drop"].get(file_idx, np.empty(0, dtype=np.int64))
    lo, hi = np.searchsorted(drop, [first_row, end_row])
    keep = np.ones(len(rows), dtype=bool)
    keep[drop[lo:hi] - first_row] = False
    rows_kept = rows[keep]

    arr = np.fromfile(os.path.join(G["tokens_dir"], name + ".bin"), dtype=np.uint16)
    eot = np.flatnonzero(arr == EOT)
    problems = []
    if len(eot) != len(rows_kept):
        problems.append(f"{len(eot)} end-of-text markers but {len(rows_kept)} rows left after the drop list ({len(rows)} rows - {hi - lo} dropped)")
    if len(rows_kept) != meta["docs"]:
        problems.append(f"meta file says {meta['docs']} documents, rows left after the drop list: {len(rows_kept)}")
    if arr.size and arr[-1] != EOT:
        problems.append("the shard does not end with an end-of-text marker")
    if arr.size != meta["tokens"]:
        problems.append(f"{arr.size} tokens in the file, meta file says {meta['tokens']}")
    if problems:
        return dict(name=name, problems=problems)

    starts = np.concatenate([[0], eot[:-1] + 1]).astype(np.int64)
    lengths = (eot - starts + 1).astype(np.int32)                       # including the end-of-text marker
    n = len(rows_kept)
    topic, top2 = np.full(n, UNLABELED, np.uint8), np.full(n, UNLABELED, np.uint8)
    conf1 = np.zeros(n, np.float16)
    base = G["label_base"].get(file_idx)
    if base is not None:
        inside = rows_kept < G["label_count"][file_idx]
        idx = base + rows_kept[inside]
        if not np.array_equal(G["lab_r"][idx], rows_kept[inside]):
            return dict(name=name, problems=["the row numbers in the label file do not line up with the rows of the shard"])
        topic[inside], top2[inside], conf1[inside] = G["lab_top1"][idx], G["lab_top2"][idx], G["lab_conf1"][idx]
    score, int_score, token_count = read_scores(os.path.join(G["parquet_dir"], meta["file"]), meta["rg_start"], meta["rg_end"])
    if len(score) != len(rows):
        return dict(name=name, problems=[f"{len(score)} scores read for {len(rows)} rows"])
    score, int_score, token_count = score[keep], int_score[keep], token_count[keep]
    # The tokenizer counted these three numbers from exactly the same rows. If our join picked the wrong rows (or shifted a document by one),
    # at least one of them will not come out the same: this is the check of the join DOCUMENT BY DOCUMENT, not only by counts.
    own = lengths.astype(np.int64) - 1                                  # tokens without the end-of-text marker
    for label, ours, theirs in (("tokens without end-of-text", int(own.sum()), meta.get("tokens_wo_eot")),
                                ("sum of token_count of the kept rows", int(token_count.sum()), meta.get("token_count_sum")),
                                ("documents whose token count differs from token_count", int((own != token_count).sum()), meta.get("mismatch_docs"))):
        if theirs is not None and ours != theirs:
            return dict(name=name, problems=[f"{label}: {ours} here, {theirs} in the meta file written by the tokenizer"])
    return dict(name=name, problems=[], offset=starts, length=lengths, topic=topic, top2=top2, conf1=conf1,
                int_score=int_score.astype(np.uint8), score=score.astype(np.float16),
                file_idx=np.full(n, file_idx, np.int8), row=rows_kept.astype(np.int32))


def index_main():
    """Command-line entry of `pools.py index`: builds the document index from the token shards, the topic labels and the parquet files, without the duplicates (--drop) and without the file kept for validation."""
    ap = argparse.ArgumentParser(description=_DOC_INDEX, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--drop", required=True)
    ap.add_argument("--parquet-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-file-prefix", default="013", help="the file that holds the validation documents: left out")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()

    metas = [json.loads(line) for line in open(os.path.join(a.tokens_dir, "manifest.jsonl")) if line.strip()]
    metas = sorted([m for m in metas if not m["file"].startswith(a.val_file_prefix)], key=lambda m: m["name"])
    print(f"{len(metas)} training shards (file {a.val_file_prefix} left out)", flush=True)

    lab = np.load(a.labels)
    lab_f, lab_r = lab["f"], lab["r"]
    if not np.all(np.diff(lab_f) >= 0):
        sys.exit("the label file is not sorted by file number")
    G.update(lab_r=lab_r, lab_top1=lab["top1"], lab_top2=lab["top2"], lab_conf1=lab["conf1"], label_base={}, label_count={})
    for f in np.unique(lab_f):
        lo, hi = np.searchsorted(lab_f, [f, f + 1])
        G["label_base"][int(f)], G["label_count"][int(f)] = int(lo), int(hi - lo)
    d = np.load(a.drop)
    G["drop"] = {int(f): np.sort(d["row"][d["file_idx"] == f]).astype(np.int64) for f in np.unique(d["file_idx"])}
    files = sorted({m["file"] for m in metas})
    G["rg_cum"] = {int(f[:3]): np.concatenate([[0], np.cumsum(row_group_rows(os.path.join(a.parquet_dir, f)))]) for f in files}
    G.update(tokens_dir=a.tokens_dir, parquet_dir=a.parquet_dir)
    print(f"labels {len(lab_f):,} | drop list {len(d['row']):,} | files {len(files)} | prepared in {time.time() - t0:.0f} s", flush=True)

    if a.workers > 1:
        with Pool(a.workers) as pool:
            results = pool.map(process_shard, metas, chunksize=1)
    else:
        results = [process_shard(m) for m in metas]

    bad = [r for r in results if r["problems"]]
    for r in bad[:20]:
        print("PROBLEM in shard", r["name"], "->", "; ".join(r["problems"]))
    good = [r for r in results if not r["problems"]]
    shard_names = np.array([r["name"] for r in good])
    out = {k: np.concatenate([r[k] for r in good]) for k in ("offset", "length", "topic", "top2", "conf1", "int_score", "score", "file_idx", "row")}
    out["shard_id"] = np.concatenate([np.full(len(r["length"]), i, np.uint16) for i, r in enumerate(good)])
    np.savez(a.out, shard_names=shard_names, **out)

    n_docs, tokens = len(out["length"]), int(out["length"].sum())
    topic_docs = np.bincount(out["topic"], minlength=256)[:24]
    topic_tokens = np.bincount(out["topic"], weights=out["length"], minlength=256)[:24]
    report = dict(shards_used=len(good), shards_with_problems=[dict(name=r["name"], problems=r["problems"]) for r in bad], documents=n_docs, tokens=tokens,
                  unlabeled_documents=int((out["topic"] == UNLABELED).sum()),
                  topic_documents=topic_docs.tolist(), topic_tokens=topic_tokens.tolist(), topic_token_share=(topic_tokens / topic_tokens.sum()).round(5).tolist(),
                  int_score_documents={int(k): int(v) for k, v in zip(*np.unique(out["int_score"], return_counts=True))},
                  seconds=round(time.time() - t0, 1))
    with open(os.path.splitext(a.out)[0] + "_report.json", "w") as f:
        json.dump(report, f, indent=1)
    print(f"documents {n_docs:,} | tokens {tokens:,} | unlabeled {report['unlabeled_documents']} | shards with problems {len(bad)} | {report['seconds']} s")
    print("natural topic share of the tokens:", report["topic_token_share"])
    if bad:
        sys.exit(1)


# ----------------------------------------------------------------------------------------------------------
# the help texts of the five commands
# ----------------------------------------------------------------------------------------------------------


_DOC_INDEX = """
pools.py index -- ONE ROW PER TRAINING DOCUMENT: where it sits in the token shards, how long it is, which topic, which quality score.

The topic labels and the quality scores are stored per (file, row) of the original parquet files; the token shards hold the documents of
20 row groups each, in row order, without the rows that exact deduplication dropped, every document ended by <|endoftext|> (50256).
So the j-th document of a shard is the j-th row of its row-group range that is not in the drop list, and the document borders are the
end-of-text markers. This script joins the two and CHECKS the join for every shard: the number of documents, and three numbers that the
tokenizer wrote into the meta file of the shard (tokens, sum of token_count, number of documents whose count differs) must be reproduced exactly.

  python pools.py index --tokens-dir TOK --labels .../merged/labels_all.npz --drop .../dedup_drop.npz \
         --parquet-dir .../fineweb-edu/sample/10BT --out TOK/doc_index.npz --workers 8

Output: doc_index.npz (arrays, one entry per document of the training files 0-12) and doc_index_report.json (counts, checks, natural topic shares).
The validation file (013) is left out. Documents without a label (none in files 0-12) would get topic 255.
"""


_DOC_MIXSET = """
pools.py mixset -- a training token file with a given TOPIC-GROUP mixture, drawn from the whole deduplicated corpus via the document index.

  weights   7 numbers (one per macro-group, see pools.py) that add up to 1; the topics inside a group keep their natural proportions
  tokens    size of the file; the number of tokens of a group is  tokens x weight  (the same method as WebOrganizer's select_training_data.py:
            a token budget per domain, documents of the domain are taken in random order until the budget is full)
  quality   --min-int-score 4 draws only documents whose educational score is at least 4 (the 'curated' variant)
Documents of the reserved validation shards (pools.py val) are never used. The budget of every topic is met EXACTLY: the last document drawn
for a topic is cut (and ends with <|endoftext|>), so one very long document cannot shift the shares. If a topic has too few documents for its budget
they are used again (the report says how many tokens are repeats). The documents are shuffled, so the training windows mix the topics.

  python pools.py mixset --tokens-dir TOK --index TOK/doc_index.npz --reserved TOK/mix/reserved_shards.txt \
        --weights 0.2 0.2 0.1 0.2 0.1 0.1 0.1 --tokens 4915200 --seed 1 --out TOK/mix/mix_001.bin
  python pools.py mixset ... --natural ...        the natural mixture (the corpus proportions of the groups)
"""


_DOC_CHECK = """
pools.py -- the training sequences of a run, taken from the 24 topic pools (pools.py build) in the proportions of a mixture.

  - the number of sequences of every topic is  total_sequences x weight  (largest-remainder rounding, so they add up exactly)
  - the sequences of a topic are DIFFERENT sequences (a random subset of its pool, no repetition); a mixture that asks for more than a pool holds is refused
  - the sequences of all the topics are shuffled together, so every step has (about) the mixture of the whole run; the realised shares are exact over the run
  - materialize() reads the sequences this GPU needs for ALL the steps into RAM once (the notes' lesson: reading windows of 1 KB from the network file system
    during training made the GPU wait for data); batch_for(step) is then a slice
  - the same seed gives the same sequences, on any number of GPUs

A weight spec is: 'natural' (the proportions of the pools), 'balanced' (the same share for each of the 24 topics), 24 numbers, or 7 numbers (the macro-groups of
pools.py; inside a group the topics keep their natural proportions).

  python pools.py check --pools-dir TOK/pools --weights natural --ctx 512 --steps 50 --batch 128      # a check: shares, no repeats, speed
"""


_DOC_BUILD = """
pools.py build -- split the deduplicated training corpus into one token file per topic (24 "pools"), the way WebOrganizer / RegMix prepare their domains.

A mixture is then trained by taking sequences from the pools in the proportions of the mixture (pools.py): no file has to be written for every mixture,
and no token is used twice inside a run as long as the pool is larger than what the mixture asks from it.

  - the documents of every topic are written one after the other (the order inside the pool is the order of the shards; the sampler shuffles)
  - the documents of the shards reserved for validation (pools.py val, any number of reserved_shards.txt files) are NEVER used
  - --min-score 3.5 keeps only documents with a (float) educational score >= 3.5, which is the same as int_score >= 4 (use a second --out for that pool)
  - the size of every pool is computed from the document index BEFORE anything is written, every worker writes its shards to the right offset of the final
    files (os.pwrite): no merge step and no temporary copy of the corpus; at the end the written size is checked against the index.

  python pools.py build --tokens-dir TOK --index TOK/doc_index.npz --reserved TOK/mix/reserved_shards.txt TOK/mix512/reserved_shards.txt \
         --out TOK/pools --workers 16
"""


_DOC_VAL = """
pools.py val -- a validation set with the SAME number of tokens for every one of the 24 topics (stratified), so that the loss of every topic
can be measured, and the shards that hold it are reserved: no mixture or training set will ever contain these documents.

  * the reserved shards are chosen at random among the shards that neither the CPU nor the GPU training pool uses
  * for each topic: documents of that topic from the reserved shards, in random order, at most --max-doc-tokens of each, until the block is full
  * val_topics.bin = 24 blocks of --tokens-per-topic tokens (a multiple of --ctx) + 1 padding token; val_topics.json = where each block is
Reading it as windows of ctx+1 tokens, the block of topic t holds windows  start_t / ctx ... start_t / ctx + n_windows - 1.

  python pools.py val --tokens-dir TOK --index TOK/doc_index.npz --out-dir TOK/mix --ctx 128
"""


COMMANDS = {"build": build_main, "val": val_main, "check": sampler_check, "mixset": mixset_main, "index": index_main}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python pools.py {index|build|val|check|mixset} [options]   (python pools.py <command> --help)")
        sys.exit(2)
    COMMANDS[sys.argv.pop(1)]()
