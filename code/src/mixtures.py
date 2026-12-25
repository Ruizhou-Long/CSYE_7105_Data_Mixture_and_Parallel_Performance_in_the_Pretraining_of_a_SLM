#!/usr/bin/env python3
"""
mixtures.py -- DESIGN of the training mixtures: which weights (7 macro-groups) each proxy run trains on.

  python mixtures.py make ...        the first stage: natural repetitions, the topic-balanced mixture and Dirichlet samples (RegMix / WebOrganizer style)
  python mixtures.py local ...       the second stage: mixtures near the natural one and along the way to the proposals of the regression
  python mixtures.py verify-set ...  the verification runs: the proposals of the regression, each with several training seeds
The analysis of the runs (regression, noise, decision rules, reports) is in mixture_analysis.py; the pools and the sampler in pools.py.

Every definition below was moved UNCHANGED from make_mixtures.py, make_local_mixtures.py and make_verification.py (the move was checked against the original scripts, see the README);
only the three main() functions got new names and take their --help text from the _DOC_* strings at the end.
"""
import argparse
import json
import sys

import numpy as np

from pools import GROUP_NAMES, GROUPS, expand_group_weights, load_meta


# ----------------------------------------------------------------------------------------------------------
# first stage
# ----------------------------------------------------------------------------------------------------------


def clip_redistribute(w, caps):
    """Clip the weights to the caps and share the excess among the others in proportion to their weights (repeated until nothing is over)."""
    w = np.asarray(w, dtype=np.float64).copy()
    fixed = np.zeros(len(w), dtype=bool)
    for _ in range(100):
        over = (w > caps + 1e-12) & ~fixed
        if not over.any():
            break
        w[over] = caps[over]
        fixed |= over
        free = ~fixed
        rest = 1.0 - w[fixed].sum()
        if rest < -1e-9 or w[free].sum() <= 0:
            raise ValueError("the caps cannot be met: the pools are too small for this many tokens per run")
        w[free] *= rest / w[free].sum()
    return w


def group_caps(pool_tokens, tokens_per_run, safety):
    """Largest weight of each group such that no topic of the group (which keeps its pool proportions) goes over its pool."""
    pt = np.asarray(pool_tokens, dtype=np.float64)
    cap_t = safety * pt / tokens_per_run
    caps = []
    for ids in GROUPS.values():
        within = pt[ids] / pt[ids].sum()
        caps.append(float(np.min(cap_t[ids] / within)))
    return np.array(caps)


def make_main():
    """Command-line entry of `mixtures.py make`: draws the mixtures of a swarm (natural repetitions, the topic-balanced mixture, Dirichlet samples), each limited so that no pool is used more than the safety share, and writes them to a json file."""
    ap = argparse.ArgumentParser(description=_DOC_MAKE, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools-dir", required=True)
    ap.add_argument("--n", type=int, default=256, help="number of sampled mixtures")
    ap.add_argument("--dims", type=int, choices=[7, 24], default=7)
    ap.add_argument("--style", choices=["webo", "regmix"], default="webo")
    ap.add_argument("--tau", type=float, default=2.0, help="temperature of the prior (webo)")
    ap.add_argument("--tokens-per-run", type=float, required=True)
    ap.add_argument("--safety", type=float, default=0.97)
    ap.add_argument("--conc-mult", type=float, default=1.0, help="1 = the papers' formula (Dirichlet(alpha * p) with p adding up to 1, so the concentration "
                    "is alpha in all and the mixtures are sparse); larger values (e.g. the number of dimensions) give mixtures closer to the prior")
    ap.add_argument("--natural-reps", type=int, default=4, help="the natural mixture with this many different training seeds")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = load_meta(a.pools_dir)
    pt = np.array(meta["tokens"], dtype=np.float64)
    nat24 = pt / pt.sum()
    if a.dims == 7:
        p_nat = np.array([pt[ids].sum() for ids in GROUPS.values()]) / pt.sum()
        caps = group_caps(pt, a.tokens_per_run, a.safety)
        names = GROUP_NAMES
    else:
        p_nat = nat24
        caps = a.safety * pt / a.tokens_per_run
        names = [str(i) for i in range(24)]
    if caps.sum() < 1:
        raise SystemExit(f"the pools hold only {caps.sum():.2f} of what one run needs")
    to24 = (lambda w: expand_group_weights(w, pt)) if a.dims == 7 else (lambda w: np.asarray(w))
    rng = np.random.default_rng([a.seed, 11])
    mixes = []
    for k in range(a.natural_reps):
        mixes.append(dict(kind="natural", w=p_nat.tolist(), train_seed=1234 + k))
    bal24 = np.full(24, 1 / 24)
    bal = np.array([bal24[ids].sum() for ids in GROUPS.values()]) if a.dims == 7 else bal24
    mixes.append(dict(kind="balanced", w=bal.tolist(), train_seed=1234))
    prior = (p_nat ** (1 / a.tau)) if a.style == "webo" else p_nat
    prior = prior / prior.sum()
    n_capped = 0
    for i in range(a.n):
        if a.style == "webo":
            alpha = float(np.exp(rng.uniform(np.log(0.1), np.log(10.0))))
            conc = alpha * prior * a.conc_mult
        else:
            alpha = float(rng.uniform(0.1, 5.0))
            conc = alpha * p_nat * a.conc_mult
        w = rng.dirichlet(np.maximum(conc, 1e-3))
        if (w > caps + 1e-12).any():
            n_capped += 1
            w = clip_redistribute(w, caps)
        mixes.append(dict(kind="dirichlet", alpha=round(alpha, 4), w=w.tolist(), train_seed=1234))
    for i, m in enumerate(mixes):
        m["id"] = i
        m["name"] = f"sw{i:04d}"
        m["w24"] = to24(np.array(m["w"])).tolist()
        m["max_cap_ratio"] = float(np.max(np.array(m["w24"]) * a.tokens_per_run / pt))
    W = np.array([m["w"] for m in mixes if m["kind"] == "dirichlet"])
    with open(a.out, "w") as f:
        json.dump(dict(dims=a.dims, names=names, style=a.style, tau=a.tau, tokens_per_run=a.tokens_per_run, safety=a.safety, seed=a.seed, mixtures=mixes), f, indent=1)
    print(f"{len(mixes)} mixtures ({a.natural_reps} natural, 1 balanced, {a.n} sampled, {n_capped} of them clipped by the pool sizes) -> {a.out}")
    print(f"{'domain':<12}{'natural':>9}{'cap':>8}{'min':>8}{'median':>8}{'max':>8}   (weights of the sampled mixtures)")
    for j in range(len(p_nat)):
        print(f"{names[j]:<12}{p_nat[j]:>9.3f}{min(caps[j], 9.99):>8.3f}{W[:, j].min():>8.3f}{np.median(W[:, j]):>8.3f}{W[:, j].max():>8.3f}")
    print(f"largest weight / natural share over all sampled mixtures: {float((W / p_nat).max()):.1f}x; mixtures with a domain under 1%: {int((W < 0.01).any(axis=1).sum())}; "
          f"with a domain above 50%: {int((W > 0.5).any(axis=1).sum())}; the mean distance to the natural mixture (half the L1): {float(0.5 * np.abs(W - p_nat).sum(axis=1).mean()):.2f}")


# ----------------------------------------------------------------------------------------------------------
# second stage: near the natural mixture and along the paths to the proposals
# ----------------------------------------------------------------------------------------------------------


def radius_to_conc(p, radius, rng, n=400):
    """The concentration c such that Dirichlet(c * p) has a mean distance (half the L1 distance) of `radius` to p (bisection on a simulation)."""
    lo, hi = 1.0, 1e5
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        d = 0.5 * np.abs(rng.dirichlet(np.maximum(mid * p, 1e-3), size=n) - p).sum(axis=1).mean()
        lo, hi = (mid, hi) if d > radius else (lo, mid)
    return float(np.sqrt(lo * hi))


def local_main():
    """Command-line entry of `mixtures.py local`: draws the mixtures of the second stage, close to a base mixture and to the proposals (see _DOC_LOCAL)."""
    ap = argparse.ArgumentParser(description=_DOC_LOCAL, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--proposals", nargs="*", default=[])
    ap.add_argument("--pools-dir", required=True)
    ap.add_argument("--tokens", type=float, required=True)
    ap.add_argument("--per-radius", type=int, default=6)
    ap.add_argument("--per-proposal", type=int, default=6)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = json.load(open(a.base))
    pt = np.array(load_meta(a.pools_dir)["tokens"], dtype=float)
    p_nat = np.array([pt[v].sum() for v in GROUPS.values()]) / pt.sum()
    caps = group_caps(pt, a.tokens, 0.97)
    rng = np.random.default_rng([a.seed, 5])
    new = []

    def add(kind, w, note):
        w = np.asarray(w, float)
        w = clip_redistribute(w, caps) if (w > caps + 1e-12).any() else w
        w /= w.sum()
        new.append(dict(kind=kind, note=note, w=w.tolist(), train_seed=1234))

    for r in (0.03, 0.06, 0.10, 0.15):
        c = radius_to_conc(p_nat, r, rng)
        for _ in range(a.per_radius):
            add("local_natural", rng.dirichlet(np.maximum(c * p_nat, 1e-3)), f"radius {r}")
    props = {}
    for f in a.proposals:
        for nm, c in (json.load(open(f)).get("constrained") or {}).items():
            props[nm] = np.array(c["weights"], float)
    for nm, w in props.items():
        for al in (0.25, 0.5, 0.75, 1.0):
            add("path", p_nat + al * (w - p_nat), f"{nm} alpha {al}")
        c = radius_to_conc(w / w.sum(), 0.05, rng)
        for _ in range(a.per_proposal):
            add("local_prop", rng.dirichlet(np.maximum(c * w / w.sum(), 1e-3)), f"around {nm}")
    nid = max(m["id"] for m in base["mixtures"]) + 1
    for i, m in enumerate(new):
        m["id"] = nid + i
        m["name"] = f"sw{m['id']:04d}"
        m["w24"] = expand_group_weights(np.array(m["w"]), pt).tolist()
        m["max_cap_ratio"] = float(np.max(np.array(m["w24"]) * a.tokens / pt))
    base["mixtures"] = base["mixtures"] + new
    json.dump(base, open(a.out, "w"), indent=1)
    d = [0.5 * np.abs(np.array(m["w"]) - p_nat).sum() for m in new]
    print(f"{len(new)} new mixtures, ids {nid}..{nid + len(new) - 1} -> {a.out}  (proposals used: {list(props)})")
    for kind in ("local_natural", "path", "local_prop"):
        dd = [x for m, x in zip(new, d) if m["kind"] == kind]
        if dd:
            print(f"  {kind:<14}{len(dd):>3} mixtures, distance to natural {min(dd):.3f} to {max(dd):.3f}")


# ----------------------------------------------------------------------------------------------------------
# verification runs
# ----------------------------------------------------------------------------------------------------------


def verify_set_main():
    """Command-line entry of `mixtures.py verify-set`: builds the verification runs of the proposals (several training seeds, 1 billion tokens by default) and any extra mixtures given by hand."""
    ap = argparse.ArgumentParser(description=_DOC_VERIFY_SET, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proposals", nargs="+", required=True)
    ap.add_argument("--pools-dir", required=True)
    ap.add_argument("--tokens", type=float, default=1e9)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1234, 4321])
    ap.add_argument("--extra", nargs="*", default=[], help="more mixtures by hand: name=w1,...,w7 (7 groups, adding up to 1)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pt = np.array(load_meta(a.pools_dir)["tokens"], dtype=float)
    mixes = []

    def add(name, w, kind, objective=None):
        w = np.asarray(w, float)
        w /= w.sum()
        w24 = expand_group_weights(w, pt)
        for sd in a.seeds:
            mixes.append(dict(name=f"{name}_s{sd}", kind=kind, objective=objective, w=w.tolist(), w24=w24.tolist(), train_seed=sd,
                              max_cap_ratio=float(np.max(w24 * a.tokens / pt))))
    for f in a.proposals:
        d = json.load(open(f))
        for nm, c in (d.get("constrained") or {}).items():
            add(f"prop_{nm}", c["weights"], "proposal", c["objective"])
    for e in a.extra:
        nm, ws = e.split("=")
        add(nm, [float(x) for x in ws.split(",")], "extra")
    for i, m in enumerate(mixes):
        m["id"] = i
    bad = [m["name"] for m in mixes if m["max_cap_ratio"] > 0.97]
    if bad:
        raise SystemExit(f"these would repeat data (more tokens than a pool holds): {bad}")
    json.dump(dict(dims=7, names=GROUP_NAMES, tokens_per_run=a.tokens, mixtures=mixes), open(a.out, "w"), indent=1)
    print(f"{len(mixes)} verification runs -> {a.out}")
    for m in mixes:
        print(f"  {m['id']:>2} {m['name']:<24} " + " ".join(f"{x:.3f}" for x in m["w"]) + f"   (largest use of a pool: {m['max_cap_ratio']:.2f})")


# ----------------------------------------------------------------------------------------------------------
# the help texts of the three commands
# ----------------------------------------------------------------------------------------------------------


_DOC_MAKE = """
mixtures.py make -- the training mixtures of the proxy swarm, sampled the way RegMix / WebOrganizer do it.

  RegMix       pi ~ Dirichlet(lambda * p), p = the token distribution of the corpus, lambda in [0.1, 5.0]  (a small lambda gives sparse mixtures that reach the
               extremes 0% and 100%, a large one gives mixtures close to the corpus)
  WebOrganizer p is the corpus distribution SOFTENED with a temperature tau = 2 (p ~ share^(1/tau)); log(alpha) ~ Uniform(log 0.1, log 10); pi ~ Dirichlet(alpha * p)
  (--style regmix | webo; default webo)

The availability of the data is respected (RegMix lists the 'infinite data assumption' as a limitation): a topic cannot get more tokens than its pool holds,
so a sampled mixture whose weight of a topic is above  safety * pool tokens / tokens per run  is clipped to that cap and the rest is shared by the other topics
(in proportion to their weights). With --dims 7 the sampling is over the 7 macro-groups of pools.py (the topics inside a group keep the proportions of
their pools); with --dims 24 over the 24 topics.

The file starts with the reference mixtures (the natural mixture with several training seeds, to measure the noise of one run, and the topic-balanced one),
followed by the sampled ones.

  python mixtures.py make --pools-dir TOK/pools --n 256 --dims 7 --tokens-per-run 250000000 --out TOK/mix/swarm.json
"""


_DOC_LOCAL = """
mixtures.py local -- the second stage of the swarm: mixtures NEAR the natural one and along the way to the proposals, appended to the mixture file (new ids).

Why: the first 62 runs are spread over the whole simplex (RegMix / WebOrganizer sampling). The regression predicts them within about 0.016 (natural validation) but the question that
matters, "is there a mixture that is better on a target and costs at most 0.01 on the others", is decided in the neighbourhood of the natural mixture, where the first stage has
few points. Three kinds of runs:
  local_natural  Dirichlet around the natural mixture at four radii (the mean distance to it: 0.03, 0.06, 0.10, 0.15)
  path           the points alpha = 0.25, 0.5, 0.75, 1.0 of the line from the natural mixture to every constrained proposal of mixture_analysis.py fit: the first direct test of "does the
                 predicted improvement appear, and how far along the line"
  local_prop     Dirichlet around every proposal (radius 0.05)
The ids of the first file are kept; the new ones continue after its largest id, so that mixture_analysis.py fit can use the two stages together.

  python mixtures.py local --base TOK/mix/swarm_7g_256.json --proposals results/swarm/prop1.json --pools-dir TOK/pools --tokens 500000000 --out TOK/mix/swarm_7g_plus.json
"""


_DOC_VERIFY_SET = """
mixtures.py verify-set -- the mixtures of the VERIFICATION runs (51M, 1B tokens): the proposals of the regression, trained for real.

Reads the 'constrained' proposals of mixture_analysis.py fit (--out file) and writes a mixture file in the format of mixtures.py make, so that the workers (slurm/swarm_worker.sbatch)
can run it unchanged. Every proposal gets the training seeds given (2 by default), because one run is not a proof: the noise of one run is about 0.003 (natural validation).
The natural mixture, the topic-balanced one and the best sampled mixture of the swarm are NOT repeated: chk1b has them already at 1B tokens with the same recipe
(4 natural runs, balanced, 11 sampled), evaluated. A proposal is accepted only if it is checked against those: see mixture_analysis.py verify.

  python mixtures.py verify-set --proposals results/swarm/prop1.json --pools-dir TOK/pools --tokens 1000000000 --out TOK/mix/verify.json
"""


COMMANDS = {"make": make_main, "local": local_main, "verify-set": verify_set_main}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python mixtures.py {make|local|verify-set} [options]   (python mixtures.py <command> --help)")
        sys.exit(2)
    COMMANDS[sys.argv.pop(1)]()
