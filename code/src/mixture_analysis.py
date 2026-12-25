#!/usr/bin/env python3
"""
mixture_analysis.py -- ANALYSIS of the proxy runs: what the data say about the mixtures, and the decision rules that were written down before.

  python mixture_analysis.py tokens ...   how many tokens per proxy run? rank agreement of two budgets over the targets (the rule R4)
  python mixture_analysis.py noise ...    every evaluation target: noise of a run, spread between mixtures, signal/noise, agreement between budgets
  python mixture_analysis.py fit ...      the regression (ridge and gradient boosting) of every target on the mixture, cross-validated, with constrained proposals
  python mixture_analysis.py path ...     what the second-stage runs say along the line from the natural mixture to each proposal
  python mixture_analysis.py extra ...    picks of the second stage written as proposals, to be verified like the regression's
  python mixture_analysis.py verify ...   the verification runs against the natural runs: the decision rule (>= 3 noises, every seed, constraints within 2x)
The mixtures themselves are designed in mixtures.py.

Every definition below was moved UNCHANGED from fit_swarm.py, task_noise.py, analyze_token_check.py, path_report.py, verify_report.py,
make_extra_proposals.py (the move was checked against the original scripts, see the README). The only edits: the six main() functions got new names (the *_main of each command); functions
that had the same name in several scripts but different code were renamed per use (load_noise, load_tokens ...); the identical copies of
load() and of the constants MC, OOD, D4 appear once (load_eval, ...); the three rank-correlation helpers are one (ranks, spearman).
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

from mixtures import clip_redistribute, group_caps
from pools import GROUP_NAMES, GROUPS, load_meta


# ----------------------------------------------------------------------------------------------------------
# targets and constants (identical in all the scripts: written once)
# ----------------------------------------------------------------------------------------------------------


MC = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "sciq", "mmlu"]
OOD = ["wikitext103", "ag_news", "imdb", "arxiv_abstracts", "code_humaneval"]
# the targets with a signal-to-noise ratio of about 5 or more at this scale (task_noise.py): the validation losses, the two composites (commonsense = HellaSwag and PIQA,
# domains = the four text domains of DOMAIN4 in fit, path and verify; the noise command averages all five), and the tasks that are stable on their own. ARC, SciQ and MMLU are dominated by the noise of training and are not fitted by default.
DOMAIN4 = ["wikitext103", "ag_news", "imdb", "arxiv_abstracts"]           # the composite WITHOUT the code problems: at 0.5B tokens the noise of the 4 natural runs is 0.069 for code, 0.001 to 0.005 for these
TARGETS = ["natural_val", "topic_macro", "commonsense", "domains", "hellaswag", "piqa", "wikitext103", "imdb", "arxiv_abstracts"]
ALL_TARGETS = list(dict.fromkeys(TARGETS + ["answer_bpb", "other_domain_bpb"] + MC + OOD))


D4 = ["wikitext103", "ag_news", "imdb", "arxiv_abstracts"]


SHOW_PATH = ["natural_val", "topic_macro", "commonsense", "hellaswag", "piqa", "domains", "wikitext103", "ag_news", "imdb", "arxiv_abstracts"]


SHOW = ["natural_val", "topic_macro", "commonsense", "domains", "hellaswag", "piqa", "wikitext103", "ag_news", "imdb", "arxiv_abstracts"]


# ----------------------------------------------------------------------------------------------------------
# the rank correlation, written once: ties get the mean rank (three scripts had three copies; on the real data fit and noise print the same numbers with this one)
# ----------------------------------------------------------------------------------------------------------


def ranks(x):
    """Ranks of the values (0 = the smallest); tied values get the mean rank. Used for the Spearman correlation."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):                                   # ties get the mean rank
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------------------------------------------------
# python mixture_analysis.py tokens: the token budget of a proxy run (rule R4)
# ----------------------------------------------------------------------------------------------------------


def boot(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        v = spearman(np.asarray(a)[i], np.asarray(b)[i])
        if v == v:
            vals.append(v)
    return np.percentile(vals, [5, 95]) if vals else (float("nan"), float("nan"))


def load_tokens(root):
    """Read the final validation loss (and the evaluation means, if they exist) of every run folder sw* under root; returns a dictionary by run number."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "sw*"))):
        f = os.path.join(d, "summary_n1.json")
        if not os.path.exists(f):
            continue
        s = json.load(open(f))
        i = int(os.path.basename(d)[2:])
        row = dict(natural_val=s["final_val_loss"], topic_macro=s.get("topic_val_macro"))
        e = os.path.join(d, "eval.json")
        if os.path.exists(e):
            ev = json.load(open(e))
            row["answer_bpb"], row["other_domain_bpb"] = ev.get("mc_bpb_mean"), ev.get("ood_bpb_mean")
        out[i] = row
    return out


def tokens_main():
    """Command-line entry of `mixture_analysis.py tokens`: compares the same mixtures trained with a short and with a long token budget (see _DOC_TOKENS)."""
    ap = argparse.ArgumentParser(description=_DOC_TOKENS, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--short", required=True)
    ap.add_argument("--long", required=True)
    ap.add_argument("--mixtures", required=True)
    a = ap.parse_args()
    mix = json.load(open(a.mixtures))["mixtures"]
    kind = {m["id"]: m["kind"] for m in mix}
    A, B = load_tokens(a.short), load_tokens(a.long)
    ids = sorted(set(A) & set(B))
    print(f"runs: short {len(A)}, long {len(B)}, in both {len(ids)}")
    nat = [i for i in ids if kind[i] == "natural"]
    oth = [i for i in ids if kind[i] != "natural"]
    targets = [t for t in ("natural_val", "topic_macro", "answer_bpb", "other_domain_bpb") if all(A[i].get(t) is not None and B[i].get(t) is not None for i in ids)]
    print(f"natural runs: {nat}; other mixtures: {len(oth)}; targets available: {targets}\n")
    print(f"{'target':<18}{'budget':<7}{'noise of 1 run':>15}{'spread of mixtures':>20}{'signal / noise':>16}")
    for t in targets:
        for name, D in (("short", A), ("long", B)):
            sd = np.std([D[i][t] for i in nat], ddof=1) if len(nat) > 1 else float("nan")
            spread = np.std([D[i][t] for i in oth], ddof=1)
            print(f"{t:<18}{name:<7}{sd:>15.4f}{spread:>20.4f}{spread / sd:>16.1f}")
    print(f"\n{'target':<18}{'Spearman, all':>15}{'Spearman, not natural':>24}{'90% interval':>20}")
    mins = []
    for t in targets:
        sa, sb = [A[i][t] for i in ids], [B[i][t] for i in ids]
        oa, ob = [A[i][t] for i in oth], [B[i][t] for i in oth]
        r_all, r_oth, (lo, hi) = spearman(sa, sb), spearman(oa, ob), boot(oa, ob)
        if t in ("natural_val", "topic_macro", "answer_bpb"):
            mins.append(r_oth)
        print(f"{t:<18}{r_all:>15.2f}{r_oth:>24.2f}{f'[{lo:.2f}, {hi:.2f}]':>20}")
    if mins:
        r = min(mins)
        verdict = "short budget, N = 256" if r >= 0.9 else "middle budget, N = 128" if r >= 0.8 else "long budget, N = 64"
        print(f"\nsmallest correlation of the three targets over the {len(oth)} non-natural mixtures: r = {r:.2f}  ->  {verdict}")
        print("(with 12 mixtures one correlation is uncertain by about +-0.15: read the interval, and the signal-to-noise ratio, before the number)")


# ----------------------------------------------------------------------------------------------------------
# python mixture_analysis.py noise: noise, spread and signal/noise of every target
# ----------------------------------------------------------------------------------------------------------


def load_noise(root):
    """Read the evaluations of every run folder under root (losses, accuracies, bits per byte and the means commonsense, domains, answers_mean) for the noise estimate; returns a dictionary by run number."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "sw*"))):
        f, e = os.path.join(d, "summary_n1.json"), os.path.join(d, "eval.json")
        if not (os.path.exists(f) and os.path.exists(e)):
            continue
        s, ev = json.load(open(f)), json.load(open(e))
        r = {"natural_val": s["final_val_loss"], "topic_macro": s.get("topic_val_macro")}
        for t in MC:
            if t in ev["mc"]:
                r[t] = ev["mc"][t]["bpb"]
                r[t + "_acc_norm"] = ev["mc"][t]["acc_norm"]
        for t in OOD:
            if t in ev["ood"]:
                r[t] = ev["ood"][t]["bpb"]
        if all(t in r for t in ("hellaswag", "piqa")):
            r["commonsense"] = (r["hellaswag"] + r["piqa"]) / 2
        if all(t in r for t in OOD):
            r["domains"] = float(np.mean([r[t] for t in OOD]))
        if all(t in r for t in MC):
            r["answers_mean"] = float(np.mean([r[t] for t in MC]))
        out[int(os.path.basename(d)[2:])] = r
    return out


def noise_main():
    """Command-line entry of `mixture_analysis.py noise`: the noise of every target, from the natural runs of the result folders given with --roots (see _DOC_NOISE)."""
    ap = argparse.ArgumentParser(description=_DOC_NOISE, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mixtures", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    a = ap.parse_args()
    kind = {m["id"]: m["kind"] for m in json.load(open(a.mixtures))["mixtures"]}
    B = [(r.split("=")[0], load_noise(r.split("=", 1)[1])) for r in a.roots]
    for name, d in B:
        print(f"{name}: {len(d)} evaluated runs")
    ids = sorted(set.intersection(*[set(d) for _, d in B])) if B else []
    nat = [i for i in ids if kind[i] == "natural"]
    oth = [i for i in ids if kind[i] != "natural"]
    targets = [t for t in ["natural_val", "topic_macro", "commonsense", "domains", "answers_mean"] + MC + OOD if all(t in B[0][1][i] for i in ids)]
    print(f"in all batches: {len(ids)} runs ({len(nat)} natural, {len(oth)} other mixtures)\n")
    head = f"{'target':<17}" + "".join(f"{n + ' noise':>14}{'spread':>9}{'S/N':>6}" for n, _ in B)
    if len(B) == 2:
        head += f"{'Spearman':>10}{'ceiling':>9}"
    print(head)
    counted = []
    for t in targets:
        row, sn_all, ceil = f"{t:<17}", [], []
        for name, d in B:
            sd = float(np.std([d[i][t] for i in nat], ddof=1)) if len(nat) > 1 else float("nan")
            sp = float(np.std([d[i][t] for i in oth], ddof=1))
            sn = sp / sd if sd > 0 else float("nan")
            sn_all.append(sn)
            true_sd = np.sqrt(max(sp ** 2 - sd ** 2, 1e-12))
            ceil.append(true_sd ** 2 / (true_sd ** 2 + sd ** 2))
            row += f"{sd:>14.4f}{sp:>9.4f}{sn:>6.1f}"
        if len(B) == 2:
            r = spearman([B[0][1][i][t] for i in oth], [B[1][1][i][t] for i in oth])
            row += f"{r:>10.2f}{min(ceil):>9.2f}"
            if min(sn_all) >= 5 and t not in ("answers_mean",) and t not in ("commonsense", "domains"):
                counted.append((t, r))
        print(row + ("   <- S/N below 5" if min(sn_all) < 5 else ""))
    if len(B) == 2 and counted:
        r_min = min(r for _, r in counted)
        verdict = "short budget, N = 256" if r_min >= 0.9 else "middle budget, N = 128" if r_min >= 0.8 else "long budget, N = 64"
        print(f"\nREVISED R4: targets with S/N >= 5 in both budgets: {[t for t, _ in counted]}")
        print(f"   smallest Spearman over the {len(oth)} non-natural mixtures: {r_min:.2f} ({min(counted, key=lambda x: x[1])[0]})  ->  {verdict}")
    print("\nthe accuracy of the answers (acc_norm; chance is 0.25 for 4 choices, 0.5 for PIQA) of the natural runs and of the extreme mixtures, first batch:")
    d = B[0][1]
    for t in MC:
        k = t + "_acc_norm"
        if all(k in d[i] for i in ids):
            nm = np.mean([d[i][k] for i in nat])
            lo = min(oth, key=lambda i: d[i][k]); hi = max(oth, key=lambda i: d[i][k])
            print(f"   {t:<14} natural {nm:.3f} | best mixture {hi}: {d[hi][k]:.3f} | worst {lo}: {d[lo][k]:.3f}")


# ----------------------------------------------------------------------------------------------------------
# python mixture_analysis.py fit: the regression of a target on the mixture
# ----------------------------------------------------------------------------------------------------------


def load_runs(roots, mix):
    """Collect the weights of every mixture (X) and the targets of its run (Y) from the result folders, for the regression; returns X, the targets by name and the run numbers."""
    byid = {m["id"]: m for m in mix}
    X, Y, ids = [], {t: [] for t in ALL_TARGETS}, []
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, "sw*"))):
            f = os.path.join(d, "summary_n1.json")
            if not os.path.exists(f):
                continue
            i = int(os.path.basename(d)[2:])
            s = json.load(open(f))
            e = json.load(open(os.path.join(d, "eval.json"))) if os.path.exists(os.path.join(d, "eval.json")) else {}
            row = {"natural_val": s["final_val_loss"], "topic_macro": s.get("topic_val_macro"), "answer_bpb": e.get("mc_bpb_mean"), "other_domain_bpb": e.get("ood_bpb_mean")}
            for t in MC:
                row[t] = e.get("mc", {}).get(t, {}).get("bpb")
            for t in OOD:
                row[t] = e.get("ood", {}).get(t, {}).get("bpb")
            row["commonsense"] = (row["hellaswag"] + row["piqa"]) / 2 if row["hellaswag"] is not None and row["piqa"] is not None else None
            row["domains"] = float(np.mean([row[t] for t in DOMAIN4])) if all(row[t] is not None for t in DOMAIN4) else None
            X.append(byid[i]["w"])
            ids.append(i)
            for t in ALL_TARGETS:
                Y[t].append(row.get(t))
    return np.array(X), {t: np.array([np.nan if v is None else v for v in Y[t]], dtype=float) for t in ALL_TARGETS}, ids


def quad_features(X):
    X = np.asarray(X)[:, :-1]                                  # the weights add up to 1: one of them is redundant
    cols = [np.ones((len(X), 1)), X]
    cols += [np.stack([X[:, i] * X[:, j] for i in range(X.shape[1]) for j in range(i, X.shape[1])], axis=1)]
    return np.hstack(cols)


class Ridge:
    name = "ridge (quadratic)"

    def __init__(self, lam=1e-3):
        self.lam = lam

    def fit(self, X, y):
        F = quad_features(X)
        self.mu, self.sd = F[:, 1:].mean(0), F[:, 1:].std(0) + 1e-12
        F = np.hstack([F[:, :1], (F[:, 1:] - self.mu) / self.sd])
        P = self.lam * len(y) * np.eye(F.shape[1])
        P[0, 0] = 0
        self.beta = np.linalg.solve(F.T @ F + P, F.T @ y)
        return self

    def predict(self, X):
        F = quad_features(X)
        F = np.hstack([F[:, :1], (F[:, 1:] - self.mu) / self.sd])
        return F @ self.beta


def make_models():
    """The regression models of the study: two ridge regressions and, when the packages are installed, gradient boosting (LightGBM and scikit-learn HistGradientBoosting)."""
    models = [lambda: Ridge(1e-3), lambda: Ridge(3e-2)]
    try:
        import lightgbm as lgb

        class LGB:
            name = "LightGBM"

            def fit(self, X, y):
                self.m = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.01, num_leaves=8, min_child_samples=5, subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
                                           verbose=-1).fit(X, y)
                return self

            def predict(self, X):
                return self.m.predict(X)
        models.append(LGB)
    except Exception:
        pass
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor as H

        class HGB:
            name = "sklearn HistGradientBoosting"

            def fit(self, X, y):
                self.m = H(max_iter=500, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=5).fit(X, y)
                return self

            def predict(self, X):
                return self.m.predict(X)
        models.append(HGB)
    except Exception:
        pass
    return models


def cv_predictions(make, X, y, k=5, seed=0, repeats=3):
    """Out-of-fold predictions of a model: k-fold cross-validation repeated with different shuffles; the predictions of every run are averaged."""
    pred, cnt = np.zeros(len(y)), np.zeros(len(y))
    for r in range(repeats):
        order = np.random.default_rng((seed, r)).permutation(len(y))
        for f in range(k):
            te = order[f::k]
            tr = np.setdiff1d(order, te)
            pred[te] += make().fit(X[tr], y[tr]).predict(X[te])
            cnt[te] += 1
    return pred / cnt


def candidates(n, p_nat, caps, style_tau, conc_mult, seed):
    """n random candidate mixtures from a Dirichlet distribution around the natural mixture (flattened by style_tau), each clipped to the
    availability caps of the groups."""
    rng = np.random.default_rng([seed, 99])
    prior = p_nat ** (1 / style_tau)
    prior /= prior.sum()
    out = np.empty((n, len(p_nat)))
    for i in range(n):
        alpha = float(np.exp(rng.uniform(np.log(0.1), np.log(10.0))))
        w = rng.dirichlet(np.maximum(alpha * prior * conc_mult, 1e-3))
        out[i] = clip_redistribute(w, caps) if (w > caps + 1e-12).any() else w
    return out


def fit_main():
    """Command fit (the method of RegMix): one regression per target from the mixture weights to the loss, cross-validation, a large set of
    candidate mixtures run through the best model, and the weights of the best predicted candidates averaged into the proposal. With --spec it
    also gives the constrained proposals."""
    ap = argparse.ArgumentParser(description=_DOC_FIT, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--mixtures", required=True)
    ap.add_argument("--pools-dir", required=True)
    ap.add_argument("--tokens-per-run", type=float, required=True, help="of the FINAL runs the proposal is meant for (decides the availability caps)")
    ap.add_argument("--n-candidates", type=int, default=100000)
    ap.add_argument("--local-candidates", type=int, default=60000, help="more candidates NEAR the natural mixture and around the observed runs (the global ones are sparse there)")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--conc-mult", type=float, default=7.0)
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--objective", default=None, help="a target to MINIMISE under constraints, e.g. commonsense")
    ap.add_argument("--spec", action="append", default=[], help="several constrained objectives in one run: name=objective|target:delta,target:delta, e.g. "
                    "commonsense=commonsense|natural_val:0.01+domains:0.01 (the constraints are separated by + or by a comma; may be repeated)")
    ap.add_argument("--constraints", nargs="*", default=[], help="target:delta = the predicted target may be at most delta above its prediction for the natural mixture, e.g. natural_val:0.02 wikitext103:0.03")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    mixf = json.load(open(a.mixtures))
    X, Y, ids = load_runs(a.roots, mixf["mixtures"])
    pt = np.array(load_meta(a.pools_dir)["tokens"], dtype=float)
    p_nat = np.array([pt[v].sum() for v in GROUPS.values()]) / pt.sum()
    caps = group_caps(pt, a.tokens_per_run, 0.97)
    cand = candidates(a.n_candidates, p_nat, caps, mixf.get("tau", 2.0), a.conc_mult, 1)
    if a.local_candidates > 0:
        rng_l = np.random.default_rng([1, 321])
        loc = []
        for k in range(a.local_candidates):
            c0 = p_nat if k % 2 == 0 else X[int(rng_l.integers(0, len(X)))]          # around the natural mixture, or around an observed mixture
            conc = float(np.exp(rng_l.uniform(np.log(30), np.log(1500))))            # from loose (distance about 0.15) to tight (about 0.02)
            w = rng_l.dirichlet(np.maximum(conc * c0, 1e-3))
            loc.append(clip_redistribute(w, caps) if (w > caps + 1e-12).any() else w)
        cand = np.vstack([cand, np.array(loc), X, p_nat[None, :]])
        print(f"candidates: {a.n_candidates:,} global + {a.local_candidates:,} local + the {len(X)} observed mixtures and the natural one")
    nat_idx = [k for k, i in enumerate(ids) if [m for m in mixf["mixtures"] if m["id"] == i][0]["kind"] == "natural"]
    print(f"{len(ids)} runs, {len(nat_idx)} of them natural; {a.n_candidates:,} candidate mixtures over {len(p_nat)} groups")
    proposals, fitted, pred_nat = {}, {}, {}
    specs = {}
    for sp in a.spec:
        nm, rest = sp.split("=", 1)
        obj, cons = (rest.split("|", 1) + [""])[:2]
        specs[nm] = (obj, {c.split(":")[0]: float(c.split(":")[1]) for c in re.split(r"[+,]", cons) if c})
    if a.objective:
        specs["objective"] = (a.objective, {c.split(":")[0]: float(c.split(":")[1]) for c in a.constraints})
    wanted = list(dict.fromkeys(list(a.targets) + [o for o, _ in specs.values()] + [c for _, cs in specs.values() for c in cs]))
    for t in wanted:
        y = Y[t]
        ok = ~np.isnan(y)
        if ok.sum() < 20:
            print(f"\n[{t}] only {int(ok.sum())} runs with this target: skipped")
            continue
        Xt, yt = X[ok], y[ok]
        noise = float(np.std(y[nat_idx], ddof=1)) if len(nat_idx) > 1 and not np.isnan(y[nat_idx]).any() else float("nan")
        print(f"\n[{t}] {int(ok.sum())} runs; range {yt.min():.4f} to {yt.max():.4f}; noise of one run (natural runs) {noise:.4f}")
        print(f"   {'model':<30}{'CV Spearman':>12}{'CV MAE':>10}{'MAE / noise':>13}")
        best, best_s = None, -9
        for make in make_models():
            pred = cv_predictions(make, Xt, yt)
            s, mae = spearman(pred, yt), float(np.mean(np.abs(pred - yt)))
            name = make().name + (f" lam={make().lam:g}" if hasattr(make(), "lam") else "")
            print(f"   {name:<30}{s:>12.3f}{mae:>10.4f}{(mae / noise if noise and noise > 0 else float('nan')):>13.1f}")
            if s > best_s:
                best, best_s, best_name = make, s, name
        model = best().fit(Xt, yt)
        pc = model.predict(cand)
        top = np.argsort(pc)[:a.top]
        w = cand[top].mean(axis=0)
        w /= w.sum()
        pw = float(model.predict(w[None, :])[0])
        pn = float(model.predict(p_nat[None, :])[0])
        print(f"   best model: {best_name}. proposal = the mean of the best {a.top} candidates:")
        print("   " + ", ".join(f"{GROUP_NAMES[j]} {w[j]:.3f} (natural {p_nat[j]:.3f})" for j in range(len(w))))
        print(f"   predicted {t}: proposal {pw:.4f} against natural {pn:.4f} (difference {pw - pn:+.4f}, {(abs(pw - pn) / noise if noise and noise > 0 else float('nan')):.1f} noises); distance to natural {0.5 * np.abs(w - p_nat).sum():.2f}")
        proposals[t] = dict(weights=w.tolist(), model=best_name, cv_spearman=best_s, predicted=pw, predicted_natural=pn, noise=noise)
        fitted[t], pred_nat[t] = model, pn
    constrained = {}
    for nm, (obj, cons) in specs.items():
        if obj not in fitted:
            print(f"\n[{nm}] the objective {obj} was not fitted (too few runs with it): skipped")
            continue
        keep = np.ones(len(cand), dtype=bool)
        for c, delta in cons.items():
            if c in fitted:
                keep &= fitted[c].predict(cand) <= pred_nat[c] + delta
        n_ok = int(keep.sum())
        print(f"\nCONSTRAINED [{nm}]: minimise {obj} with " + (", ".join(f"{c} <= natural + {d}" for c, d in cons.items()) or "no constraint") + f": {n_ok:,} of {len(cand):,} candidates are allowed")
        if n_ok < a.top:
            print("   too few candidates satisfy the constraints: loosen them")
            continue
        ok_idx = np.flatnonzero(keep)
        order = ok_idx[np.argsort(fitted[obj].predict(cand[ok_idx]))[:a.top]]
        w1 = cand[order[0]]
        print("   the best single candidate: " + ", ".join(f"{GROUP_NAMES[j]} {w1[j]:.3f}" for j in range(len(w1))) + f"; predicted {obj} {float(fitted[obj].predict(w1[None, :])[0]):.4f}")
        w = cand[order].mean(axis=0)
        w /= w.sum()
        print("   " + ", ".join(f"{GROUP_NAMES[j]} {w[j]:.3f} (natural {p_nat[j]:.3f})" for j in range(len(w))) + f"; distance to natural {0.5 * np.abs(w - p_nat).sum():.2f}")
        rows = {t: (float(fitted[t].predict(w[None, :])[0]), pred_nat[t]) for t in fitted}
        print("   predicted for the proposal against natural: " + ", ".join(f"{t} {v:.4f} vs {n:.4f} ({v - n:+.4f})" for t, (v, n) in rows.items()))
        constrained[nm] = dict(objective=obj, constraints=cons, weights=w.tolist(), predicted={t: v for t, (v, n) in rows.items()}, predicted_natural={t: n for t, (v, n) in rows.items()})
    if a.out:
        json.dump(dict(groups=GROUP_NAMES, natural=p_nat.tolist(), proposals=proposals, constrained=constrained, runs=len(ids)), open(a.out, "w"), indent=1)


# ----------------------------------------------------------------------------------------------------------
# the runs with their evaluation (shared by path, verify and extra)
# ----------------------------------------------------------------------------------------------------------


def load_eval(root):
    """Like load_noise, for the runs of one result folder: the validation losses and the bits per byte of every task, with the means commonsense (HellaSwag, PIQA) and domains."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "sw*"))):
        f, e = os.path.join(d, "summary_n1.json"), os.path.join(d, "eval.json")
        if not (os.path.exists(f) and os.path.exists(e)):
            continue
        s, ev = json.load(open(f)), json.load(open(e))
        r = {"natural_val": s["final_val_loss"], "topic_macro": s.get("topic_val_macro")}
        for t in MC:
            r[t] = ev["mc"].get(t, {}).get("bpb")
        for t in OOD:
            r[t] = ev["ood"].get(t, {}).get("bpb")
        r["commonsense"] = (r["hellaswag"] + r["piqa"]) / 2
        r["domains"] = float(np.mean([r[t] for t in D4]))
        out[int(os.path.basename(d)[2:])] = r
    return out


# ----------------------------------------------------------------------------------------------------------
# python mixture_analysis.py path: the second stage along the lines to the proposals
# ----------------------------------------------------------------------------------------------------------


def path_main():
    """Command-line entry of `mixture_analysis.py path`: analysis of the second-stage runs against the natural runs of --root (see _DOC_PATH)."""
    ap = argparse.ArgumentParser(description=_DOC_PATH, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--mixtures", required=True)
    ap.add_argument("--proposal", default=None, help="the mixture_analysis.py fit output the second stage was made from (predictions at alpha = 1)")
    a = ap.parse_args()
    R = load_eval(a.root)
    mixes = {m["id"]: m for m in json.load(open(a.mixtures))["mixtures"]}
    nat = [i for i, m in mixes.items() if m["kind"] == "natural" and i in R]
    mu = {t: float(np.mean([R[i][t] for i in nat])) for t in SHOW_PATH}
    sd = {t: float(np.std([R[i][t] for i in nat], ddof=1)) for t in SHOW_PATH}
    p_nat = np.array(mixes[nat[0]]["w"])
    prop = json.load(open(a.proposal)).get("constrained", {}) if a.proposal else {}
    print(f"natural reference: {len(nat)} runs; noise of one run: " + ", ".join(f"{t} {sd[t]:.4f}" for t in SHOW_PATH[:6]))

    def row(i, label):
        r = R[i]
        cells = []
        for t in SHOW_PATH:
            d = r[t] - mu[t]
            cells.append(f"{d:+.4f}{'*' if abs(d) >= 3 * sd[t] else ' '}")
        print(f"   {label:<22}" + " ".join(f"{x:>9}" for x in cells))
    head = "   " + f"{'':<22}" + " ".join(f"{t[:9]:>9}" for t in SHOW_PATH)
    print("\n== FLATNESS around the natural mixture (local_natural: Dirichlet around it)\n" + head)
    loc = sorted([i for i in R if i in mixes and mixes[i]["kind"] == "local_natural"], key=lambda i: 0.5 * np.abs(np.array(mixes[i]["w"]) - p_nat).sum())
    for i in loc:
        row(i, f"run {i} dist {0.5 * np.abs(np.array(mixes[i]['w']) - p_nat).sum():.3f}")
    if loc:
        d = np.array([R[i]["natural_val"] - mu["natural_val"] for i in loc])
        print(f"   natural validation of these {len(loc)} runs against the natural mean: from {d.min():+.4f} to {d.max():+.4f} (noise {sd['natural_val']:.4f}): "
              f"{int((d < -3 * sd['natural_val']).sum())} better than 3 noises, {int((d > 3 * sd['natural_val']).sum())} worse")
    for nm in sorted({m["note"].split(" ")[0] for m in mixes.values() if m["kind"] in ("path", "local_prop") and "note" in m}):
        print(f"\n== PROPOSAL '{nm}' (the line from the natural mixture to it, and two runs around it)\n" + head)
        ids = sorted([i for i, m in mixes.items() if i in R and m["kind"] in ("path", "local_prop") and m.get("note", "").startswith(nm + " ")], key=lambda i: (mixes[i]["kind"] != "path", i))
        for i in ids:
            m = mixes[i]
            lab = f"{m['note'].replace(nm + ' ', '')}" if m["kind"] == "path" else "around it"
            row(i, f"run {i} {lab}")
        if nm in prop:
            c = prop[nm]
            cells = []
            for t in SHOW_PATH:
                p = c["predicted"].get(t)
                cells.append(f"{(p - c['predicted_natural'][t]):+.4f} " if p is not None else "    -    ")
            print(f"   {'PREDICTED at alpha 1':<22}" + " ".join(f"{x:>9}" for x in cells))
        w = np.array(mixes[ids[0]]["w"]) if ids else None
    print("\n(- is better, * = at least 3 noises)")


# ----------------------------------------------------------------------------------------------------------
# python mixture_analysis.py verify: the decision rule on the verification runs
# ----------------------------------------------------------------------------------------------------------


def verify_main():
    """Command-line entry of `mixture_analysis.py verify`: applies the decision rule that was fixed before the verification runs to every proposal and prints the verdict (confirmed or not)."""
    ap = argparse.ArgumentParser(description=_DOC_VERIFY, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify-root", required=True)
    ap.add_argument("--mixtures", required=True, help="verify.json (mixtures.py verify-set)")
    ap.add_argument("--proposal", required=True, help="the mixture_analysis.py fit --out file the proposals came from (predictions and constraints)")
    ap.add_argument("--natural-root", required=True)
    ap.add_argument("--natural-mixtures", required=True, help="the mixture file of the natural runs (swarm_check16.json): says which ids are natural")
    a = ap.parse_args()
    V = load_eval(a.verify_root)
    mixes = {m["id"]: m for m in json.load(open(a.mixtures))["mixtures"]}
    prop = json.load(open(a.proposal)).get("constrained", {})
    N = load_eval(a.natural_root)
    nat_ids = [m["id"] for m in json.load(open(a.natural_mixtures))["mixtures"] if m["kind"] == "natural" and m["id"] in N]
    nat = {t: np.array([N[i][t] for i in nat_ids]) for t in SHOW}
    mu, sd = {t: float(nat[t].mean()) for t in SHOW}, {t: float(nat[t].std(ddof=1)) for t in SHOW}
    print(f"natural reference: {len(nat_ids)} runs of chk1b at 1B tokens; verification runs finished and evaluated: {len(V)} of {len(mixes)}\n")
    print(f"{'target':<16}{'natural mean':>13}{'noise of one run':>18}")
    for t in SHOW:
        print(f"{t:<16}{mu[t]:>13.4f}{sd[t]:>18.4f}")
    by = {}
    for i, r in V.items():
        by.setdefault(mixes[i].get("objective"), []).append((mixes[i]["name"], r))
    print()
    summary = []
    for nm, c in prop.items():
        runs = by.get(c["objective"], []) if False else [x for x in by.get(c["objective"], []) if x[0].startswith(f"prop_{nm}_")]
        if not runs:
            print(f"[{nm}] no finished verification run yet")
            continue
        obj = c["objective"]
        print(f"[{nm}] objective {obj}; weights " + " ".join(f"{w:.3f}" for w in c["weights"]) + f"; seeds finished: {len(runs)}")
        print(f"   {'target':<14}{'predicted':>11}" + "".join(f"{n.split('_s')[-1]:>10}" for n, _ in runs) + f"{'mean':>9}{'in noises':>11}")
        for t in SHOW:
            pred = c["predicted"].get(t)
            pred_d = (pred - c["predicted_natural"][t]) if pred is not None else float("nan")
            ds = [r[t] - mu[t] for _, r in runs]
            row = f"   {t:<14}{pred_d:>+11.4f}" + "".join(f"{d:>+10.4f}" for d in ds) + f"{np.mean(ds):>+9.4f}{np.mean(ds) / sd[t]:>+11.1f}"
            print(row + ("   <- objective" if t == obj else "   <- constrained" if t in c["constraints"] else ""))
        ds = [r[obj] - mu[obj] for _, r in runs]
        c1 = -np.mean(ds) >= 3 * sd[obj]
        c2 = all(d < 0 for d in ds)
        c3 = all(np.mean([r[t] - mu[t] for _, r in runs]) <= 2 * delta for t, delta in c["constraints"].items())
        pred_gain = c["predicted"][obj] - c["predicted_natural"][obj]
        real_gain = float(np.mean(ds))
        verdict = "CONFIRMED" if (c1 and c2 and c3) else "NOT CONFIRMED"
        print(f"   (1) gain {real_gain:+.4f} = {-real_gain / sd[obj]:.1f} noises (needs >= 3): {c1} | (2) every seed better: {c2} | (3) constraints within 2x: {c3}  ->  {verdict}")
        print(f"   predicted gain {pred_gain:+.4f}, realised {real_gain:+.4f}: {100 * real_gain / pred_gain:.0f}% of the prediction came true\n")
        summary.append((nm, verdict, pred_gain, real_gain))
    print("SUMMARY:", "; ".join(f"{n}: {v} (predicted {p:+.4f}, realised {r:+.4f})" for n, v, p, r in summary))


# ----------------------------------------------------------------------------------------------------------
# python mixture_analysis.py extra: picks of the second stage, written as proposals
# ----------------------------------------------------------------------------------------------------------


def extra_main():
    """Command-line entry of `mixture_analysis.py extra`: reads the runs in --root, takes the mixtures named with --pick and writes the result to --out (see _DOC_EXTRA)."""
    ap = argparse.ArgumentParser(description=_DOC_EXTRA, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--mixtures", required=True)
    ap.add_argument("--pick", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = load_eval(a.root)
    mixes = {m["id"]: m for m in json.load(open(a.mixtures))["mixtures"]}
    nat = [i for i, m in mixes.items() if m["kind"] == "natural" and i in R]
    mu = {t: float(np.mean([R[i][t] for i in nat])) for t in SHOW}
    out = {}
    for p in a.pick:
        name, rest = p.split("=", 1)
        ids_s, obj, cons_s = rest.split(":", 2)
        ids = [int(x) for x in ids_s.split("+")]
        cons = {c.split("=")[0]: float(c.split("=")[1]) for c in cons_s.split(",") if c}
        w = np.mean([mixes[i]["w"] for i in ids], axis=0)
        w /= w.sum()
        pred = {t: float(np.mean([R[i][t] for i in ids])) for t in SHOW}
        out[name] = dict(objective=obj, constraints=cons, weights=w.tolist(), predicted=pred, predicted_natural=mu, source_runs=ids)
        print(f"{name}: runs {ids}, weights " + " ".join(f"{x:.3f}" for x in w) + f"; its effect at 0.5B: {obj} {pred[obj] - mu[obj]:+.4f}, " +
              ", ".join(f"{t} {pred[t] - mu[t]:+.4f}" for t in cons))
    json.dump(dict(constrained=out, note="picks from the stage-2 runs (post hoc); 'predicted' is the observed effect at 0.5B tokens"), open(a.out, "w"), indent=1)
    print("->", a.out)


# ----------------------------------------------------------------------------------------------------------
# the help texts of the six commands
# ----------------------------------------------------------------------------------------------------------


_DOC_TOKENS = """
mixture_analysis.py tokens -- do proxies trained on FEWER tokens rank the mixtures like proxies trained on MORE tokens? (RegMix: the number of proxies matters more than the tokens of
each one, once the tokens are enough. This checks it for our 51M model on the same mixtures at two token budgets.)

Reads results/swarm/<tag>/sw*/summary_n1.json (the loss on the natural validation set, the macro mean of the 24 topics) and eval.json (evaluation.py run: bits per byte of the right
answers of the multiple-choice tasks, bits per byte of text of other domains) of the two batches, and prints for every target
  - the noise of one run (the 4 natural runs, different training seeds), the spread of the sampled mixtures, and their ratio (the signal-to-noise ratio of the target)
  - the Spearman rank correlation of the mixtures between the two budgets, with a bootstrap interval, for all 16 and for the 12 that are not the natural one
Decision rule (written before the data): the smallest of the correlations of the three targets (natural validation, topic macro, answer bits per byte) over the 12 mixtures is r;
r >= 0.9 -> proxies of the short budget (N = 256); 0.8 <= r < 0.9 -> the middle budget (N = 128); r < 0.8 -> the long budget (N = 64).

  python mixture_analysis.py tokens --short results/swarm/chk025 --long results/swarm/chk1b --mixtures TOK/mix/swarm_check16.json
"""


_DOC_NOISE = """
mixture_analysis.py noise -- how good is every evaluation target, and do the targets agree between the two token budgets?

For one or two batches of the check (chk025, chk1b), for every target (the natural validation loss, the topic macro, the bits per byte of the answers of every task, the bits
per byte of the text of every domain, and the two composites):
  noise of one run    the standard deviation of the 4 natural runs (same mixture, other training seeds)
  spread              the standard deviation of the other mixtures
  signal / noise      spread / noise: below about 5 a target is dominated by the noise of training and can not be optimised with a swarm of this size
  Spearman, noise ceiling  (with two batches) the rank correlation of the non-natural mixtures between the budgets, and the correlation that two budgets could reach if the
                      underlying effect were identical and only the noise differed: a target whose ceiling is below 0.9 can not pass a test that asks for 0.9
REVISED RULE for the number of tokens per proxy (written when the first 12 evaluated runs of chk025 had been seen, BEFORE any evaluated run of chk1b, because the answer-bpb mean has
a signal/noise ratio of about 2 and a ceiling of about 0.73): the targets that count are those with signal/noise >= 5 in BOTH budgets; r = the smallest Spearman among them over
the non-natural mixtures; r >= 0.9 -> the short budget (N = 256), 0.8 to 0.9 -> the middle one (N = 128), below 0.8 -> the long one (N = 64).

  python mixture_analysis.py noise --mixtures TOK/mix/swarm_check16.json --roots chk025=results/swarm/chk025 [chk1b=results/swarm/chk1b]
"""


_DOC_FIT = """
mixture_analysis.py fit -- from the proxy swarm to a proposed mixture, the way RegMix does it:
  1. one regression per TARGET (natural validation loss, topic macro loss, bits per byte of the right answers, bits per byte of other-domain text): mixture weights -> target
  2. cross-validation: how well does each model predict the runs it has not seen (Spearman rank correlation, mean absolute error against the noise of one run)
  3. a large number of candidate mixtures (sampled like the training mixtures, with the same availability caps) is run through the best model; the weights of the
     best predicted candidates are AVERAGED (RegMix: the top 100 of 1,000,000) = the proposed mixture
  4. the proposal is reported with what every model predicts for it, and for the natural mixture, and how far it is from the natural one

Models: ridge regression on the weights and their products (always, numpy only); LightGBM (1,000 iterations, learning rate 0.01, as in RegMix) and scikit-learn's histogram
gradient boosting when they are installed. The runs of all the roots are used together; the 'natural' runs count as ordinary runs.

  python mixture_analysis.py fit --roots results/swarm/sw025 --mixtures TOK/mix/swarm_7g_256.json --pools-dir TOK/pools --tokens-per-run 250000000 --out results/swarm/proposal.json
"""


_DOC_PATH = """
mixture_analysis.py path -- what the second stage (the runs near the natural mixture and along the way to the proposals) says, target by target.

For every proposal of the regression the stage has four points on the line from the natural mixture to the proposal (alpha = 0.25, 0.5, 0.75, 1.0) and two points around the proposal.
The line is the first DIRECT test of the prediction: does the improvement appear, how far along the line, and what does it cost on the other targets? The reference is the natural mixture
at the same budget (the 4 natural runs of this swarm, noise = their scatter). A difference is marked * when it is at least 3 noises and the sign says better (-) or worse (+).
It also shows how flat the natural validation loss is around the natural mixture (the local_natural runs, distance against difference).

  python mixture_analysis.py path --root results/swarm/sw050 --mixtures TOK/mix/swarm_7g_plus.json --proposal results/swarm/prop2.json
"""


_DOC_VERIFY = """
mixture_analysis.py verify -- did the proposals of the regression hold up when trained for real (51M, 1B tokens, two seeds)?

The reference is the natural mixture at the same budget, same recipe, same code: the 4 natural runs of chk1b (4 training seeds), whose scatter is the noise of one run.
DECISION RULE (written before the verification runs existed): a proposal is CONFIRMED when, on its objective target,
   (1) the mean of its seeds is better than the natural mean by at least 3 noises (noise = the standard deviation of the 4 natural runs at 1B tokens), and
   (2) EVERY seed is better than the natural mean, and
   (3) every constrained target is no worse than the natural mean by more than 2 times its constraint (the constraint is what the regression was told to respect; 2 times is the margin
       that the error of the regression allows).
Otherwise it is NOT CONFIRMED, and the table of predicted against realised gives the size of the winner's curse (how much of the predicted gain was real).

  python mixture_analysis.py verify --verify-root results/swarm/verify --mixtures TOK/mix/verify.json --proposal results/swarm/prop3.json --natural-root results/swarm/chk1b \
                          --natural-mixtures TOK/mix/swarm_check16.json
"""


_DOC_EXTRA = """
mixture_analysis.py extra -- the stage-2 mixtures that LOOK best, written in the format of the regression's proposals, so that they are verified like them (mixtures.py verify-set, mixture_analysis.py verify).

The regression proposes the end of each line (alpha = 1). The stage-2 lines show where along the line the gain is bought cheaply: e.g. for the commonsense line, alpha = 0.5 has about
two thirds of the gain and no cost on the natural validation loss. These picks are POST-HOC (chosen after seeing the stage-2 data, one run each at 0.5B tokens): they are confirmed or not
by the same rule as the proposals (1B tokens, two NEW seeds, 3 noises, every seed, constraints within 2x). The 'predicted' of a pick is its own effect at 0.5B: the report then shows
whether the effect of a 0.5B run survives at 1B.

  python mixture_analysis.py extra --root results/swarm/sw050 --mixtures TOK/mix/swarm_7g_plus.json --out results/swarm/prop_extra.json \
         --pick commonsense_half=274:commonsense:natural_val=0.01,domains=0.01 --pick domains_around=283+284:domains:natural_val=0.01,commonsense=0.01 --pick macro_half=286:topic_macro:natural_val=0.02
   --pick name=ids:objective:target=delta,target=delta      (ids joined by +: their weights and their effects are averaged)
"""


COMMANDS = {"tokens": tokens_main, "noise": noise_main, "fit": fit_main, "path": path_main, "verify": verify_main, "extra": extra_main}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python mixture_analysis.py {tokens|noise|fit|path|verify|extra} [options]   (python mixture_analysis.py <command> --help)")
        sys.exit(2)
    COMMANDS[sys.argv.pop(1)]()
