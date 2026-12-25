#!/usr/bin/env python3
"""
screening_analysis.py -- ANALYSIS of the first stage of the mixture study: the screening on the 8M-parameter CPU model (pilot, stage B).

  python screening_analysis.py pilot ...     the pilot (18 runs): noise from the natural runs, the Plackett-Burman effect of every group on the macro loss and on every topic,
                                             the global F test, a linear model and its best mixture inside the range that the design covered
  python screening_analysis.py stage-b ...   stage B: does a candidate (a point on the line to the pilot's best mixture, the topic-balanced mixture, the best random one) beat the
                                             natural mixture? The decision rule was written down before the data
  python screening_analysis.py transfer ...  cross-topic transfer (does a bigger group help topics outside it?) and the trade-off between the macro loss and the natural loss
The screening runs are produced by dask_experiments.py mix; the study on the 51M-parameter GPU model is analysed in mixture_analysis.py.

Every definition below was moved UNCHANGED from analyze_mix.py, analyze_stage_b.py and transfer_pareto.py (the move was checked against the original scripts, see the README). The only edits: the three
main() functions are pilot_main, stage_b_main and transfer_main (--help text from the _DOC_* strings); the two load() functions are load_pilot() and load_stage_b();
the constant PB (the Plackett-Burman design), identical in two scripts, appears once.
"""
import argparse
import json
import sys

import numpy as np

from pools import GROUP_NAMES, GROUPS, TOPIC_NAMES


# ----------------------------------------------------------------------------------------------------------
# python screening_analysis.py pilot
# ----------------------------------------------------------------------------------------------------------


PB = np.array([np.roll([1, 1, 1, -1, 1, -1, -1], k) for k in range(7)] + [[-1] * 7])


def load_pilot(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    for r in rows:
        r["topic_val_loss"] = np.array(r["topic_val_loss"])
    return rows


def noise(rows):
    """Standard deviation of one run, from the natural runs (4 seeds) and from the pairs of seeds of the design points, pooled by degrees of freedom."""
    nat = np.array([[r["topic_val_macro"], r["final_val_loss"]] for r in rows if r["kind"] == "natural"])
    pairs = {}
    for r in rows:
        if r["kind"] == "design":
            pairs.setdefault(r["point"], []).append([r["topic_val_macro"], r["final_val_loss"]])
    var_nat, df_nat = nat.var(axis=0, ddof=1), len(nat) - 1
    d = np.array([np.diff(np.array(v), axis=0)[0] for v in pairs.values() if len(v) == 2])
    var_pair, df_pair = (d ** 2).mean(axis=0) / 2, len(d)
    pooled = (var_nat * df_nat + var_pair * df_pair) / (df_nat + df_pair)
    return dict(natural_mean=nat.mean(axis=0).tolist(), natural_sd=np.sqrt(var_nat).tolist(), replicate_sd=np.sqrt(var_pair).tolist(),
                pooled_sd=np.sqrt(pooled).tolist(), df=df_nat + df_pair, columns=["macro", "natural_val"])


def limits(df):
    """Critical values (5% level): the Bonferroni limit of |t| for 7 groups, and the F limit of the global test with (7, df) degrees of freedom."""
    try:
        from scipy import stats
        return float(stats.t.ppf(1 - 0.05 / 14, df)), float(stats.f.ppf(0.95, 7, df)), (lambda f: float(stats.f.sf(f, 7, df)))
    except Exception:
        t, f = {10: (3.37, 3.14)}.get(df, (3.4, 3.3))
        return t, f, (lambda x: float("nan"))


def point_means(rows, key):
    """Mean of key over the seeds of each of the 8 design points (point 8 = the natural mixture), and the number of runs behind each mean."""
    ys, ns = np.zeros(8), np.zeros(8)
    for p in range(1, 9):
        v = [r[key] if np.isscalar(r[key]) else r[key] for r in rows if r["point"] == p]
        ys[p - 1], ns[p - 1] = np.mean(v, axis=0), len(v)
    return ys, ns


def effects(rows, sigma):
    out = {}
    for key, label, sd in (("topic_val_macro", "macro", sigma[0]), ("final_val_loss", "natural_val", sigma[1])):
        y, n = point_means(rows, key)
        eff = PB.T @ y / 4                                        # mean of the 4 HIGH points minus mean of the 4 LOW points
        se = np.sqrt(((PB.T ** 2) / n).sum(axis=1) / 16) * sd     # every group is HIGH in 4 and LOW in 4 of the 8 point means
        out[label] = dict(effect=eff.tolist(), se=se.tolist(), z=(eff / se).tolist())
    return out


def topic_effects(rows):
    """effect of every group on the loss of every topic: 24 x 7."""
    Y = np.zeros((8, 24))
    for p in range(1, 9):
        Y[p - 1] = np.mean([r["topic_val_loss"] for r in rows if r["point"] == p], axis=0)
    return (PB.T @ Y / 4).T


def linear_model(rows, key):
    """loss = a + sum_g b_g (w_g - w_natural_g)  (the last group is the reference, the weights add up to 1), fitted to all runs; best mixture inside the design range."""
    W = np.array([r["weights"] for r in rows])
    y = np.array([r[key] for r in rows])
    nat = np.array([r["weights"] for r in rows if r["kind"] == "natural"][0])
    X = np.hstack([np.ones((len(W), 1)), (W - nat)[:, :-1]])
    beta, res, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    lo, hi = W.min(axis=0), W.max(axis=0)                         # the range the design covered, per group
    rng = np.random.default_rng(0)
    best, best_pred = nat, beta[0]
    cand = rng.dirichlet(nat * 40, size=400000)
    inside = ((cand >= lo) & (cand <= hi)).all(axis=1)
    cand = cand[inside]
    pred = beta[0] + (cand - nat)[:, :-1] @ beta[1:]
    if len(cand):
        i = int(pred.argmin()); best, best_pred = cand[i], float(pred[i])
    return dict(intercept=float(beta[0]), coefficients=beta[1:].tolist(), residual_sd=float(np.sqrt((resid ** 2).sum() / dof)), r2=float(1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                best_weights=[float(x) for x in best], predicted_at_best=best_pred, predicted_at_natural=float(beta[0]), candidates_in_range=int(len(cand)),
                group_range=[[float(a), float(b)] for a, b in zip(lo, hi)])


def pilot_main():
    """Command-line entry of `screening_analysis.py pilot`: the noise of the 8M runs, the effects of the design points (Plackett-Burman) and the global test; prints them and writes a json file with --out."""
    ap = argparse.ArgumentParser(description=_DOC_PILOT, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = load_pilot(a.results)
    n = noise(rows)
    print(f"{len(rows)} runs. NOISE (standard deviation of one run, {n['df']} degrees of freedom):")
    print(f"   macro loss over the 24 topics: natural runs {n['natural_sd'][0]:.4f}, seed pairs {n['replicate_sd'][0]:.4f}, pooled {n['pooled_sd'][0]:.4f}")
    print(f"   natural validation loss      : natural runs {n['natural_sd'][1]:.4f}, seed pairs {n['replicate_sd'][1]:.4f}, pooled {n['pooled_sd'][1]:.4f}")
    print(f"   mean loss of the natural mixture: macro {n['natural_mean'][0]:.4f}, natural validation {n['natural_mean'][1]:.4f}")
    e = effects(rows, n["pooled_sd"])
    print("\nEFFECT of a group going from LOW (0.3 x natural) to HIGH (2.5 x natural), loss difference (negative = HIGH is better), z = effect / standard error:")
    print(f"{'group':<12}{'macro':>9}{'z':>7}   {'natural val':>11}{'z':>7}")
    for g, name in enumerate(GROUP_NAMES):
        print(f"{name:<12}{e['macro']['effect'][g]:>+9.4f}{e['macro']['z'][g]:>7.1f}   {e['natural_val']['effect'][g]:>+11.4f}{e['natural_val']['z'][g]:>7.1f}")
    t_lim, f_lim, f_p = limits(n["df"])
    z = np.array(e["macro"]["z"])
    f_stat = float(np.mean(z ** 2))
    significant = f_stat > f_lim
    real = [GROUP_NAMES[g] for g in range(7) if abs(z[g]) > t_lim] if significant else []
    print(f"\nGLOBAL TEST on the macro loss: mean z^2 = {f_stat:.2f} against the 5% limit {f_lim:.2f} of F(7, {n['df']})"
          + (f", p = {f_p(f_stat):.4f}" if f_p(f_stat) == f_p(f_stat) else "") + (" -> significant" if significant else " -> NOT significant"))
    print("VERDICT:", (f"a mixture effect is detectable; groups above the Bonferroni limit (|t| > {t_lim:.2f}): {real if real else 'none singled out, but the total effect is real'}" if significant
                       else "NO mixture effect can be detected at this scale -> stop and report it as such"))
    suggestive = [GROUP_NAMES[g] for g in range(7) if 2 < abs(z[g]) <= t_lim]
    if suggestive:
        print(f"   (|z| between 2 and {t_lim:.2f}, suggestive only: {suggestive})")
    te = topic_effects(rows)
    print("\nEFFECT of every group on the loss of its OWN topics (mean over the topics of the group) and on the other topics:")
    own = np.array([te[ids, g].mean() for g, ids in enumerate(GROUPS.values())])
    other = np.array([np.delete(te[:, g], list(ids)).mean() for g, ids in enumerate(GROUPS.values())])
    for g, name in enumerate(GROUP_NAMES):
        print(f"   {name:<12} own topics {own[g]:+.4f}   other topics {other[g]:+.4f}")
    lm = {k: linear_model(rows, key) for k, key in (("macro", "topic_val_macro"), ("natural_val", "final_val_loss"))}
    for k, m in lm.items():
        print(f"\nLINEAR MODEL for the {k} loss: residual sd {m['residual_sd']:.4f}, R2 {m['r2']:.2f}; best mixture inside the design range "
              f"({m['candidates_in_range']} candidates): {[round(x, 3) for x in m['best_weights']]}\n   predicted loss {m['predicted_at_best']:.4f} against {m['predicted_at_natural']:.4f} for the natural mixture "
              f"(difference {m['predicted_at_best'] - m['predicted_at_natural']:+.4f}; noise of one run {n['pooled_sd'][0 if k == 'macro' else 1]:.4f})")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(noise=n, effects=e, topic_effects=te.tolist(), own_topic_effect=own.tolist(), other_topic_effect=other.tolist(), linear_model=lm,
                           groups=GROUP_NAMES, topics=TOPIC_NAMES, real_groups=real), f, indent=1)
        print("\nwritten:", a.out)


# ----------------------------------------------------------------------------------------------------------
# python screening_analysis.py stage-b
# ----------------------------------------------------------------------------------------------------------


Z_CRIT = 2.33


def load_stage_b(paths):
    rows = []
    for p in paths:
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                r["topic_val_loss"] = np.array(r["topic_val_loss"])
                rows.append(r)
    return rows


def label(r):
    """Short name of a run for the tables: the mixture without its seed (natural, path25, balanced, pb3, rnd1, ...)."""
    n = r["name"]
    if r["kind"] == "natural":
        return "natural"
    if r["kind"] == "path":
        return f"path{int(round(r['alpha'] * 100))}"
    if r["kind"] == "design":
        return n.rsplit("_", 1)[0]
    if r["kind"] == "balanced":
        return "balanced"
    return n.rsplit("_", 1)[0]                                          # rnd1 ... rnd6


def stage_b_main():
    ap = argparse.ArgumentParser(description=_DOC_STAGE_B, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = load_stage_b(a.results)
    by = {}
    for r in rows:
        by.setdefault(label(r), []).append(r)
    # ---- noise: natural runs (all seeds of the pilot and of stage B) and the seed pairs of the design points ----
    nat = by["natural"]
    sig = {}
    for key in ("topic_val_macro", "final_val_loss"):
        v_nat = np.var([r[key] for r in nat], ddof=1)
        pairs = [np.diff([r[key] for r in rs]) [0] for lab, rs in by.items() if lab.startswith("pb") and len(rs) == 2]
        v_pair = np.mean(np.square(pairs)) / 2 if pairs else v_nat
        df_n, df_p = len(nat) - 1, len(pairs)
        sig[key] = float(np.sqrt((v_nat * df_n + v_pair * df_p) / (df_n + df_p)))
    print(f"{len(rows)} runs; natural mixture: {len(nat)} runs. Noise of one run: macro {sig['topic_val_macro']:.4f}, natural validation {sig['final_val_loss']:.4f}")
    base = {k: float(np.mean([r[k] for r in nat])) for k in ("topic_val_macro", "final_val_loss")}
    print(f"natural: macro {base['topic_val_macro']:.4f}, natural validation {base['final_val_loss']:.4f}\n")
    print(f"{'mixture':<10}{'runs':>5}  {'macro':>8}{'diff':>9}{'z':>7}   {'natural val':>11}{'diff':>9}{'z':>7}   weights")
    cands = ["path25", "path50", "path100", "balanced"] + [l for l in by if l.startswith("rnd")]
    table = {}
    for lab in ["natural"] + cands + [l for l in by if l.startswith("pb")]:
        if lab not in by:
            continue
        rs = by[lab]
        cells = []
        for key in ("topic_val_macro", "final_val_loss"):
            m = float(np.mean([r[key] for r in rs]))
            se = sig[key] * np.sqrt(1 / len(rs) + 1 / len(nat))
            cells.append((m, m - base[key], (m - base[key]) / se))
        table[lab] = dict(n=len(rs), macro=cells[0], natval=cells[1], weights=rs[0]["weights"])
        print(f"{lab:<10}{len(rs):>5}  {cells[0][0]:>8.4f}{cells[0][1]:>+9.4f}{cells[0][2]:>7.1f}   {cells[1][0]:>11.4f}{cells[1][1]:>+9.4f}{cells[1][2]:>7.1f}   {[round(w, 3) for w in rs[0]['weights']]}")
    rnd = [l for l in cands if l.startswith("rnd")]
    best_rnd = min(rnd, key=lambda l: table[l]["macro"][0]) if rnd else None
    final_c = ["path25", "path50", "path100", "balanced"] + ([best_rnd] if best_rnd else [])
    final_c = [c for c in final_c if c in table]
    best = min(final_c, key=lambda l: table[l]["macro"][0])
    z = table[best]["macro"][2]
    print(f"\nthe line from natural to the pilot's best mixture (macro loss): " + ", ".join(f"alpha {al:.2f}: {table[l]['macro'][0]:.4f}" for al, l in
          ((0.0, "natural"), (0.25, "path25"), (0.5, "path50"), (1.0, "path100")) if l in table))
    print(f"lowest candidate: {best} (macro {table[best]['macro'][0]:.4f}, {table[best]['macro'][1]:+.4f} against natural, z = {z:.1f}; the rule asks for z <= -{Z_CRIT})")
    verdict = z <= -Z_CRIT
    print("VERDICT:", f"{best} beats the natural mixture at this scale" if verdict else
          "no candidate beats the natural mixture by the rule: at 400 steps the natural mixture is, within the noise, as good as any of them; the full-length runs decide")
    # ---- what the best candidate does to every topic ----
    if best in by:
        d = np.mean([r["topic_val_loss"] for r in by[best]], axis=0) - np.mean([r["topic_val_loss"] for r in nat], axis=0)
        order = np.argsort(d)
        print(f"\nloss change per topic, {best} against natural (negative = better); the 5 best and the 5 worst:")
        print("   better:", ", ".join(f"{TOPIC_NAMES[i]} {d[i]:+.3f}" for i in order[:5]))
        print("   worse :", ", ".join(f"{TOPIC_NAMES[i]} {d[i]:+.3f}" for i in order[-5:]))
    # ---- refit with all runs: linear and quadratic (ridge), leave-one-out error ----
    W = np.array([r["weights"] for r in rows]); y = np.array([r["topic_val_macro"] for r in rows])
    nat_w = np.array(nat[0]["weights"])
    D = (W - nat_w)[:, :-1]
    def feats(D, quad):
        cols = [np.ones((len(D), 1)), D]
        if quad:
            cols.append(np.stack([D[:, i] * D[:, j] for i in range(D.shape[1]) for j in range(i, D.shape[1])], axis=1))
        return np.hstack(cols)
    def fit(X, y, lam):
        P = lam * np.eye(X.shape[1]); P[0, 0] = 0
        return np.linalg.solve(X.T @ X + P, X.T @ y)
    out = {}
    for name, quad, lam in (("linear", False, 1e-6), ("quadratic (ridge)", True, 0.05)):
        X = feats(D, quad)
        loo = []
        for i in range(len(y)):
            m = np.arange(len(y)) != i
            loo.append(y[i] - feats(D[i:i + 1], quad) @ fit(X[m], y[m], lam))
        beta = fit(X, y, lam)
        lo, hi = W.min(axis=0), W.max(axis=0)
        cand = np.random.default_rng(1).dirichlet(nat_w * 40, size=200000)
        cand = cand[((cand >= lo) & (cand <= hi)).all(axis=1)]
        pred = feats((cand - nat_w)[:, :-1], quad) @ beta
        i = int(pred.argmin())
        out[name] = dict(loo_rmse=float(np.sqrt(np.mean(np.square(loo)))), best_weights=cand[i].tolist(), predicted=float(pred[i]), predicted_natural=float(beta[0]))
        print(f"\n{name}: leave-one-out error {out[name]['loo_rmse']:.4f} (noise of one run {sig['topic_val_macro']:.4f}); predicted best inside the range {[round(float(x), 3) for x in cand[i]]}: "
              f"{pred[i]:.4f} against {beta[0]:.4f} for natural")
    print(f"\nfor the full-length runs:  python dask_experiments.py mix full --set final --best " + " ".join(f"{w:.4f}" for w in table[best]["weights"]))
    if a.out:
        json.dump(dict(noise=sig, base=base, table=table, best=best, verdict=bool(verdict), models=out), open(a.out, "w"), indent=1, default=float)


# ----------------------------------------------------------------------------------------------------------
# python screening_analysis.py transfer
# ----------------------------------------------------------------------------------------------------------


def transfer_main():
    """Command transfer: does making one group bigger also help the topics outside the group? The effect of each group on each of the 24 topics
    (HIGH minus LOW of the design) in units of the noise of the natural runs."""
    rows = load_stage_b(sys.argv[1:])
    nat = [r for r in rows if r["kind"] == "natural"]
    sd = np.std([r["topic_val_loss"] for r in nat], axis=0, ddof=1)                    # noise of one run, per topic
    Y = np.zeros((8, 24))
    for p in range(1, 9):
        Y[p - 1] = np.mean([r["topic_val_loss"] for r in rows if (r["point"] == p and r["kind"] in ("design", "natural"))], axis=0)
    eff = (PB.T @ Y / 4).T                                                               # 24 topics x 7 groups: loss at HIGH minus loss at LOW
    se = 0.48 * sd[:, None] * np.ones((1, 7))
    z = eff / se
    own = np.zeros((24, 7), bool)
    for g, ids in enumerate(GROUPS.values()):
        own[ids, g] = True
    off = ~own
    print(f"1. CROSS-TOPIC TRANSFER (effect of making a group bigger, HIGH minus LOW, on topics outside the group; negative = those topics get better)\n")
    print(f"   topics inside their own group: effect {eff[own].mean():+.3f} on average ({(z[own] < -3).sum()} of {own.sum()} entries below z = -3)")
    print(f"   topics outside the group     : effect {eff[off].mean():+.3f} on average; {(eff[off] < 0).sum()} of {off.sum()} entries are negative, {(z[off] < -3).sum()} of them below z = -3")
    pos = sorted(((z[t, g], t, g) for t in range(24) for g in range(7) if off[t, g] and z[t, g] < -2))
    if pos:
        print("   the strongest transfers to other groups (z < -2):")
        for zz, t, g in pos[:8]:
            print(f"      bigger '{GROUP_NAMES[g]}' -> {TOPIC_NAMES[t]}: {eff[t, g]:+.3f} (z {zz:.1f})")
    else:
        print("   no group helps a topic outside itself at z < -2: no transfer between groups that this experiment can see")
    print("\n2. TRADE-OFF between the two targets, mean over the seeds of each mixture (400 steps)")
    by = {}
    for r in rows:
        by.setdefault(label(r), []).append((r["topic_val_macro"], r["final_val_loss"]))
    pts = {k: tuple(np.mean(v, axis=0)) for k, v in by.items()}
    pareto = [k for k, (m, n) in pts.items() if not any(m2 <= m and n2 <= n and (m2 < m or n2 < n) for k2, (m2, n2) in pts.items() if k2 != k)]
    print(f"   {'mixture':<10}{'macro':>9}{'natural val':>13}   Pareto (not beaten on both)")
    for k, (m, n) in sorted(pts.items(), key=lambda kv: kv[1][0]):
        print(f"   {k:<10}{m:>9.4f}{n:>13.4f}   {'*' if k in pareto else ''}")
    if "balanced" in pts and "natural" in pts:
        d_m, d_n = pts["balanced"][0] - pts["natural"][0], pts["balanced"][1] - pts["natural"][1]
        print(f"\n   topic-balanced against natural: macro {d_m:+.4f}, natural validation {d_n:+.4f}: it gains {-d_m:.3f} on the one target and gives up {d_n:.3f} on the other")
    print(f"   noise of one run: macro {np.std([r['topic_val_macro'] for r in nat], ddof=1):.4f}, natural validation {np.std([r['final_val_loss'] for r in nat], ddof=1):.4f}")


# ----------------------------------------------------------------------------------------------------------
# the help texts of the two commands that have options
# ----------------------------------------------------------------------------------------------------------


_DOC_PILOT = """
screening_analysis.py pilot -- read the results of the mixture screening (dask_experiments.py mix) and answer, with the decision rule written down BEFORE the data came in:

  1. NOISE: how much does the loss of the SAME mixture change from seed to seed?   (4 natural runs, and the 2 seeds of each of the 7 design points)
  2. EFFECTS: how much does the loss change when a group goes from LOW to HIGH?   (Plackett-Burman contrasts, for the macro loss over the 24 topics,
     the loss on the natural validation set, and for every topic separately)
  3. VERDICT (checked by simulation: with 7 groups the rule "|z| > 2" gives a false alarm in 35% of experiments WITHOUT any effect, so it is not used):
     first a GLOBAL F test on the macro loss (mean of z^2 against F(7, df), 5% level); only if it is significant are single groups named, and
     only those above the Bonferroni limit (|t| > 3.37 for 10 degrees of freedom). If the global test is not significant the answer is
     "no mixture effect can be detected at this scale" and the experiment stops there.
  4. A LINEAR MODEL of the loss on the group weights and its best mixture INSIDE the range that the design covered (no extrapolation).

  python screening_analysis.py pilot results/mix/pilot/results.jsonl [--out results/mix/pilot/analysis.json]
"""


_DOC_STAGE_B = """
screening_analysis.py stage-b -- stage B of the mixture screening: is there a mixture that beats the natural one, and which one goes into the full-length runs?

Reads the pilot and the stage-B results together. Decision rule (written before the data): the candidates are path25, path50, path100 (the line from the
natural mixture to the best mixture of the pilot's linear model), the topic-balanced mixture, and the best of the 6 random mixtures; a candidate "beats
natural" if its macro loss is lower by more than 2.33 standard errors of the difference (one-sided 1% per candidate, so about 5% over the 5 candidates).
Whatever the answer, the lowest candidate goes into the full-length runs (1,600 steps, paired seeds, much lower noise): the 400-step screening only
SELECTS, the full-length runs CONFIRM.

  python screening_analysis.py stage-b results/mix/pilot/results.jsonl results/mix/stageB/results.jsonl [--out results/mix/stageB/analysis_b.json]
"""


COMMANDS = {"pilot": pilot_main, "stage-b": stage_b_main, "transfer": transfer_main}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python screening_analysis.py {pilot|stage-b|transfer} [options]   (python screening_analysis.py <command> --help)")
        sys.exit(2)
    COMMANDS[sys.argv.pop(1)]()
