#!/usr/bin/env python3
"""
dask_experiments.py -- the experiments that are parallel over TASKS (Dask): a task is one complete training run, one mixture, or one piece of a file.

  python dask_experiments.py tune ...         hyperparameter search of the 8M CPU model (64 configurations) and its weak-scaling experiment (W workers, 2W tasks)
  python dask_experiments.py mix ...          the topic-mixture screening on the 8M model (pilot, stage B, the full-length runs)
  python dask_experiments.py granularity ...  how big should a Dask task be? the same work cut into tasks of 1 ... 100 row groups

Every definition below was moved UNCHANGED from dask_tune.py, dask_mix.py and dask_granularity.py (the move was checked against the original scripts, see the README). The only edits: the three
main() functions are tune_main, mix_main and granularity_main (tune and mix keep their own sub-commands: run, baseline, grid, design, single, full); the helpers that
had the same name in two scripts are tune_settings / mix_settings and tune_run / mix_run; the training script is train_cpu.py (was train_proxy.py) and the
mixture-set script is pools.py mixset (was make_mix_set.py); both are found next to this file (SRC_DIR), not in <project>/work/04_training any more;
the submit script written by 'mix full' calls slurm/mix_full.sbatch with SRC; pyarrow is imported inside try/except because only granularity needs it.
"""
import argparse
import glob
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

try:
    import pyarrow.parquet as pq
except ImportError:                      # only the granularity command reads parquet files
    pq = None


# ----------------------------------------------------------------------------------------------------------
# where the scripts that the tasks start are (the package: modules in src/, job templates in slurm/)
# ----------------------------------------------------------------------------------------------------------


SRC_DIR = os.path.dirname(os.path.abspath(__file__))          # train_cpu.py and pools.py, which the tasks start, are next to this file
SLURM_DIR = os.path.join(os.path.dirname(SRC_DIR), "slurm")      # the job templates (mix_full.sbatch)


# ----------------------------------------------------------------------------------------------------------
# python dask_experiments.py tune
# ----------------------------------------------------------------------------------------------------------


def grid(name="stage1"):
    """Stage 1: the 64 configurations in a fixed order. The first 32 (seeds 1 and 2, shuffled with seed 0) are the planned search and never
    change; seeds 3 and 4 follow (shuffled with seed 1) and are used only by the 32-worker run, so every run is a prefix of the next."""
    def build(seeds, shuffle_seed):
        lrs, wds, scheds = [5e-4, 1e-3, 2e-3, 4e-3], [0.0, 0.1], ["cosine", "constant_cooldown"]
        cfgs = [dict(lr=lr, wd=wd, schedule=s, seed=sd, name=f"lr{lr:g}_wd{wd:g}_{'cos' if s == 'cosine' else 'cd'}_s{sd}")
                for lr, wd, s, sd in itertools.product(lrs, wds, scheds, seeds)]
        random.Random(shuffle_seed).shuffle(cfgs)
        return cfgs
    if name == "stage2":
        return grid_stage2()
    return build([1, 2], 0) + build([3, 4], 1)


def grid_stage2():
    """Stage 2 (refinement around the best region of stage 1): 64 configurations, all with the constant_cooldown schedule.
    learning rate {1.5e-3, 2e-3, 3e-3, 4e-3} x weight decay {0, 0.1} x cooldown fraction {0.2, 0.5} x minimum learning-rate ratio {0, 0.1} x seed {1, 2}"""
    cfgs = [dict(lr=lr, wd=wd, schedule="constant_cooldown", cooldown_frac=cf, min_lr_ratio=mr, seed=sd, name=f"s2_lr{lr:g}_wd{wd:g}_cf{cf:g}_mr{mr:g}_s{sd}")
            for lr, wd, cf, mr, sd in itertools.product([1.5e-3, 2e-3, 3e-3, 4e-3], [0.0, 0.1], [0.2, 0.5], [0.0, 0.1], [1, 2])]
    random.Random(2).shuffle(cfgs)
    return cfgs


def run_config(cfg, st):
    """One task: train one configuration with train_cpu.py on one core and return its result. Runs on a Dask worker."""
    t0 = time.time()
    train_dir = f"{st['project']}/work/04_training"
    out = f"{train_dir}/results/tune/{st['tag']}/runs/{cfg['name']}"
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, st.get("train_script") or os.path.join(SRC_DIR, "train_cpu.py"),
           "--tokens-dir", f"{st['project']}/data/tokens_dedup", "--shard-list", "proxy_cpu_shards.txt", "--val-file", "val_random.bin",
           "--out", out, "--nproc", "1", "--threads", "1", "--steps", str(st["steps"]), "--batch", str(st["batch"]),
           "--warmup", str(st["warmup"]), "--eval-every", str(st["eval_every"]),
           "--lr", str(cfg["lr"]), "--wd", str(cfg["wd"]), "--schedule", cfg["schedule"], "--seed", str(cfg["seed"])]
    if "cooldown_frac" in cfg:                                 # stage 2
        cmd += ["--cooldown-frac", str(cfg["cooldown_frac"]), "--min-lr-ratio", str(cfg["min_lr_ratio"])]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")          # one thread: the parallelism is between tasks
    with open(f"{out}/train.log", "w") as log:
        r = subprocess.run(cmd, cwd=train_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
    t1 = time.time()
    if r.returncode != 0:
        raise RuntimeError(f"{cfg['name']}: train_cpu.py failed, see {out}/train.log")
    with open(f"{out}/summary_n1.json") as f:
        s = json.load(f)
    try:
        from distributed import get_worker
        worker = get_worker().address
    except Exception:
        worker = "none"
    return dict(cfg, tag=st["tag"], final_val_loss=s["final_val_loss"], final_train_loss=s["final_train_loss"],
                train_seconds=s["train_seconds"], median_step_seconds=s["median_step_seconds"],
                start=t0, end=t1, task_seconds=t1 - t0, host=s["host"], cpu=s["cpu"], worker=worker)


def tune_settings(a, tag):
    return dict(project=a.project, tag=tag, steps=a.steps, batch=a.batch, warmup=a.warmup, eval_every=a.eval_every, train_script=a.train_script)


def tune_dir(a, tag):
    d = f"{a.project}/work/04_training/results/tune/{tag}"
    os.makedirs(d, exist_ok=True)
    return d


def tune_run(a):
    """Hyperparameter search on a running Dask cluster: 2 training tasks per worker, all submitted at once. The clock starts when ALL workers are
    there. Writes results.jsonl, timing.json and the Dask performance report."""
    from distributed import Client, as_completed, performance_report
    tag, cfgs = (f"W{a.workers}" if a.grid == "stage1" else f"S2W{a.workers}"), grid(a.grid)[:2 * a.workers]
    d = tune_dir(a, tag)
    client = Client(scheduler_file=a.scheduler_file)
    t_wait = time.time()
    client.wait_for_workers(a.workers, timeout=a.wait_timeout)       # the timer starts when ALL workers are there
    t_ready = time.time()
    n_workers = len(client.scheduler_info()["workers"])
    with performance_report(filename=f"{d}/dask_report_{tag}.html"):
        t_submit = time.time()
        futures = [client.submit(run_config, c, tune_settings(a, tag), pure=False, retries=1) for c in cfgs]
        results = [f.result() for f in as_completed(futures)]
        t_done = time.time()
    with open(f"{d}/results.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in sorted(results, key=lambda r: r["start"])) + "\n")
    wall = t_done - t_submit
    timing = dict(tag=tag, workers_requested=a.workers, workers_seen=n_workers, tasks=len(cfgs), wait_for_workers_s=t_ready - t_wait,
                  wall_s=wall, first_task_start_delay_s=min(r["start"] for r in results) - t_submit, sum_task_s=sum(r["task_seconds"] for r in results),
                  utilization=sum(r["task_seconds"] for r in results) / (a.workers * wall), throughput_tasks_per_h=len(cfgs) / (wall / 3600),
                  steps=a.steps, batch=a.batch, grid=a.grid, t_submit=t_submit, t_done=t_done)
    with open(f"{d}/timing.json", "w") as f:
        json.dump(timing, f, indent=1)
    print(json.dumps(timing, indent=1))
    client.close()


def cmd_baseline(a):
    cfg = grid(a.grid)[a.index]
    d = tune_dir(a, "baseline" if a.grid == "stage1" else "S2baseline")
    t = time.time()
    res = run_config(cfg, tune_settings(a, "baseline" if a.grid == "stage1" else "S2baseline"))
    res["wall_with_start_s"] = time.time() - t
    with open(f"{d}/result_{a.index}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


def tune_main():
    """Command-line entry of the hyperparameter search of the 8M model (modes grid, run, baseline): reads the options and starts the chosen mode (the commands are listed in _DOC_TUNE)."""
    ap = argparse.ArgumentParser(description=_DOC_TUNE, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["grid", "run", "baseline"])
    ap.add_argument("--project", default="/scratch/long.ru/project")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--scheduler-file", default=None)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--grid", choices=["stage1", "stage2"], default="stage1", help="stage2: the refined search around the best region of stage 1")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--wait-timeout", type=int, default=3 * 3600)
    ap.add_argument("--train-script", default=None, help="for tests: another training script")
    a = ap.parse_args()
    if a.mode == "grid":
        for i, c in enumerate(grid(a.grid)):
            print(i, c["name"])
    elif a.mode == "run":
        tune_run(a)
    else:
        cmd_baseline(a)


# ----------------------------------------------------------------------------------------------------------
# python dask_experiments.py mix
# ----------------------------------------------------------------------------------------------------------


HIGH, LOW = 2.5, 0.3
PB_GENERATOR = [1, 1, 1, -1, 1, -1, -1]          # Plackett-Burman, 8 runs, 7 two-level factors


def pb8():
    m = np.array([np.roll(PB_GENERATOR, k) for k in range(7)] + [[-1] * 7])
    assert (m.T @ m == 8 * np.eye(7)).all(), "the columns of the design must be orthogonal"
    return m


def natural_weights(project):
    with open(f"{project}/data/tokens_dedup/mix/test_natural.json") as f:
        return np.array(json.load(f)["weights"])


def tasks_b(project, prev_tag="pilot"):
    """Second stage of the mixture screening: mixtures on the line from the natural mixture to the best mixture of the pilot, balanced and natural
    mixtures, and random mixtures near the best one (inside the range of the pilot). One dict per training run."""
    from topic_groups import GROUPS
    nat = natural_weights(project)
    with open(f"{project}/work/04_training/results/mix/{prev_tag}/analysis.json") as f:
        lm = json.load(f)["linear_model"]["macro"]
    best, (lo, hi) = np.array(lm["best_weights"]), np.array(lm["group_range"]).T
    out = []

    def add(name, kind, w, seed, **kw):
        out.append(dict(name=name, kind=kind, point=0, levels=None, weights=[float(x) for x in np.asarray(w) / np.sum(w)], seed=seed, **kw))
    for alpha in (0.25, 0.5, 1.0):                                        # the line from the natural mixture to the model's best one (the loss is probably
        for seed in (11, 12):                                             # curved: the linear model puts the natural mixture 0.035 above what was measured)
            add(f"path{int(alpha * 100)}_s{seed}", "path", nat + alpha * (best - nat), seed, alpha=alpha)
    balanced = np.array([len(ids) for ids in GROUPS.values()], dtype=float) / 24     # every topic the same share (a group gets as many topics as it has)
    for seed in (11, 12, 13):
        add(f"balanced_s{seed}", "balanced", balanced, seed)
    for seed in (5, 6, 7):
        add(f"natural_s{seed}", "natural", nat, seed)
    rng = np.random.default_rng(2024)
    k = 0
    while k < 6:                                                          # random mixtures around the best one, inside the range of the pilot
        w = rng.dirichlet(best * 60)
        if ((w >= lo) & (w <= hi)).all():
            k += 1
            add(f"rnd{k}_s{20 + k}", "random", w, 20 + k)
    return out


def tasks(project, stage="pilot"):
    """The training runs of the mixture screening: the 7 mixtures of the 8-run Plackett-Burman design (2 seeds each) and the natural mixture (4
    seeds). Stage 'B' gives the second stage instead."""
    if stage == "B":
        return tasks_b(project)
    from topic_groups import GROUP_NAMES
    nat, m = natural_weights(project), pb8()
    out = []
    for i, row in enumerate(m[:7]):                                        # row 8 (all LOW) is the natural mixture: run separately with 4 seeds
        raw = nat * np.where(row > 0, HIGH, LOW)
        w = raw / raw.sum()
        for seed in (1, 2):
            out.append(dict(name=f"pb{i + 1}_s{seed}", kind="design", point=i + 1, levels=row.tolist(), weights=w.tolist(), seed=seed))
    for seed in (1, 2, 3, 4):
        out.append(dict(name=f"natural_s{seed}", kind="natural", point=8, levels=[-1] * 7, weights=nat.tolist(), seed=seed))
    return out


def run_task(cfg, st):
    """One task on one core: build the mixture file, train, return the result. Runs on a Dask worker (or in the plain process of 'single')."""
    t0 = time.time()
    train_dir, tok = f"{st['project']}/work/04_training", f"{st['project']}/data/tokens_dedup"
    mix = f"{tok}/mix"
    out = f"{train_dir}/results/mix/{st['tag']}/runs/{cfg['name']}"
    sets = f"{mix}/sets/{st['tag']}"
    os.makedirs(out, exist_ok=True)
    os.makedirs(sets, exist_ok=True)
    binp = f"{sets}/{cfg['name']}.bin"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=SRC_DIR + os.pathsep + os.environ.get("PYTHONPATH", ""))
    n_tokens = st["steps"] * st["batch"] * st["ctx"]
    make = [sys.executable, st.get("make_script") or os.path.join(SRC_DIR, "pools.py"), "mixset", "--tokens-dir", tok, "--index", f"{tok}/doc_index.npz",
            "--reserved", f"{mix}/reserved_shards.txt", "--weights"] + [f"{w:.8f}" for w in cfg["weights"]] + ["--tokens", str(n_tokens), "--seed", str(cfg["seed"]), "--out", binp]
    with open(f"{out}/make.log", "w") as log:
        r = subprocess.run(make, cwd=train_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"{cfg['name']}: pools.py mixset failed, see {out}/make.log")
    with open(binp[:-4] + ".list", "w") as f:
        f.write(binp + "\n")                                               # an absolute path in a shard list is used as it is
    train = [sys.executable, st.get("train_script") or os.path.join(SRC_DIR, "train_cpu.py"), "--tokens-dir", tok, "--shard-list", binp[:-4] + ".list",
             "--val-file", "val_random.bin", "--val-topics", f"{mix}/val_topics", "--out", out, "--nproc", "1", "--threads", "1",
             "--steps", str(st["steps"]), "--batch", str(st["batch"]), "--warmup", str(st["warmup"]), "--eval-every", "0",
             "--lr", "2e-3", "--wd", "0", "--schedule", "constant_cooldown", "--cooldown-frac", "0.2", "--min-lr-ratio", "0.1", "--seed", str(cfg["seed"])]
    with open(f"{out}/train.log", "w") as log:
        r = subprocess.run(train, cwd=train_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
    t1 = time.time()
    if r.returncode != 0:
        raise RuntimeError(f"{cfg['name']}: train_cpu.py failed, see {out}/train.log")
    with open(f"{out}/summary_n1.json") as f:
        s = json.load(f)
    try:
        from distributed import get_worker
        worker = get_worker().address
    except Exception:
        worker = "none"
    return dict(cfg, tag=st["tag"], final_val_loss=s["final_val_loss"], topic_val_loss=s["topic_val_loss"], topic_val_macro=s["topic_val_macro"],
                train_seconds=s["train_seconds"], median_step_seconds=s["median_step_seconds"], start=t0, end=t1, task_seconds=t1 - t0,
                host=s["host"], cpu=s["cpu"], worker=worker)


def mix_settings(a, tag):
    return dict(project=a.project, tag=tag, steps=a.steps, batch=a.batch, ctx=128, warmup=a.warmup, train_script=a.train_script, make_script=a.make_script)


def mix_run(a):
    """Mixture screening on a running Dask cluster: one training task per mixture and seed, timed like tune_run. Writes results.jsonl, timing.json
    and the Dask performance report."""
    from distributed import Client, as_completed, performance_report
    tag, cfgs = a.tag, tasks(a.project, a.stage)
    d = f"{a.project}/work/04_training/results/mix/{tag}"
    os.makedirs(d, exist_ok=True)
    client = Client(scheduler_file=a.scheduler_file)
    t_wait = time.time()
    client.wait_for_workers(a.workers, timeout=a.wait_timeout)         # the timer starts when ALL workers are there
    t_ready = time.time()
    n_workers = len(client.scheduler_info()["workers"])
    with performance_report(filename=f"{d}/dask_report_{tag}.html"):
        t_submit = time.time()
        futures = [client.submit(run_task, c, mix_settings(a, tag), pure=False, retries=1) for c in cfgs]
        results = [f.result() for f in as_completed(futures)]
        t_done = time.time()
    with open(f"{d}/results.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in sorted(results, key=lambda r: r["name"])) + "\n")
    wall = t_done - t_submit
    timing = dict(tag=tag, workers_requested=a.workers, workers_seen=n_workers, tasks=len(cfgs), wait_for_workers_s=t_ready - t_wait, wall_s=wall,
                  sum_task_s=sum(r["task_seconds"] for r in results), utilization=sum(r["task_seconds"] for r in results) / (a.workers * wall),
                  steps=a.steps, batch=a.batch)
    with open(f"{d}/timing.json", "w") as f:
        json.dump(timing, f, indent=1)
    print(json.dumps(timing, indent=1))
    client.close()


def cmd_full(a):
    """Weight files and a script with one sbatch line per full-length run (mix_full.sbatch)."""
    nat = natural_weights(a.project)
    wdir = f"{a.project}/data/tokens_dedup/mix/full_weights"
    os.makedirs(wdir, exist_ok=True)
    runs = []                                                              # (name, weights, fraction of the different data, minimum educational score)
    if a.set == "rank":
        for c in tasks(a.project)[:14:2]:                                  # the 7 design points (seed 1 of each), then the natural mixture
            runs.append((f"rank_{c['name'][:-3]}", c["weights"], 1.0, 0))
        runs.append(("rank_natural", nat.tolist(), 1.0, 0))
    else:
        if a.best is None or len(a.best) != 7 or abs(sum(a.best) - 1) > 1e-6:
            sys.exit("--set final needs --best with 7 weights that add up to 1")
        for label, w, q in (("natural", nat.tolist(), 0), ("best", list(a.best), 0), ("natural_q4", nat.tolist(), 4), ("best_q4", list(a.best), 4)):
            for f in (1.0, 0.5, 0.25):                                     # q4: only documents with educational score >= 4 (13% of the documents)
                runs.append((f"final_{label}_f{int(f * 100)}", w, f, q))
    script = f"{a.project}/work/04_training/submit_full_{a.set}.sh"
    lines = ["#!/bin/bash", f"# {len(runs)} full-length runs (set {a.set}); each is 16 processes x 1,600 steps (about 30 minutes)", f"cd {a.project}/work/04_training; mkdir -p logs"]
    for name, w, f, q in runs:
        with open(f"{wdir}/{name}.json", "w") as fh:
            json.dump(dict(name=name, weights=[float(x) for x in w], fraction=f), fh)
        lines.append(f"sbatch --job-name={name} --export=ALL,NAME={name},WFILE={wdir}/{name}.json,SEED=1234,FRAC={f},MINSCORE={q},SRC={SRC_DIR} {SLURM_DIR}/mix_full.sbatch")
    with open(script, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"{len(runs)} runs:", [r[0] for r in runs], f"\nrun:  bash {script}")


def mix_main():
    """Command-line entry of the mixture screening on the 8M model (modes design, single, run, full): reads the options and starts the chosen mode (see _DOC_MIX)."""
    ap = argparse.ArgumentParser(description=_DOC_MIX, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["design", "single", "run", "full"])
    ap.add_argument("--stage", choices=["pilot", "B"], default="pilot")
    ap.add_argument("--set", choices=["rank", "final"], default="rank")
    ap.add_argument("--best", type=float, nargs="*", default=None, help="the 7 weights of the best mixture (for --set final)")
    ap.add_argument("--project", default="/scratch/long.ru/project")
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--scheduler-file", default=None)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--wait-timeout", type=int, default=3 * 3600)
    ap.add_argument("--train-script", default=None, help="for tests: another training script")
    ap.add_argument("--make-script", default=None, help="for tests: another mixture script")
    a = ap.parse_args()
    if a.mode == "design":
        from topic_groups import GROUP_NAMES
        nat = natural_weights(a.project)
        print("groups:", GROUP_NAMES, "\nnatural:", [round(float(x), 3) for x in nat], f"\nLOW = {LOW} x natural, HIGH = {HIGH} x natural, then normalised\n")
        for i, c in enumerate(tasks(a.project, a.stage)):
            lev = "".join("+" if v > 0 else "-" for v in c["levels"]) if c["levels"] else "-------"[:0] + "(" + c["kind"] + ")"
            print(f"{i:2d} {c['name']:<14} {lev:<10} weights {[round(w, 3) for w in c['weights']]}")
    elif a.mode == "single":
        r = run_task(tasks(a.project, a.stage)[a.index], mix_settings(a, a.tag + "_single"))
        print(json.dumps(r, indent=1))
    elif a.mode == "full":
        cmd_full(a)
    else:
        mix_run(a)


# ----------------------------------------------------------------------------------------------------------
# python dask_experiments.py granularity
# ----------------------------------------------------------------------------------------------------------


def hash64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=8).digest(), "little")


def work(task):
    """One task: row groups a..b-1 of one file. Returns the time spent in each part."""
    path, a, b = task
    t0 = time.perf_counter()
    pf = pq.ParquetFile(path)                                  # opening a file reads its footer (the metadata of every row group)
    t1 = time.perf_counter()
    d = pf.read_row_groups(list(range(a, b)), columns=["text", "url"]).to_pandas()
    t2 = time.perf_counter()
    h = 0
    for s in d["text"].tolist():
        h ^= hash64(s)
    for s in d["url"].tolist():
        h ^= hash64(s)
    t3 = time.perf_counter()
    return dict(open=t1 - t0, read=t2 - t1, hash=t3 - t2, docs=len(d))


def granularity_main():
    """Task-size experiment: the same parquet files are read and hashed with 1 to 100 row groups per Dask task on one node; the time of every
    setting is saved in granularity_dask.json."""
    ap = argparse.ArgumentParser(description=_DOC_GRAN, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="/scratch/long.ru/project/data/fineweb-edu/sample/10BT")
    ap.add_argument("--out", default="/scratch/long.ru/project/work/03_exploration/results/granularity_dask.json")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--files", type=int, default=3)
    ap.add_argument("--rg-per-task", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50, 100])        # 250 was tried: 3 tasks of 250 row groups each killed the workers (memory)
    a = ap.parse_args()
    from distributed import Client, LocalCluster
    files = sorted(glob.glob(os.path.join(a.src, "*.parquet")))[:a.files]
    n_rg = [pq.ParquetFile(f).metadata.num_row_groups for f in files]
    cluster = LocalCluster(n_workers=a.workers, threads_per_worker=1, processes=True, silence_logs=40)
    client = Client(cluster)
    client.wait_for_workers(a.workers)

    def run(rg):
        tasks = [(f, s, min(s + rg, n)) for f, n in zip(files, n_rg) for s in range(0, n, rg)]
        t0 = time.time()
        futures = [client.submit(work, t, pure=False) for t in tasks]
        res = [f.result() for f in futures]
        return tasks, res, time.time() - t0

    run(20)                                                    # warm-up: every setting then reads files that are in the page cache
    rows = []
    for rg in a.rg_per_task:
        tasks, res, wall = run(rg)
        total = sum(r["open"] + r["read"] + r["hash"] for r in res)
        rows.append(dict(rg_per_task=rg, docs_per_task=rg * 1000, tasks=len(tasks), workers=a.workers, wall_s=wall, task_seconds=total,
                         open_s=sum(r["open"] for r in res), read_s=sum(r["read"] for r in res), hash_s=sum(r["hash"] for r in res),
                         utilization=total / (a.workers * wall), overhead_s_per_task=(a.workers * wall - total) / len(tasks), docs=sum(r["docs"] for r in res)))
        print(f"{rg:4d} row groups/task: {len(tasks):5d} tasks, wall {wall:6.1f} s, utilization {rows[-1]['utilization']:.2f}, open share {rows[-1]['open_s'] / total:.1%}", flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as f:                            # after every size: a later size that fails does not lose the earlier ones
            json.dump(rows, f, indent=1)
    client.close()
    cluster.close()


# ----------------------------------------------------------------------------------------------------------
# the help texts
# ----------------------------------------------------------------------------------------------------------


_DOC_TUNE = """
dask_experiments.py tune -- hyperparameter search with task-level parallelism (Dask) and the weak-scaling experiment.

The search space: learning rate {5e-4, 1e-3, 2e-3, 4e-3} x weight decay {0, 0.1} x schedule {cosine, constant_cooldown} x seed.
The planned search is the first 32 configurations (seeds 1, 2) of grid(); seeds 3 and 4 add 32 more for a 32-worker run.
Every task is one complete single-process, single-thread training run of train_cpu.py (batch 96, --steps steps).

  python dask_experiments.py tune grid [--grid stage2]                   print the 64 configurations in order (stage 1, or the refined stage 2)
  python dask_experiments.py tune run --workers W --scheduler-file F     Dask client: wait for W workers, run the FIRST 2*W configurations
                                                             (so every run contains the runs of the smaller ones), save the results
  python dask_experiments.py tune baseline --index I                     the same task without Dask (a plain sbatch job): the serial reference

Weak scaling: W workers get 2*W tasks, i.e. 2 tasks per worker, so the ideal wall-clock time does not depend on W.
Outputs: <project>/work/04_training/results/tune/<tag>/ with runs/<config>/ (summary_n1.json, train.log),
results.jsonl (one line per task), timing.json and dask_report_<tag>.html; tag is W<W> or baseline.
"""


_DOC_MIX = """
dask_experiments.py mix -- the topic-mixture screening (RegMix / WebOrganizer idea in miniature), parallel over tasks with Dask.

A TASK = build a training file with one mixture of the 7 topic groups (pools.py mixset, about 10 s), then train the 8M-parameter proxy model
on it for --steps steps on ONE core (train_cpu.py, the tuned hyperparameters) and measure the validation loss of every topic.

The design (pilot): a two-level Plackett-Burman design with 8 runs for the 7 groups. In a run every group is either LOW (0.3 x its natural share)
or HIGH (2.5 x), the shares are then normalised to add up to 1. Every group is HIGH in 4 runs and LOW in the other 4, and every pair of groups is
balanced, so the effect of each group on a loss = (mean loss of its 4 HIGH runs) - (mean loss of its 4 LOW runs). The 8th run (everything LOW)
is the natural mixture. Every design point is trained with 2 seeds, and the natural mixture with 4 seeds in total: the seeds measure the noise
that an effect has to exceed.   7 points x 2 seeds + 4 natural runs = 18 tasks.

  python dask_experiments.py mix design [--stage B]                       print the tasks with their mixtures (needs mix/test_natural.json; stage B also pilot/analysis.json)
  python dask_experiments.py mix single --index I [--steps 40]            one task as a plain process, without Dask (to test)
  python dask_experiments.py mix run --workers W --scheduler-file F       Dask client: wait for W workers, run all tasks, save the results
  python dask_experiments.py mix full --set rank|final [--best w1 .. w7]  write the weight files and a script that submits the FULL-LENGTH runs (16 processes,
                                                              1,600 steps, mix_full.sbatch): "rank" = the 7 design points + natural, to see whether the
                                                              ranking of the 400-step screening holds at 1,600 steps; "final" = natural and --best, each with
                                                              100%, 50% and 25% of the different data (seen 1, 2 and 4 times)
Stage B (after the pilot, 18 tasks): the line from the natural mixture to the best mixture of the linear model (alpha 0.25, 0.5 and 1.0, 2 seeds each),
the topic-balanced mixture (every one of the 24 topics the same share, 3 seeds), 3 more natural runs, and 6 random mixtures around the best one.
Outputs: <project>/work/04_training/results/mix/<tag>/ with runs/<task>/ (summary_n1.json, train.log, make.log), results.jsonl, timing.json.
"""


_DOC_GRAN = """
dask_experiments.py granularity -- how big should a Dask task be?

The same work (read the text and the address of every document of the first --files parquet files and fingerprint them)
is run with different task sizes: --rg-per-task row groups (1000 documents each) per task. For every size it measures the wall-clock
time and splits the time of the tasks into: opening the file (reading its footer), reading and decompressing the rows, and the
fingerprinting. Too small tasks: opening the file and the scheduler's work for every task dominate. Too big tasks: fewer tasks than
workers, or a long tail at the end where most workers are idle.

  python dask_experiments.py granularity --workers 15 --files 3 --rg-per-task 1 2 5 10 20 50 100

The result file is written after every size, so that a size that fails (a task of 250 row groups needs several GB per worker) does not lose the others.
"""


COMMANDS = {"tune": tune_main, "mix": mix_main, "granularity": granularity_main}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python dask_experiments.py {tune|mix|granularity} [options]   (python dask_experiments.py <command> --help)")
        sys.exit(2)
    COMMANDS[sys.argv.pop(1)]()
