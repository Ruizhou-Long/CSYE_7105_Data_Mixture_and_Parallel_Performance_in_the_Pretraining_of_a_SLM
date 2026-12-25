#!/usr/bin/env python3
"""
train_cpu.py -- small GPT-2-style language model on the FineWeb-Edu token shards (CPU, optional multi-process).

  --nproc 1   one process, plain PyTorch (the serial baseline)
  --nproc N   N processes on one node, torch.distributed (gloo) + DistributedDataParallel.
              The global batch is the same as with --nproc 1: every process computes the gradient of its slice
              of the global batch and DDP averages the gradients, so the update equals the serial one up to
              floating-point rounding.

Defaults are the proxy model of the proposal: 8 layers, width 128, 4 heads, context 128, GPT-2 vocabulary
(50257), tied input/output embeddings, ~8M parameters, global batch 48 sequences, 700 steps (~4.3M tokens).

Quick checks (run these first, they are short):
  python train_cpu.py --tokens-dir TOK --out runs/bench1 --nproc 1 --bench           # step time, tokens/s
  python train_cpu.py --tokens-dir TOK --out runs/grad4  --nproc 4 --steps 2 --check-grad --no-eval
Profiling and probes (used for the CPU analysis):
  python train_cpu.py ... --profile --trace   a torch profiler window of a few steps; trace.json is read by profiling.py cpu-trace
  python train_cpu.py ... --sync-probe        timing probe, NOT a real run: never all-reduce; step time with sync minus without = exposed communication
  python train_cpu.py ... --comm-bench        an all-reduce of a gradient-sized buffer alone, in one piece and in pieces of 0.25 ... 25 MB
This file is train_proxy.py plus the profiling options (train_proxy_prof.py); with the defaults it behaves exactly like train_proxy.py.
The model, the data classes and the learning-rate schedule are in llm.py.
"""
import argparse
import contextlib
import csv
import json
import math
import os
import socket
import statistics
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import record_function

from llm import (GPT, SeqSampler, TokenStream, count_flops_per_token, lr_at, make_optimizer, read_shard_list, split_ids, topic_validation,
                 val_ids)


VOCAB = 50257


# ----------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def topology():
    """'<logical CPUs> logical CPUs -> <n> physical cores' for the CPUs this job may use."""
    cpus = sorted(os.sched_getaffinity(0))
    try:
        def core(c):
            b = f"/sys/devices/system/cpu/cpu{c}/topology/"
            return open(b + "physical_package_id").read().strip() + "-" + open(b + "core_id").read().strip()
        return f"{len(cpus)} logical CPUs -> {len({core(c) for c in cpus})} physical cores"
    except OSError:
        return f"{len(cpus)} logical CPUs (topology unreadable)"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def grad_check(cfg, init_state, model, x_full, y_full):
    """Compare the gradient the (possibly distributed) model just computed with the gradient of a fresh
    single-process model that has the same initial weights and sees the whole global batch."""
    ref = GPT(**cfg)
    ref.load_state_dict(init_state)
    ref.zero_grad()
    ref(x_full, y_full).backward()
    ref_max = max(p.grad.abs().max().item() for p in ref.parameters())
    worst = 0.0
    for p, q in zip(model.parameters(), ref.parameters()):
        worst = max(worst, (p.grad - q.grad).abs().max().item())
    return worst, worst / max(ref_max, 1e-30)


@torch.no_grad()
def evaluate(model, stream, ids_all, ctx, rank, nproc, micro=64):
    """Validation loss of the model: each process scores its share of the validation sequences, the sums are added with an all-reduce, and the mean loss per token is returned."""
    model.eval()
    mine = split_ids(ids_all, rank, nproc)
    tot = torch.zeros(2, dtype=torch.float64)
    for i in range(0, len(mine), micro):
        w = np.stack([stream.read(int(s) * ctx, ctx + 1) for s in mine[i:i + micro]])
        x, y = torch.from_numpy(w[:, :-1]), torch.from_numpy(w[:, 1:])
        tot[0] += model.loss_sum(x, y).item()
        tot[1] += y.numel()
    if nproc > 1:
        dist.all_reduce(tot)
    model.train()
    return (tot[0] / tot[1]).item()


@torch.no_grad()
def comm_bench(n_bytes, sizes_mb=(0.25, 0.5, 1, 2, 5, 25), reps=20):
    """All-reduce (Gloo, CPU) of a buffer as big as the gradients, ALONE: the ceiling of the communication cost per step, once in one piece and in
    pieces of the given sizes (what DDP does with its buckets, but without any overlap with the backward computation)."""
    out = {"bytes": int(n_bytes), "world": dist.get_world_size(), "pieces": {}}
    for label, piece in [("whole", n_bytes)] + [(f"{mb}MB", int(mb * 1e6)) for mb in sizes_mb]:
        piece = min(piece, n_bytes)
        n_pieces = math.ceil(n_bytes / piece)
        buf = torch.zeros(piece // 4)
        for _ in range(3):
            dist.all_reduce(buf)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(reps):
            for _ in range(n_pieces):
                dist.all_reduce(buf)
        dist.barrier()
        out["pieces"][label] = dict(count=n_pieces, seconds=round((time.perf_counter() - t0) / reps, 5))
    return out


# ----------------------------------------------------------------------------------------------------------
# one process of the run (rank r of nproc)
# ----------------------------------------------------------------------------------------------------------


def worker(rank, nproc, args, port):
    """One process (rank) of the CPU training run. It joins the process group, builds the model (identical in every process), trains with data
    parallelism (DDP: every process works on its slice of the global batch and the gradients are averaged), times each phase of every step,
    evaluates, and rank 0 writes log.csv and summary_n<nproc>.json."""
    # 1. join the group of processes (Gloo is the backend for CPUs), set the threads and pin this process to its own cores
    if nproc > 1:
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=nproc)
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if args.pin:
        cpus = sorted(os.sched_getaffinity(0))
        mine = cpus[rank * args.threads:(rank + 1) * args.threads]
        if len(mine) == args.threads:
            os.sched_setaffinity(0, set(mine))
        elif rank == 0:
            print("note: fewer CPUs than processes x threads; not pinning", flush=True)

    # 2. the model: the same seed gives the same weights in every process; DDP then averages the gradients of the processes in the backward pass
    ctx, B = args.ctx, args.batch
    cfg = dict(vocab=VOCAB, ctx=ctx, d=args.d_model, n_layer=args.layers, n_head=args.heads)
    torch.manual_seed(args.seed)                          # identical initial weights in every process
    model = GPT(**cfg)
    n_params = sum(p.numel() for p in model.parameters())
    init_state = {k: v.clone() for k, v in model.state_dict().items()} if (args.check_grad and rank == 0) else None
    net = DDP(model, bucket_cap_mb=args.bucket_mb, gradient_as_bucket_view=args.bucket_view) if nproc > 1 else model
    flops_per_token = count_flops_per_token(model, args.layers, args.d_model, args.ctx)
    comm = None
    if args.comm_bench and nproc > 1:
        comm = comm_bench(n_params * 4)
        if rank == 0:
            print("isolated all-reduce:", json.dumps(comm), flush=True)

    # 3. the optimizer (AdamW), then the data: this process reads its own slice of every global batch from the token shards; the validation set is fixed
    opt = make_optimizer(model, args.lr, args.wd, args.fused_opt)

    stream = TokenStream(read_shard_list(args.tokens_dir, args.shards, args.shard_list))
    need = args.steps * B
    unique = None if args.unique_fraction is None else max(1, int(round(args.unique_fraction * need)))
    sampler = SeqSampler(stream, ctx, args.seed, unique=unique)
    if need > sampler.n_seq and unique is None:
        sys.exit(f"{args.steps} steps x {B} sequences = {need} > {sampler.n_seq} available: raise --shards")
    val_stream = TokenStream([os.path.join(args.tokens_dir, args.val_file)])
    do_eval = args.eval_every > 0 or not args.no_eval
    ids_mid = val_ids(val_stream, ctx, args.eval_tokens, nproc) if do_eval else None
    ids_fin = val_ids(val_stream, ctx, args.final_eval_tokens, nproc) if do_eval else None

    # only rank 0 prints and writes log.csv (the seconds of every phase of every step)
    if rank == 0:
        print(f"model: {n_params / 1e6:.2f}M parameters | {nproc} process(es) x {args.threads} thread(s) | "
              f"global batch {B} x {ctx} = {B * ctx} tokens | {args.steps} steps = {args.steps * B * ctx / 1e6:.2f}M tokens\n"
              f"host {socket.gethostname()} | {cpu_model()} | {args.topology} | torch {torch.__version__}", flush=True)
        log_f = open(os.path.join(args.out, "log.csv"), "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["step", "lr", "train_loss", "val_loss", "t_data", "t_fwd", "t_bwd", "t_opt", "t_step"])

    prof, prof_done = None, False
    if args.profile and rank == 0:
        from torch.profiler import ProfilerActivity, profile
        prof = profile(activities=[ProfilerActivity.CPU])

    # 4. the training loop. One step = learning rate -> data -> forward -> backward (DDP all-reduces the gradients here) -> clip and optimizer step.
    # ph keeps the seconds of every phase of every step
    ph = {k: [] for k in ("data", "fwd", "bwd", "opt", "step")}
    t_eval = 0.0
    wall0 = time.perf_counter()
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup, args.schedule, args.min_lr_ratio, args.cooldown_frac)
        for g in opt.param_groups:
            g["lr"] = lr
        if prof is not None and step == args.profile_from:
            prof.start()

        # data: the sequences of this step (they depend only on the seed and the step); this process takes its slice
        t0 = time.perf_counter()
        ids = sampler.batch_indices(step, B)
        xs, ys = sampler.get(split_ids(ids, rank, nproc))
        x, y = torch.from_numpy(xs), torch.from_numpy(ys)
        t1 = time.perf_counter()
        # forward and backward
        opt.zero_grad(set_to_none=True)
        with (net.no_sync() if (nproc > 1 and args.sync_probe) else contextlib.nullcontext()):      # --sync-probe: never all-reduce (timing only)
            with record_function("phase:forward"):
                loss = net(x, y)
            t2 = time.perf_counter()
            with record_function("phase:backward"):
                loss.backward()                           # with DDP the gradient all-reduce happens in here
        t3 = time.perf_counter()
        if step == 0 and args.check_grad and rank == 0:
            xf, yf = sampler.get(ids)
            ab, rel = grad_check(cfg, init_state, model, torch.from_numpy(xf), torch.from_numpy(yf))
            print(f"GRAD CHECK (step 0): max |g - g_ref| = {ab:.3e}, relative to max |g_ref| = {rel:.3e}  "
                  f"({'OK' if rel < 1e-4 else 'TOO LARGE - investigate'})", flush=True)
        # clip the norm of the gradient, then update the weights
        with record_function("phase:optimizer"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
        t4 = time.perf_counter()
        if prof is not None and step == args.profile_from + args.profile_steps - 1:
            prof.stop()
            prof_done = True

        for k, v in zip(ph, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
            ph[k].append(v)

        # logging: the training loss is averaged over the processes; the validation loss only every --eval-every steps
        train_loss = val_loss = ""
        if (step + 1) % args.log_every == 0 or step == args.steps - 1:
            lv = loss.detach().to(torch.float64).clone()
            if nproc > 1:
                dist.all_reduce(lv)
                lv /= nproc
            train_loss = f"{lv.item():.4f}"
        if args.eval_every > 0 and (step + 1) % args.eval_every == 0 and step != args.steps - 1:
            te = time.perf_counter()
            val_loss = f"{evaluate(model, val_stream, ids_mid, ctx, rank, nproc):.4f}"
            t_eval += time.perf_counter() - te
        if rank == 0:
            log.writerow([step + 1, f"{lr:.3e}", train_loss, val_loss] + [f"{ph[k][-1]:.4f}" for k in ph])
            if train_loss and ((step + 1) % args.log_every == 0 or step == args.steps - 1):
                print(f"step {step + 1:5d}/{args.steps} lr {lr:.2e} loss {train_loss} val {val_loss or '-'} "
                      f"step {ph['step'][-1]:.2f}s (bwd {ph['bwd'][-1]:.2f}s)", flush=True)
                log_f.flush()

    # 5. the final evaluation: the validation loss, and the loss of every topic if --val-topics is given
    final_val = None
    if not args.no_eval:
        te = time.perf_counter()
        final_val = evaluate(model, val_stream, ids_fin, ctx, rank, nproc)
        t_eval += time.perf_counter() - te
    topic_loss = None
    if args.val_topics and not args.no_eval:
        te = time.perf_counter()
        topic_loss = topic_validation(args.tokens_dir, args.val_topics, ctx, nproc, lambda stream, ids: evaluate(model, stream, ids, ctx, rank, nproc))
        t_eval += time.perf_counter() - te
    wall = time.perf_counter() - wall0

    # 6. rank 0 summarises the run in summary_n<nproc>.json: medians of the phases (the first steps are warm-up and left out), tokens per second,
    # and the MFU = achieved FLOP/s per core / the assumed peak of a core
    if rank == 0:
        skip = min(args.bench_warmup, args.steps // 2) if args.bench_warmup is not None else min(3, args.steps // 3)
        med = {k: statistics.median(v[skip:]) for k, v in ph.items()}
        q1, q3 = np.percentile(ph["step"][skip:], [25, 75])
        gflops_core = B * ctx / med["step"] * flops_per_token / nproc / 1e9
        train_seconds = sum(ph["step"])
        tokens = args.steps * B * ctx
        summary = dict(
            nproc=nproc, threads=args.threads, steps=args.steps, global_batch=B, ctx=ctx, tokens=tokens,
            params=n_params, lr=args.lr, schedule=args.schedule, seed=args.seed, final_val_loss=final_val,
            topic_val_loss=topic_loss, topic_val_macro=(float(np.mean(topic_loss)) if topic_loss else None),
            final_train_loss=float(train_loss) if train_loss else None,
            train_seconds=round(train_seconds, 2), eval_seconds=round(t_eval, 2), wall_seconds=round(wall, 2),
            median_step_seconds=round(med["step"], 4), median_data=round(med["data"], 4),
            median_fwd=round(med["fwd"], 4), median_bwd=round(med["bwd"], 4), median_opt=round(med["opt"], 4),
            tokens_per_second_median=round(B * ctx / med["step"], 1),
            tokens_per_second_overall=round(tokens / train_seconds, 1),
            host=socket.gethostname(), cpu=cpu_model(), topology=args.topology, torch=torch.__version__,
            step_seconds_iqr=round(float(q3 - q1), 4), step_seconds_min=round(min(ph["step"][skip:]), 4), step_seconds_max=round(max(ph["step"][skip:]), 4),
            steps_in_statistics=len(ph["step"]) - skip, flops_per_token=int(flops_per_token), achieved_gflops_per_core=round(gflops_core, 2),
            assumed_peak_gflops_per_core=args.peak_gflops_per_core, mfu_assumed=round(gflops_core / args.peak_gflops_per_core, 4),
            sync_probe=bool(args.sync_probe), comm_isolated=comm, step_times=[round(v, 4) for v in ph["step"]] if args.steps <= 200 else None,
            pinned=bool(args.pin), bucket_mb=args.bucket_mb, fused_opt=bool(args.fused_opt), unique_fraction=args.unique_fraction, unique_sequences=int(sampler.n_seq), epochs=(need / sampler.n_seq), bucket_view=bool(args.bucket_view), wd=args.wd,
        )
        with open(os.path.join(args.out, f"summary_n{nproc}.json"), "w") as f:
            json.dump(summary, f, indent=1)
        log_f.close()
        print(json.dumps(summary, indent=1), flush=True)
        if prof is not None and prof_done:
            with open(os.path.join(args.out, "profile.txt"), "w") as f:
                f.write(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))
            if args.trace:
                prof.export_chrome_trace(os.path.join(args.out, "trace.json"))
        if args.save_model:
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))

    if nproc > 1:
        dist.barrier()
        dist.destroy_process_group()


# ----------------------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------------------


def parse():
    """The command-line options of the CPU training (see the docstring of the module)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens-dir", required=True, help="folder with train_shards.txt, val.bin and the shards")
    p.add_argument("--out", required=True)
    p.add_argument("--nproc", type=int, default=1)
    p.add_argument("--threads", type=int, default=1, help="intra-op threads per process")
    p.add_argument("--fused-opt", action="store_true", help="fused AdamW (one pass over the parameters instead of about eight)")
    p.add_argument("--bucket-view", action="store_true", help="DDP: gradients live inside the all-reduce buckets (saves a copy)")
    p.add_argument("--no-pin", dest="pin", action="store_false", help="do not pin process r to its own CPU")
    p.add_argument("--bucket-mb", type=float, default=25, help="DDP gradient bucket size")
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=128)
    p.add_argument("--batch", type=int, default=48, help="global batch in sequences")
    p.add_argument("--steps", type=int, default=700)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=35)
    p.add_argument("--schedule", choices=["cosine", "constant_cooldown"], default="cosine")
    p.add_argument("--cooldown-frac", type=float, default=0.2)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--unique-fraction", type=float, default=None, help="use only this fraction of the steps x batch sequences as DIFFERENT data and repeat it (0.5 = every sequence is seen twice, 0.25 = four times); the number of steps stays the same")
    p.add_argument("--shards", type=int, default=1, help="how many training shards to read (about 20M tokens each)")
    p.add_argument("--shard-list", default=None, help="file in --tokens-dir that names the training shards to use (all of them); overrides --shards")
    p.add_argument("--val-file", default="val.bin", help="validation token file inside --tokens-dir")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-tokens", type=int, default=65536)
    p.add_argument("--final-eval-tokens", type=int, default=262144)
    p.add_argument("--no-eval", action="store_true", help="no final evaluation (and none during training if --eval-every 0)")
    p.add_argument("--val-topics", default=None, help="stratified validation set (pools.py val): path without extension, or a name inside --tokens-dir; "
                   "the final evaluation then also gives the loss of every topic (topic_val_loss in the summary)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--check-grad", action="store_true", help="step 0: compare the gradient with a single-process reference")
    p.add_argument("--bench", action="store_true", help="short timing run: --bench-steps steps, no evaluation")
    p.add_argument("--bench-steps", type=int, default=12)
    p.add_argument("--profile", action="store_true", help="PyTorch profiler on a few steps of rank 0 -> profile.txt")
    p.add_argument("--profile-from", type=int, default=5)
    p.add_argument("--profile-steps", type=int, default=3)
    p.add_argument("--trace", action="store_true", help="with --profile: also write trace.json (read it with profiling.py cpu-trace)")
    p.add_argument("--sync-probe", action="store_true", help="timing probe, NOT a real run: never all-reduce; step time with sync minus step time without = communication that is not hidden")
    p.add_argument("--comm-bench", action="store_true", help="time an all-reduce of a gradient-sized buffer alone, in one piece and in pieces of 0.25 ... 25 MB")
    p.add_argument("--bench-warmup", type=int, default=None, help="steps left out of the statistics (default: the first third, at most 3)")
    p.add_argument("--peak-gflops-per-core", type=float, default=128.0, help="ASSUMED peak of one core (fp32, AVX-512, 2.2 GHz) for the MFU: not measured")
    p.add_argument("--save-model", action="store_true")
    a = p.parse_args()
    if a.bench:
        a.steps, a.eval_every, a.no_eval = a.bench_steps, 0, True
    if a.batch % a.nproc:
        sys.exit(f"--batch {a.batch} is not divisible by --nproc {a.nproc}")
    if a.no_eval:
        a.eval_every = 0
    return a


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    args.topology = topology()
    port = free_port()
    if args.nproc == 1:
        worker(0, 1, args, port)
    else:
        mp.spawn(worker, args=(args.nproc, args, port), nprocs=args.nproc, join=True)


if __name__ == "__main__":
    main()
