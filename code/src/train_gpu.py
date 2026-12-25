#!/usr/bin/env python3
"""
train_gpu.py -- GPT-2-style language model on the FineWeb-Edu token shards, on NVIDIA GPUs (fp16 autocast, optional DDP with NCCL).

  python train_gpu.py ...                                   one GPU, plain PyTorch (the serial baseline)
  torchrun --standalone --nproc_per_node=G train_gpu.py ... G GPUs of one node, DistributedDataParallel (NCCL)

Same design as train_cpu.py: the GLOBAL batch is the same for every number of GPUs (each GPU computes the gradient of its slice,
DDP averages the gradients), and the order of the training sequences depends only on (seed, batch, step), so 1, 2, 3 or 4 GPUs see
exactly the same data at every step. Because a GPU cannot hold a whole slice at once, a slice is processed in micro-batches of
--micro sequences and the gradients are accumulated; the all-reduce happens only after the last micro-batch.

Default model: 8 layers, width 512, 8 heads, context 512, vocabulary padded to 50304 -> about 51M parameters.
Quick check (12 steps, no evaluation, prints the step time and the peak GPU memory):
  python train_gpu.py --tokens-dir TOK --shard-list proxy_gpu_shards.txt --val-file val_random.bin --out runs/g1 --bench
The model, the data classes and the learning-rate schedule are in llm.py; the topic pools and the mixture sampler (--pools-dir) are in pools.py.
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
from torch.nn.parallel import DistributedDataParallel as DDP

from llm import (GPT, SeqSampler, TokenStream, count_flops_per_token, lr_at, make_optimizer, read_shard_list, split_ids, topic_validation,
                 val_ids)


@torch.no_grad()
def evaluate(model, stream, ids_all, ctx, rank, world, device, micro):
    """Mean cross-entropy over the validation sequences; the sequences are split over the GPUs and the sums are all-reduced."""
    model.eval()
    mine = split_ids(ids_all, rank, world)
    tot = torch.zeros(2, dtype=torch.float64, device=device)
    for i in range(0, len(mine), micro):
        w = np.stack([stream.read(int(s) * ctx, ctx + 1) for s in mine[i:i + micro]])
        x = torch.from_numpy(np.ascontiguousarray(w[:, :-1])).to(device)
        y = torch.from_numpy(np.ascontiguousarray(w[:, 1:])).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            tot[0] += model.loss_sum(x, y).double()
        tot[1] += y.numel()
    if world > 1:
        dist.all_reduce(tot)
    model.train()
    return (tot[0] / tot[1]).item()


def cuda_event():
    """Record a CUDA event now: it marks a point on the GPU's timeline without blocking the CPU, so the GPU time of a phase is the difference of
    two events."""
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


@torch.no_grad()
def comm_bench(device, n_bytes, bucket_mb, reps=30):
    """All-reduce of a buffer as big as the gradients, alone on the GPUs: the ceiling of the communication cost per step (notes 15.22:
    a micro-benchmark gives the ceiling, the end-to-end run tells where you are). Once in one piece and once in bucket-sized pieces."""
    out = {"bytes": n_bytes, "world": dist.get_world_size()}
    n = dist.get_world_size()
    for label, piece in (("one_piece", n_bytes), ("bucket_pieces", int(bucket_mb * 1e6))):
        piece = min(piece, n_bytes)
        n_pieces = math.ceil(n_bytes / piece)
        buf = torch.zeros(piece // 4, dtype=torch.float32, device=device)
        for _ in range(5):
            dist.all_reduce(buf)
        torch.cuda.synchronize()
        e0 = cuda_event()
        for _ in range(reps):
            for _ in range(n_pieces):
                dist.all_reduce(buf)
        e1 = cuda_event()
        torch.cuda.synchronize()
        sec = e0.elapsed_time(e1) / 1000 / reps
        out[label] = dict(pieces=n_pieces, seconds=round(sec, 5), bus_gb_per_s=round(2 * (n - 1) / n * n_bytes / sec / 1e9, 1))
    return out


def main():
    """Train the GPT model on one or several GPUs (data parallel with DDP and NCCL; use torchrun for more than one GPU): read the options, build
    the model, the optimizer and the data, run the training loop with the time of every phase, evaluate, and write log.csv and
    summary_n<GPUs>.json."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shard-list", default=None, help="file in --tokens-dir naming the training shards (all of them)")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--val-file", default="val.bin")
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--vocab", type=int, default=50304, help="GPT-2 has 50257 tokens; 50304 is a multiple of 64 (faster matrix products)")
    p.add_argument("--batch", type=int, default=128, help="GLOBAL batch in sequences (same for every number of GPUs)")
    p.add_argument("--micro", type=int, default=16, help="sequences per GPU per forward/backward pass (the rest is gradient accumulation)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--schedule", choices=["cosine", "constant_cooldown"], default="cosine")
    p.add_argument("--cooldown-frac", type=float, default=0.2)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--bucket-mb", type=float, default=25)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--pools-dir", default=None, help="train from the 24 topic pools (pools.py build) in the proportions of --weights, instead of --shard-list")
    p.add_argument("--weights", default="natural", help="'natural', 'balanced', or 24 / 7 comma-separated numbers (24 topics / 7 macro-groups); used with --pools-dir")
    p.add_argument("--mixtures-file", default=None, help="swarm.json of mixtures.py make; with --mix-id the weights and the training seed of that mixture are used")
    p.add_argument("--mix-id", type=int, default=None)
    p.add_argument("--val-topics", default=None, help="stratified validation set (pools.py val, built for the same context): path without extension, or a name in --tokens-dir; "
                   "the final evaluation then also gives the loss of every topic")
    p.add_argument("--save-model", action="store_true", help="save the final weights (model.pt) in --out")
    p.add_argument("--eval-tokens", type=int, default=524288)
    p.add_argument("--final-eval-tokens", type=int, default=2097152)
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--no-preload", dest="preload", action="store_false", help="read the shards through memory maps instead of loading them into RAM")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--bench", action="store_true", help="short run for timing: --bench-steps steps, no evaluation")
    p.add_argument("--bench-steps", type=int, default=12)
    p.add_argument("--profile", action="store_true", help="PyTorch profiler (CPU and CUDA) on a few steps of rank 0; writes profile.txt")
    p.add_argument("--profile-from", type=int, default=5)
    p.add_argument("--profile-steps", type=int, default=3)
    # --- performance engineering (course notes 15.5: measure, profile, identify, change ONE thing, validate) ---
    p.add_argument("--bench-warmup", type=int, default=10, help="--bench: steps left out of the statistics (CUDA set-up, autotuning, torch.compile happen here)")
    p.add_argument("--compile", action="store_true", help="torch.compile: fuses the many small kernels (launch overhead, memory traffic)")
    p.add_argument("--fp32", action="store_true", help="no mixed precision: only for the precision comparison")
    p.add_argument("--fused-opt", action="store_true", help="fused AdamW (one kernel for all parameters)")
    p.add_argument("--bucket-view", action="store_true", help="DDP gradient_as_bucket_view=True (gradients are views of the all-reduce buckets)")
    p.add_argument("--static-graph", action="store_true", help="DDP static_graph=True")
    p.add_argument("--sync-probe", action="store_true", help="timing probe, NOT a real run: never all-reduce, so step time with sync minus step time without = communication that is not hidden")
    p.add_argument("--comm-bench", action="store_true", help="time an all-reduce of a gradient-sized buffer alone (the ceiling of the communication cost)")
    p.add_argument("--trace", action="store_true", help="with --profile: also write trace.json (read it with profiling.py gpu-trace)")
    p.add_argument("--peak-tflops", type=float, default=None, help="hardware peak for the MFU; default for a V100: 125 (fp16 tensor cores) or 15.7 (fp32)")
    a = p.parse_args()
    if a.bench:
        a.steps, a.eval_every, a.no_eval = a.bench_steps, 0, True
    if a.no_eval:
        a.eval_every = 0

    # 1. which GPU is this process (torchrun sets RANK, WORLD_SIZE and LOCAL_RANK); the global batch is split over the GPUs,
    # and the slice of each GPU into micro-batches (gradient accumulation)
    rank, world, local = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl")
    if a.batch % world or (a.batch // world) % a.micro:
        sys.exit(f"--batch {a.batch} must be divisible by {world} GPUs, and the slice of {a.batch // world} sequences by --micro {a.micro}")
    per_gpu = a.batch // world
    accum = per_gpu // a.micro
    os.makedirs(a.out, exist_ok=True)

    # 2. model, DDP wrapper, optimizer and mixed precision (fp16 autocast, with loss scaling)
    cfg = dict(vocab=a.vocab, ctx=a.ctx, d=a.d_model, n_layer=a.layers, n_head=a.heads)
    torch.manual_seed(a.seed)                                  # identical initial weights on every GPU
    model = GPT(**cfg).to(device)
    n_params = sum(q.numel() for q in model.parameters())
    net = (DDP(model, device_ids=[local], bucket_cap_mb=a.bucket_mb, gradient_as_bucket_view=a.bucket_view, static_graph=a.static_graph)
           if world > 1 else model)
    fwd = torch.compile(net) if a.compile else net             # no_sync() is taken from net, the forward goes through fwd
    opt = make_optimizer(model, a.lr, a.wd, a.fused_opt)
    amp = not a.fp32
    scaler = torch.amp.GradScaler("cuda", enabled=amp)         # fp16 needs loss scaling (disabled: a no-op) for --fp32
    flops_per_token = count_flops_per_token(model, a.layers, a.d_model, a.ctx)
    peak_tflops = a.peak_tflops or (15.7 if a.fp32 else 125.0)
    if not a.peak_tflops and rank == 0 and "V100" not in torch.cuda.get_device_name(device):
        print(f"WARNING: the MFU is computed with the peak of a V100 ({peak_tflops} TFLOP/s) but this GPU is {torch.cuda.get_device_name(device)}: give --peak-tflops",
              file=sys.stderr, flush=True)

    # 3. the data: either the 24 topic pools in the proportions of a mixture (the mixture runs), or consecutive windows of the token shards
    pool_run = a.pools_dir is not None
    data_seed, mix_info = a.seed, None
    if pool_run:
        from pools import PoolSampler, load_meta, parse_weights
        pmeta = load_meta(a.pools_dir)
        spec = a.weights
        if a.mixtures_file is not None:
            if a.weights != "natural" and rank == 0:
                print("WARNING: --weights is ignored: the weights come from --mixtures-file and --mix-id", file=sys.stderr, flush=True)
            with open(a.mixtures_file) as f:
                mfile = json.load(f)
            known = [m for m in mfile["mixtures"] if m["id"] == a.mix_id]
            if not known:
                sys.exit(f"--mix-id {a.mix_id} is not in {a.mixtures_file}: give the id of one of its mixtures (the first ids: {[m['id'] for m in mfile['mixtures'][:8]]})")
            mix = known[0]
            spec, data_seed, mix_info = ",".join(f"{x:.10f}" for x in mix["w24"]), int(mix["train_seed"]), dict(id=mix["id"], name=mix["name"], kind=mix["kind"])
        w24 = parse_weights(spec, pmeta["tokens"])
        t_pool = time.perf_counter()
        sampler = PoolSampler(a.pools_dir, a.ctx, w24, a.steps * a.batch, data_seed)          # refuses a mixture that would repeat data
        sampler.materialize(rank, world, a.steps, a.batch)                                      # this GPU's sequences of the whole run, in RAM
        if rank == 0:
            print(f"pools: {a.steps * a.batch:,} sequences of {a.ctx} tokens in the proportions of the mixture ({mix_info or spec[:40]}) read in {time.perf_counter() - t_pool:.0f} s", flush=True)
    else:
        paths = read_shard_list(a.tokens_dir, a.shards, a.shard_list)
        stream = TokenStream(paths)
        if a.preload:
            # all shards into RAM (about 40 MB each): random windows of 1 KB from the network file system made the GPU wait for data
            stream.maps = [np.fromfile(q, dtype=np.uint16) for q in paths]
        sampler = SeqSampler(stream, a.ctx, a.seed)
        if a.steps * a.batch > sampler.n_seq:
            sys.exit(f"{a.steps} steps x {a.batch} sequences = {a.steps * a.batch} > {sampler.n_seq} available: use more shards")
    # the validation set: the same fixed sequences for every run
    val_path = os.path.join(a.tokens_dir, a.val_file)
    val_stream = TokenStream([val_path])
    if a.preload:
        val_stream.maps = [np.fromfile(val_path, dtype=np.uint16)]
    ids_mid = val_ids(val_stream, a.ctx, a.eval_tokens, world) if a.eval_every > 0 else None
    ids_fin = val_ids(val_stream, a.ctx, a.final_eval_tokens, world) if not a.no_eval else None

    # 4. header and log (rank 0), the optional benchmark of the all-reduce alone, and the optional profiler
    gpu_name = torch.cuda.get_device_name(local)
    if rank == 0:
        print(f"model: {n_params / 1e6:.2f}M parameters | {world} GPU(s) | global batch {a.batch} x {a.ctx} = {a.batch * a.ctx} tokens "
              f"({per_gpu} per GPU = {accum} x {a.micro}) | {a.steps} steps = {a.steps * a.batch * a.ctx / 1e6:.1f}M tokens\n"
              f"host {socket.gethostname()} | {gpu_name} | torch {torch.__version__} | {'fp32' if a.fp32 else 'fp16 autocast'} | "
              f"compile {a.compile} | fused AdamW {a.fused_opt} | bucket {a.bucket_mb} MB view {a.bucket_view} static {a.static_graph} | sync-probe {a.sync_probe}", flush=True)
        log_f = open(os.path.join(a.out, "log.csv"), "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["step", "lr", "train_loss", "val_loss", "t_data", "t_compute", "t_step", "t_fwd", "t_bwd", "t_opt"])
    comm = None
    if a.comm_bench and world > 1:
        comm = comm_bench(device, n_params * 4, a.bucket_mb)       # the gradients are fp32: 4 bytes per parameter
        if rank == 0:
            print("isolated all-reduce:", json.dumps(comm), flush=True)
    prof = None
    if a.profile and rank == 0:
        from torch.profiler import ProfilerActivity, profile
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])

    # 5. the training loop. One step = learning rate -> data to the GPU -> `accum` micro-batches of forward + backward -> unscale, clip, optimizer step.
    # ph: the wall-clock seconds of the phases; phx: the GPU seconds of forward, backward and optimizer, measured with CUDA events
    ph = {k: [] for k in ("data", "compute", "step")}
    phx = {k: [] for k in ("fwd", "bwd", "opt")}                 # GPU time of the phases, from CUDA events (notes 15.19: events for regions)
    t_eval, prof_done = 0.0, False
    torch.cuda.synchronize()
    wall0 = time.perf_counter()
    for step in range(a.steps):
        lr = lr_at(step, a.steps, a.lr, a.warmup, a.schedule, a.min_lr_ratio, a.cooldown_frac)
        for g in opt.param_groups:
            g["lr"] = lr
        if prof is not None and step == a.profile_from:
            prof.start()
        t0 = time.perf_counter()
        if pool_run:
            xs, ys = sampler.batch_for(step, rank, world)
        else:
            ids = sampler.batch_indices(step, a.batch)
            xs, ys = sampler.get(split_ids(ids, rank, world))
        x_all = torch.from_numpy(np.ascontiguousarray(xs)).to(device, non_blocking=True)
        y_all = torch.from_numpy(np.ascontiguousarray(ys)).to(device, non_blocking=True)
        t1 = time.perf_counter()
        # gradient accumulation: the gradients of the micro-batches add up; DDP all-reduces them only in the last micro-batch
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        marks = []                                               # CUDA events: recording them does not block the CPU
        for k in range(accum):
            xm, ym = x_all[k * a.micro:(k + 1) * a.micro], y_all[k * a.micro:(k + 1) * a.micro]
            last = k == accum - 1
            skip_sync = world == 1 or (last and not a.sync_probe)
            e_a = cuda_event()
            with (contextlib.nullcontext() if skip_sync else net.no_sync()):    # all-reduce only after the last micro-batch
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = fwd(xm, ym) / accum
                e_b = cuda_event()
                scaler.scale(loss).backward()
            e_c = cuda_event()
            marks.append((e_a, e_b, e_c))
            loss_sum += loss.detach()
        # the optimizer phase: undo the loss scale, clip the norm of the gradient, update the weights
        e_o0 = cuda_event()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        scaler.step(opt)
        scaler.update()
        e_o1 = cuda_event()
        torch.cuda.synchronize()                                 # so that the step time is the real time on the GPU
        t2 = time.perf_counter()
        phx["fwd"].append(sum(m[0].elapsed_time(m[1]) for m in marks) / 1000)
        phx["bwd"].append(sum(m[1].elapsed_time(m[2]) for m in marks) / 1000)
        phx["opt"].append(e_o0.elapsed_time(e_o1) / 1000)
        if prof is not None and step == a.profile_from + a.profile_steps - 1:
            prof.stop()
            prof_done = True
        for k, v in zip(ph, (t1 - t0, t2 - t1, t2 - t0)):
            ph[k].append(v)

        # logging, and the evaluation during the run
        train_loss = val_loss = ""
        if (step + 1) % a.log_every == 0 or step == a.steps - 1:
            lv = loss_sum.double().clone()
            if world > 1:
                dist.all_reduce(lv)
                lv /= world
            train_loss = f"{lv.item():.4f}"
        if a.eval_every > 0 and (step + 1) % a.eval_every == 0 and step != a.steps - 1:
            te = time.perf_counter()
            val_loss = f"{evaluate(model, val_stream, ids_mid, a.ctx, rank, world, device, a.micro):.4f}"
            t_eval += time.perf_counter() - te
        if rank == 0:
            log.writerow([step + 1, f"{lr:.3e}", train_loss, val_loss] + [f"{ph[k][-1]:.4f}" for k in ph] + [f"{phx[k][-1]:.4f}" for k in phx])
            if train_loss:
                print(f"step {step + 1:6d}/{a.steps} lr {lr:.2e} loss {train_loss} val {val_loss or '-'} step {ph['step'][-1]:.3f}s", flush=True)
                log_f.flush()

    # 6. the final evaluation: the validation loss, and the loss of every topic if --val-topics is given
    final_val = None
    if not a.no_eval:
        te = time.perf_counter()
        final_val = evaluate(model, val_stream, ids_fin, a.ctx, rank, world, device, a.micro)
        t_eval += time.perf_counter() - te
    topic_loss = None
    if a.val_topics and not a.no_eval:
        te = time.perf_counter()
        topic_loss = topic_validation(a.tokens_dir, a.val_topics, a.ctx, world,
                                      lambda stream, ids: evaluate(model, stream, ids, a.ctx, rank, world, device, a.micro))
        t_eval += time.perf_counter() - te
    # 7. rank 0 summarises the run in summary_n<GPUs>.json: medians of the step time (the first steps are warm-up and left out), tokens per second,
    # TFLOP/s and MFU per GPU, memory and all the options
    wall = time.perf_counter() - wall0
    peak = torch.cuda.max_memory_allocated(device) / 1e9
    if rank == 0:
        skip = min(a.bench_warmup, a.steps // 2) if a.bench else min(3, a.steps // 3)
        med = {k: statistics.median(v[skip:]) for k, v in ph.items()}
        medx = {k: statistics.median(v[skip:]) for k, v in phx.items()}
        q1, q3 = np.percentile(ph["step"][skip:], [25, 75])
        tps = a.batch * a.ctx / med["step"]
        tflops = tps * flops_per_token / world / 1e12            # per GPU
        train_seconds = sum(ph["step"])
        tokens = a.steps * a.batch * a.ctx
        summary = dict(nproc=world, gpus=world, steps=a.steps, global_batch=a.batch, micro=a.micro, accum=accum, ctx=a.ctx, tokens=tokens,
                       params=n_params, lr=a.lr, schedule=a.schedule, wd=a.wd, seed=a.seed, final_val_loss=final_val,
                       final_train_loss=float(train_loss) if train_loss else None, train_seconds=round(train_seconds, 2),
                       eval_seconds=round(t_eval, 2), wall_seconds=round(wall, 2), median_step_seconds=round(med["step"], 4),
                       median_data=round(med["data"], 4), median_compute=round(med["compute"], 4),
                       tokens_per_second_median=round(a.batch * a.ctx / med["step"], 1), tokens_per_second_overall=round(tokens / train_seconds, 1),
                       peak_gpu_memory_gb=round(peak, 2), host=socket.gethostname(), gpu=gpu_name, torch=torch.__version__, precision="fp32" if a.fp32 else "fp16 autocast",
                       bucket_mb=a.bucket_mb, preload=bool(a.preload),
                       step_seconds_iqr=round(float(q3 - q1), 4), step_seconds_min=round(min(ph["step"][skip:]), 4),
                       step_seconds_max=round(max(ph["step"][skip:]), 4), steps_in_statistics=len(ph["step"]) - skip,
                       median_fwd=round(medx["fwd"], 4), median_bwd=round(medx["bwd"], 4), median_opt=round(medx["opt"], 4),
                       flops_per_token=int(flops_per_token), achieved_tflops_per_gpu=round(tflops, 2), peak_tflops=peak_tflops,
                       mfu=round(tflops / peak_tflops, 4), peak_gpu_reserved_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 2),
                       compile=bool(a.compile), fused_opt=bool(a.fused_opt), bucket_view=bool(a.bucket_view),
                       static_graph=bool(a.static_graph), sync_probe=bool(a.sync_probe), comm_isolated=comm,
                       step_times=[round(v, 4) for v in ph["step"]] if a.bench else None,
                       topic_val_loss=topic_loss, topic_val_macro=(float(np.mean(topic_loss)) if topic_loss else None),
                       pools_dir=a.pools_dir, mixture=mix_info, mixture_weights24=([round(float(x), 6) for x in sampler.shares()] if pool_run else None),
                       data_seed=data_seed, layers=a.layers, d_model=a.d_model, heads=a.heads, vocab=a.vocab, warmup=a.warmup, cooldown_frac=a.cooldown_frac)
        if a.save_model:
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(a.out, "model.pt"))
        with open(os.path.join(a.out, f"summary_n{world}.json"), "w") as f:
            json.dump(summary, f, indent=1)
        log_f.close()
        print(json.dumps(summary, indent=1), flush=True)
        if prof is not None and prof_done:
            with open(os.path.join(a.out, "profile.txt"), "w") as f:
                f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
            if a.trace:
                prof.export_chrome_trace(os.path.join(a.out, "trace.json"))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
