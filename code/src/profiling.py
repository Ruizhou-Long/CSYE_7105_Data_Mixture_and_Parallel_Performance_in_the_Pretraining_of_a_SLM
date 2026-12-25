#!/usr/bin/env python3
"""
profiling.py -- the IDENTIFY step of the performance-engineering loop (course notes 15.5, 15.13) and the CEILINGS that the measured numbers are compared with.

  python profiling.py gpu-trace ...    the GPU timeline (trace.json of train_gpu.py --bench --profile --trace): GPU busy, idle gaps, kernels per step,
                                       categories, and the diagnosis (memory-bound, launch-bound, input-bound, compute-bound)
  python profiling.py cpu-trace ...    the same for the CPU DDP run (trace.json of train_cpu.py --profile --trace): compute, waiting for all-reduce, replicated work
  python profiling.py gemm ...         the ceiling of this GPU for the matrix products of this model (micro-benchmark)
  python profiling.py cpu-ceiling ...  the ceilings of the CPU cores: matrix product, memory bandwidth, elementwise, with 1 .. N processes at the same time
  python profiling.py sdpa ...         the attention backends of the GPU, timed one by one

Every definition below was moved UNCHANGED from analyze_trace.py, analyze_cpu_trace.py, gemm_ceiling.py, cpu_ceiling.py and sdpa_backends.py
(the move was checked against the original scripts, see the README). The only edits: the five main() functions are *_main and take their --help text from the _DOC_* strings; names that the two
analysers shared got a prefix (GPU_CATEGORIES / CPU_CATEGORIES, gpu_category / cpu_category, gpu_analyze / cpu_analyze, gpu_report / cpu_report, load_trace);
torch is imported inside try/except because the two trace analysers need only json (the other three commands need torch).
"""
import argparse
import contextlib
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:                      # the trace analysers (gpu-trace, cpu-trace) do not need torch
    torch = F = SDPBackend = sdpa_kernel = None


# ----------------------------------------------------------------------------------------------------------
# python profiling.py gpu-trace
# ----------------------------------------------------------------------------------------------------------


GPU_CATEGORIES = [
    ("communication (NCCL)", ["nccl"]),
    ("attention kernels", ["attention", "fmha", "flash", "mem_eff", "efficient_"]),     # BEFORE the GEMMs: fmha_cutlassF_... contains "cutlass"
    ("matrix products (GEMM)", ["gemm", "cutlass", "xmma", "cublas", "splitk", "sm70_", "volta_", "turing_", "ampere_"]),
    ("optimizer, grad clipping, loss scaling", ["multi_tensor", "adam", "foreach", "amp_"]),
    ("layer norm", ["layer_norm", "layernorm"]),
    ("softmax / cross-entropy", ["softmax", "cross_entropy", "nll_loss"]),
    ("reductions", ["reduce", "triton_red", "triton_per"]),
]


GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}


def gpu_category(name, cat):
    """The group of a GPU kernel (matrix products, attention, ...) from its name; copies and memsets have their own groups."""
    if cat == "gpu_memcpy":
        return "memory copies (host/device)"
    if cat == "gpu_memset":
        return "memory set"
    low = name.lower()
    for label, keys in GPU_CATEGORIES:
        if any(k in low for k in keys):
            return label
    return "elementwise and other small kernels"


def merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(merged):
    return sum(e - s for s, e in merged)


def overlap(a, b):
    """Total length of the intersection of two merged interval lists."""
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            tot += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def gpu_analyze(events, steps):
    """Read the GPU events of a trace: the busy time of the compute kernels, the time of the communication (NCCL) and how much of it is hidden
    behind computation, and the time per group of kernels."""
    gpu = [ev for ev in events if ev.get("ph") == "X" and ev.get("cat") in GPU_CATS and "dur" in ev]
    if not gpu:
        raise SystemExit("no GPU events in the trace: was it written with --profile --trace and was the profiled window reached?")
    t0 = min(ev["ts"] for ev in gpu)
    t1 = max(ev["ts"] + ev["dur"] for ev in gpu)
    window = t1 - t0
    comm = [(ev["ts"], ev["ts"] + ev["dur"]) for ev in gpu if "nccl" in ev["name"].lower()]
    comm_list = sorted(comm)
    work = [ev for ev in gpu if "nccl" not in ev["name"].lower()]
    work_iv = merge([(ev["ts"], ev["ts"] + ev["dur"]) for ev in work])
    busy = length(work_iv)
    comm_iv = merge(comm)
    comm_time = length(comm_iv)
    hidden = overlap(comm_iv, work_iv)

    triton = [ev for ev in gpu if ev["name"].lower().startswith("triton_")]       # kernels generated by torch.compile
    by_cat = defaultdict(lambda: [0.0, 0])
    for ev in gpu:
        c = gpu_category(ev["name"], ev["cat"])
        by_cat[c][0] += ev["dur"]
        by_cat[c][1] += 1
    kernels = [ev for ev in work if ev["cat"] == "kernel"]
    durs = sorted(ev["dur"] for ev in kernels)
    short = [d for d in durs if d < 20.0]
    gaps = [work_iv[i + 1][0] - work_iv[i][1] for i in range(len(work_iv) - 1)]
    small_gaps = [g for g in gaps if g < 50.0]
    long_gaps = [g for g in gaps if g >= 1000.0]
    idle = window - busy
    comm_kernels = [(e - s0, (e - s0) - overlap([[s0, e]], work_iv)) for s0, e in comm_list]      # (duration, part not hidden) of every NCCL kernel, in time order
    return dict(comm_kernels=comm_kernels, window=window, busy=busy, idle=idle, comm_time=comm_time, comm_hidden=hidden, by_cat=dict(by_cat), n_kernels=len(kernels),
                median_kernel=durs[len(durs) // 2] if durs else 0.0, short_kernels=len(short), short_time=sum(short),
                gaps=len(gaps), small_gap_time=sum(small_gaps), long_gap_time=sum(long_gaps), long_gaps=len(long_gaps),
                steps=steps, triton_n=len(triton), triton_time=sum(ev["dur"] for ev in triton))


def gpu_report(r, mfu=None):
    steps = r["steps"]
    ms = lambda us: us / 1000 / steps                     # microseconds in the whole window -> milliseconds per profiled step
    busy_frac = r["busy"] / r["window"]
    lines = []
    lines.append(f"profiled window: {r['window'] / 1000:.1f} ms for {steps} step(s) = {ms(r['window']):.1f} ms per step")
    lines.append(f"GPU busy (computation, copies): {busy_frac:.1%}   idle: {r['idle'] / r['window']:.1%} ({ms(r['idle']):.1f} ms per step)")
    lines.append(f"kernels per step: {r['n_kernels'] / steps:.0f}; median duration {r['median_kernel']:.1f} us; "
                 f"shorter than 20 us: {r['short_kernels'] / max(r['n_kernels'], 1):.0%} of the kernels, {r['short_time'] / max(r['busy'], 1):.1%} of the busy time")
    lines.append(f"idle gaps: {r['gaps']} between kernels; gaps < 50 us (launch type) add up to {ms(r['small_gap_time']):.1f} ms per step; "
                 f"{r['long_gaps']} gaps >= 1 ms (input / synchronization type) add up to {ms(r['long_gap_time']):.1f} ms per step")
    lines.append("")
    lines.append(f"{'kind of GPU work':<44}{'ms per step':>12}{'share of busy':>15}{'kernels/step':>14}")
    total_nocomm = sum(v[0] for k, v in r["by_cat"].items() if not k.startswith("communication"))
    for k, (t, n) in sorted(r["by_cat"].items(), key=lambda kv: -kv[1][0]):
        share = "" if k.startswith("communication") else f"{t / total_nocomm:.1%}"
        lines.append(f"{k:<44}{ms(t):>12.2f}{share:>15}{n / steps:>14.0f}")
    if r["triton_n"]:
        lines.append(f"kernels written by torch.compile (triton_*): {r['triton_n'] / steps:.0f} per step, {ms(r['triton_time']):.1f} ms per step "
                     f"= {r['triton_time'] / max(r['busy'], 1):.1%} of the busy time (they are counted in the kinds above by their names)")
    comm = r["comm_time"]
    exposed = comm - r["comm_hidden"]
    lines.append("")
    if comm > 0 and r["comm_kernels"]:
        lines.append("NCCL kernels in time order, duration / not hidden (ms): " + ", ".join(f"{d / 1000:.2f}/{x / 1000:.2f}" for d, x in r["comm_kernels"]) +
                     f"   [{len(r['comm_kernels']) // max(steps, 1)} per step: the one with the large 'not hidden' part is the tail of the backward]")
    if comm > 0:
        lines.append(f"communication: {ms(comm):.2f} ms per step; hidden behind computation {r['comm_hidden'] / comm:.0%}; "
                     f"not hidden {ms(exposed):.2f} ms per step = {exposed / r['window']:.1%} of the step")
    else:
        lines.append("communication: no NCCL kernels in this trace (single GPU, or the profiled window had no all-reduce)")

    # ---- the notes' diagnosis table (15.13), applied with rules of thumb ----
    gemm = (r["by_cat"].get("matrix products (GEMM)", [0, 0])[0] + r["by_cat"].get("attention kernels", [0, 0])[0]) / max(total_nocomm, 1)
    opt = r["by_cat"].get("optimizer, grad clipping, loss scaling", [0, 0])[0] / max(total_nocomm, 1)
    mem_like = sum(r["by_cat"].get(k, [0, 0])[0] for k in ("elementwise and other small kernels", "layer norm", "softmax / cross-entropy", "reductions")) / max(total_nocomm, 1)
    lines.append("")
    lines.append("diagnosis (rules of thumb):")
    if busy_frac < 0.85:
        if r["small_gap_time"] >= r["long_gap_time"]:
            lines.append(f"  - the GPU is idle {1 - busy_frac:.0%} of the time, mostly in short gaps between many small kernels -> LAUNCH-BOUND: "
                         "fuse kernels (torch.compile), CUDA graphs, bigger operations")
        else:
            lines.append(f"  - the GPU is idle {1 - busy_frac:.0%} of the time, mostly in long gaps -> INPUT- or SYNCHRONIZATION-bound: "
                         "look for .item()/.cpu() calls, host-to-device copies, data preparation")
    else:
        lines.append(f"  - the GPU is busy {busy_frac:.0%} of the time: not launch- or input-bound")
        if gemm >= 0.6:
            # the notes (15.13): compute-bound (good) = kernels back to back AND close to the peak FLOP/s; back to back but far below the peak = memory-bound
            if mfu is None:
                lines.append(f"  - matrix products and attention are {gemm:.0%} of the busy time -> dominated by matrix products; whether that is COMPUTE-BOUND (good) in the sense of the "
                             "notes depends on how close the FLOP/s are to the peak: give --tflops (achieved TFLOP/s per GPU from the summary)")
            elif mfu >= 0.6:
                lines.append(f"  - matrix products and attention are {gemm:.0%} of the busy time and the FLOP/s are {mfu:.0%} of the peak -> COMPUTE-BOUND (good): what is left is the precision and the hardware peak")
            else:
                lines.append(f"  - matrix products and attention are {gemm:.0%} of the busy time, but the FLOP/s are only {mfu:.0%} of the peak -> matrix products dominate, yet NOT near the peak: "
                             "the matrices are small and do not fill the tensor cores (notes 15.11); compare with the ceiling of profiling.py gemm. What is left is the kernel efficiency at these sizes, not scheduling")
        else:
            lines.append(f"  - matrix products and attention are only {gemm:.0%} of the busy time, memory-bound kernels (elementwise, layer norm, softmax, reductions) {mem_like:.0%} "
                         "-> MEMORY-BOUND: fuse them (torch.compile), fewer reads and writes")
    if opt > 0.05:
        lines.append(f"  - optimizer, clipping and loss scaling take {opt:.0%} of the busy time -> try the fused AdamW (--fused-opt)")
    if comm > 0:
        if exposed / r["window"] > 0.02:
            lines.append(f"  - communication that is not hidden is {exposed / r['window']:.1%} of the step -> COMMUNICATION-bound: tune the bucket size, overlap")
        else:
            lines.append(f"  - communication that is not hidden is only {exposed / r['window']:.1%} of the step -> not worth tuning")
    return "\n".join(lines)


def gpu_trace_main():
    """Command-line entry of `profiling.py gpu-trace`: reads a PyTorch profiler trace and prints where the GPU time of a step goes and which kind of bound it is (the IDENTIFY step of the loop)."""
    ap = argparse.ArgumentParser(description=_DOC_GPU_TRACE, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--tflops", type=float, default=None, help="achieved TFLOP/s per GPU of this run (achieved_tflops_per_gpu in its summary): lets the diagnosis use the notes' definition of compute-bound")
    ap.add_argument("--peak", type=float, default=125.0, help="peak TFLOP/s of the GPU (V100 fp16 tensor cores)")
    ap.add_argument("--steps", type=int, default=2, help="number of training steps inside the profiled window (--profile-steps); gpu_round.sbatch profiles 2")
    a = ap.parse_args()
    with open(a.trace) as f:
        events = json.load(f)["traceEvents"]
    print(f"trace: {a.trace} | dividing by {a.steps} profiled step(s)")
    print(gpu_report(gpu_analyze(events, a.steps), None if a.tflops is None else a.tflops / a.peak))


# ----------------------------------------------------------------------------------------------------------
# python profiling.py cpu-trace
# ----------------------------------------------------------------------------------------------------------


CPU_CATEGORIES = [                                       # first match wins; names compared in lower case
    ("communication / waiting (c10d, gloo, reducer)", ["c10d", "allreduce", "all_reduce", "gloo", "reducer", "record_param_comms", "work::wait", "wait"]),
    ("attention", ["scaled_dot_product", "flash_attention", "attention"]),
    ("matrix products", ["aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm", "aten::matmul", "aten::linear", "mkldnn", "onednn", "aten::dot"]),
    ("softmax / cross-entropy", ["softmax", "nll_loss", "cross_entropy"]),
    ("layer norm", ["layer_norm"]),
    ("embedding / indexing", ["embedding", "index", "gather", "scatter", "take"]),
    ("optimizer, grad clipping", ["adam", "foreach", "linalg_vector_norm", "clip_grad", "_fused"]),
    ("reductions", ["aten::sum", "aten::mean", "aten::var", "aten::norm", "aten::max", "aten::amax", "aten::min"]),
    ("copies / allocation", ["copy_", "contiguous", "clone", "aten::to", "_to_copy", "aten::cat", "aten::stack", "zero_", "fill_", "aten::empty", "aten::zeros", "aten::resize"]),
    ("element-wise", ["aten::add", "aten::mul", "aten::div", "aten::sub", "gelu", "tanh", "relu", "aten::neg", "aten::pow", "aten::sqrt", "aten::exp", "aten::where",
                      "aten::masked", "aten::rsqrt", "aten::sigmoid", "aten::erf", "aten::lerp", "aten::addcmul", "aten::addcdiv", "aten::mul_", "aten::add_"]),
]


REPLICATED = {"optimizer, grad clipping"}            # done in full by every process: not divided by the number of processes


def cpu_category(name):
    low = name.lower()
    for label, keys in CPU_CATEGORIES:
        if any(k in low for k in keys):
            return label
    return "other operators (autograd wrappers, views)"


def load_trace(path):
    with open(path) as f:
        ev = [e for e in json.load(f)["traceEvents"] if e.get("ph") == "X" and "dur" in e]
    phases = [e for e in ev if e["name"].startswith("phase:")]
    if not phases:
        raise SystemExit(f"{path}: no phase:* markers: was it written by train_cpu.py --profile --trace?")
    return ev, phases


def self_times(ops):
    """Self time of every operator = its duration minus the durations of the operators directly inside it (per thread)."""
    by_tid = defaultdict(list)
    for e in ops:
        by_tid[e["tid"]].append(e)
    out = []
    for tid, evs in by_tid.items():
        evs.sort(key=lambda e: (e["ts"], -e["dur"]))
        selfs = [e["dur"] for e in evs]
        stack = []
        for i, e in enumerate(evs):
            while stack and evs[stack[-1]]["ts"] + evs[stack[-1]]["dur"] <= e["ts"]:
                stack.pop()
            if stack:
                selfs[stack[-1]] -= e["dur"]
            stack.append(i)
        out += [(e, max(s, 0.0)) for e, s in zip(evs, selfs)]
    return out


def cpu_analyze(path):
    """Read the CPU trace of rank 0: the time of each phase (data, forward, backward, optimizer) and of each group of operators, from the own time
    of the operators."""
    ev, phases = load_trace(path)
    main_tid = max({e["tid"] for e in phases}, key=lambda t: sum(1 for e in phases if e["tid"] == t))
    steps = sum(1 for e in phases if e["name"] == "phase:optimizer" and e["tid"] == main_tid)
    t0 = min(e["ts"] for e in phases if e["tid"] == main_tid)
    t1 = max(e["ts"] + e["dur"] for e in phases if e["tid"] == main_tid)
    ops = [e for e in ev if e.get("cat") == "cpu_op" and e["ts"] >= t0 and e["ts"] + e["dur"] <= t1 + 1.0]
    ph = defaultdict(float)
    for e in phases:
        if e["tid"] == main_tid:
            ph[e["name"][6:]] += e["dur"]
    by_cat, by_name, n_ops = defaultdict(float), defaultdict(float), 0
    phase_ops = defaultdict(float)                                   # time of operators on the main thread inside each phase
    for e, s in self_times(ops):
        by_cat[cpu_category(e["name"])] += s
        by_name[e["name"]] += s
        n_ops += 1
        if e["tid"] == main_tid:
            for p in phases:
                if p["tid"] == main_tid and p["ts"] <= e["ts"] and e["ts"] + e["dur"] <= p["ts"] + p["dur"] + 1.0:
                    phase_ops[p["name"][6:]] += s
                    break
    return dict(steps=steps, window=t1 - t0, phases=dict(ph), by_cat=dict(by_cat), by_name=dict(by_name), n_ops=n_ops, phase_ops=dict(phase_ops), main_tid=main_tid,
                threads=len({e["tid"] for e in ops}))


def cpu_report(a, base=None, nproc=1):
    s = a["steps"]
    ms = lambda us: us / 1000 / s
    L = [f"{s} profiled step(s); window {ms(a['window']):.1f} ms per step; {a['n_ops']} operator events on {a['threads']} thread(s) (main thread = rank 0's training loop)", ""]
    L.append(f"{'phase':<12}{'wall ms':>10}{'in operators':>14}{'NOT in any operator':>21}   (the rest is waiting: for the other processes' all-reduce, or overhead)")
    for p in ("forward", "backward", "optimizer"):
        w, o = a["phases"].get(p, 0), a["phase_ops"].get(p, 0)
        L.append(f"{p:<12}{ms(w):>10.1f}{ms(o):>14.1f}{ms(max(w - o, 0)):>14.1f} ms = {max(w - o, 0) / max(w, 1):>4.0%}")
    L.append("")
    head = f"{'kind of work (self time of the operators)':<48}{'ms per step':>12}{'share':>8}"
    if base:
        head += f"{'1 process':>11}{'ideal':>9}{'x ideal':>9}"
    L.append(head)
    tot = sum(a["by_cat"].values())
    cats = sorted(set(a["by_cat"]) | (set(base["by_cat"]) if base else set()), key=lambda k: -a["by_cat"].get(k, 0))
    infl = {}
    for k in cats:
        row = f"{k:<48}{ms(a['by_cat'].get(k, 0)):>12.2f}{a['by_cat'].get(k, 0) / max(tot, 1):>8.1%}"
        if base:
            b1 = base["by_cat"].get(k, 0) / base["steps"] / 1000
            ideal = b1 if k in REPLICATED else b1 / nproc
            actual = ms(a["by_cat"].get(k, 0))
            infl[k] = actual / ideal if ideal > 0.05 else float("nan")
            row += f"{b1:>11.2f}{ideal:>9.2f}{(f'{infl[k]:.2f}' if ideal > 0.05 else '-'):>9}"
        L.append(row)
    L += ["", "the 12 operators with the most self time:"]
    for name, t in sorted(a["by_name"].items(), key=lambda kv: -kv[1])[:12]:
        L.append(f"   {name[:62]:<64}{ms(t):>9.2f} ms  ({cpu_category(name)})")
    # ---- diagnosis (rules of thumb) ----
    comm = a["by_cat"].get("communication / waiting (c10d, gloo, reducer)", 0)
    wait_bwd = max(a["phases"].get("backward", 0) - a["phase_ops"].get("backward", 0), 0)
    L += ["", "diagnosis (rules of thumb):"]
    step = a["phases"].get("forward", 0) + a["phases"].get("backward", 0) + a["phases"].get("optimizer", 0)
    waiting = (comm + wait_bwd) / max(step, 1)
    L.append(f"  - rank 0 is waiting or in communication calls for about {waiting:.0%} of the step "
             f"({'a large share: communication / synchronization-bound' if waiting > 0.10 else 'a small share' if waiting < 0.03 else 'a moderate share'})")
    if base:
        compute = [k for k in cats if k not in REPLICATED and not k.startswith("communication") and not k.startswith("other") and infl.get(k, float("nan")) == infl.get(k, float("nan"))]
        big = [(k, infl[k]) for k in compute if infl[k] > 1.2]
        if big:
            L.append("  - these kinds of work take much MORE time per process than the ideal although they contain no communication: " +
                     ", ".join(f"{k} x{v:.2f}" for k, v in big) + " -> the cores slow each other down (shared memory bandwidth, caches): MEMORY-BOUND")
        else:
            L.append("  - the work inside the processes takes about the ideal time (all within x1.2): the loss is not in the computation itself")
    opt = a["phases"].get("optimizer", 0) / max(step, 1)
    L.append(f"  - the optimizer phase is {opt:.0%} of the step" + (" (replicated in every process: a serial part, Amdahl)" if nproc > 1 else ""))
    return "\n".join(L)


def cpu_trace_main():
    ap = argparse.ArgumentParser(description=_DOC_CPU_TRACE, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--baseline", default=None, help="trace.json of the same model with ONE process")
    ap.add_argument("--nproc", type=int, default=1, help="processes of the main trace")
    a = ap.parse_args()
    base = cpu_analyze(a.baseline) if a.baseline else None
    print(f"trace: {a.trace} | processes {a.nproc}" + (f" | baseline {a.baseline}" if base else ""))
    print(cpu_report(cpu_analyze(a.trace), base, a.nproc))


# ----------------------------------------------------------------------------------------------------------
# python profiling.py gemm: the ceiling of the GPU for this model's matrix products
# ----------------------------------------------------------------------------------------------------------


def seconds(fn, warm=5, reps=30):
    """Time of one call of fn in seconds on the GPU, measured with CUDA events: warm-up calls, then the mean of reps calls."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / 1000 / reps


def gemm_main():
    ap = argparse.ArgumentParser(description=_DOC_GEMM, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--vocab", type=int, default=50304)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--peak", type=float, default=125.0, help="TFLOP/s of the fp16 tensor cores (V100 SXM2)")
    ap.add_argument("--out", default=None, help="write the numbers as json")
    a = ap.parse_args()
    if torch is None:
        sys.exit("profiling.py gemm needs PyTorch (and a GPU)")
    dev, half = "cuda", torch.float16
    M = a.micro * a.ctx                                            # rows of every matrix product: tokens of one micro-batch
    print(f"{torch.cuda.get_device_name(0)} | M = {a.micro} x {a.ctx} = {M} tokens per micro-step | peak {a.peak} TFLOP/s")
    linears = [("qkv", a.d, 3 * a.d, a.layers), ("attn_out", a.d, a.d, a.layers), ("fc", a.d, 4 * a.d, a.layers),
               ("fc_out", 4 * a.d, a.d, a.layers), ("output layer", a.d, a.vocab, 1)]
    tot_flops = tot_time = 0.0
    rows = []
    print(f"\n{'matrix product':<14}{'shape (M,K)x(K,N)':<26}{'forward':>10}{'dX':>10}{'dW':>10}   TFLOP/s each, and % of the peak for the mean")
    for name, K, N, count in linears:
        x = torch.randn(M, K, device=dev, dtype=half)
        w = torch.randn(K, N, device=dev, dtype=half)
        dy = torch.randn(M, N, device=dev, dtype=half)
        t = [seconds(lambda: x @ w), seconds(lambda: dy @ w.t()), seconds(lambda: x.t() @ dy)]      # forward, gradient of the input, gradient of the weight
        fl = 2.0 * M * K * N
        tf = [fl / s / 1e12 for s in t]
        mean = 3 * fl / sum(t) / 1e12
        print(f"{name:<14}{f'({M},{K})x({K},{N})':<26}{tf[0]:>10.1f}{tf[1]:>10.1f}{tf[2]:>10.1f}   mean {mean:.1f} = {mean / a.peak:.0%}")
        tot_flops += 3 * fl * count
        tot_time += sum(t) * count
        rows.append(dict(name=name, M=M, K=K, N=N, count=count, tflops=[round(v, 1) for v in tf], mean_tflops=round(mean, 1)))
    # attention: forward + backward of the PyTorch kernel for one layer (convention of the MFU: 12 x batch x context^2 x width FLOPs per layer)
    hd = a.d // a.heads
    q = torch.randn(a.micro, a.heads, a.ctx, hd, device=dev, dtype=half, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    g = torch.randn_like(q)

    def attn():
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.autograd.grad(out, (q, k, v), g)

    t_att = seconds(attn)
    fl_att = 12.0 * a.micro * a.ctx * a.ctx * a.d
    print(f"{'attention':<14}{f'{a.micro} x {a.heads} heads x {a.ctx} x {hd}':<26}{'forward + backward':>30}   {fl_att / t_att / 1e12:.1f} TFLOP/s = {fl_att / t_att / 1e12 / a.peak:.0%}  "
          "(causal masking halves the real work, the convention counts it all)")
    tot_flops += fl_att * a.layers
    tot_time += t_att * a.layers
    ceiling = tot_flops / tot_time / 1e12
    print(f"\nCEILING: all matrix products and attention of a micro-step: {tot_flops / 1e12:.2f} TFLOP in {tot_time * 1000:.1f} ms = {ceiling:.1f} TFLOP/s = "
          f"{ceiling / a.peak:.0%} of the peak.\nIf everything else (elementwise, layer norm, softmax/loss, optimizer, gaps) cost nothing, the MFU of this model could not exceed {ceiling / a.peak:.0%}.")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(gpu=torch.cuda.get_device_name(0), micro_tokens=M, peak_tflops=a.peak, linears=rows, attention_tflops=round(fl_att / t_att / 1e12, 1),
                           ceiling_tflops=round(ceiling, 1), ceiling_mfu=round(ceiling / a.peak, 4)), f, indent=1)


# ----------------------------------------------------------------------------------------------------------
# python profiling.py cpu-ceiling: the ceilings of the CPU cores
# ----------------------------------------------------------------------------------------------------------


def make_ops(backend):
    if backend == "torch":
        import torch
        torch.set_num_threads(1)
        return (lambda *s: torch.randn(*s), lambda a, b: a @ b, lambda a: a.t(), lambda n: torch.zeros(n),
                lambda a, b, c: torch.add(b, c, alpha=2.0, out=a))
    return (lambda *s: np.random.rand(*s).astype(np.float32), lambda a, b: a @ b, lambda a: a.T, lambda n: np.zeros(n, np.float32),
            lambda a, b, c: np.add(b, 2.0 * c, out=a))


def worker(rank, P, cfg, barrier, q):
    """One process of the matrix-product ceiling: pinned to its own core, it runs the matrix products of one training step in a loop and reports
    GFLOP/s. All processes run at the same time, so their interference is included."""
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) >= P:
        os.sched_setaffinity(0, {cpus[rank]})
    rnd, mm, tr, zeros, triad = make_ops(cfg["backend"])
    d, L, V = cfg["d"], cfg["layers"], cfg["vocab"]
    shapes = [(d, 3 * d, L), (d, d, L), (d, 4 * d, L), (4 * d, d, L), (d, V, 1)]          # (K, N, how many): qkv, attention out, fc, fc out, output layer
    res = {}
    for mode, M in (("fixed", cfg["fixed_rows"]), ("training", cfg["global_batch"] // P * cfg["ctx"])):
        mats = [(rnd(M, K), rnd(K, N), rnd(M, N), cnt, 2.0 * M * K * N) for K, N, cnt in shapes]
        def one_iteration():
            for x, w, dy, cnt, fl in mats:
                for _ in range(cnt if cfg["layers_repeat"] else 1):
                    mm(x, w); mm(dy, tr(w)); mm(tr(x), dy)                                 # forward, gradient of the input, gradient of the weight
        flops_iter = sum(3 * fl * (cnt if cfg["layers_repeat"] else 1) for x, w, dy, cnt, fl in mats)
        one_iteration()                                                                 # warm-up
        barrier.wait()
        t0, it = time.perf_counter(), 0
        while it < 2 or time.perf_counter() - t0 < cfg["seconds"]:
            one_iteration(); it += 1
        res[f"gemm_{mode}_gflops"] = flops_iter * it / (time.perf_counter() - t0) / 1e9
    n = cfg["triad_floats"]
    a, b, c = zeros(n), rnd(n) if cfg["backend"] == "numpy" else rnd(n), rnd(n)
    triad(a, b, c)
    barrier.wait()
    t0, it = time.perf_counter(), 0
    while it < 3 or time.perf_counter() - t0 < cfg["seconds"]:
        triad(a, b, c); it += 1
    res["triad_gbs"] = 3 * 4 * n * it / (time.perf_counter() - t0) / 1e9               # reads b and c, writes a
    q.put((rank, res))


def run(P, cfg):
    ctx = mp.get_context("spawn")
    barrier, q = ctx.Barrier(P), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, P, cfg, barrier, q)) for r in range(P)]
    [p.start() for p in procs]
    out = [q.get() for _ in range(P)]
    [p.join() for p in procs]
    return {k: [r[k] for _, r in sorted(out)] for k in out[0][1]}


def cpu_ceiling_main():
    """Command-line entry of `profiling.py cpu-ceiling`: the speed that the CPU reaches with the kernels of the model alone, for 1 to 16 processes (see _DOC_CPU_CEILING)."""
    ap = argparse.ArgumentParser(description=_DOC_CPU_CEILING, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--backend", choices=["torch", "numpy"], default="torch")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--vocab", type=int, default=50304)
    ap.add_argument("--global-batch", type=int, default=96)
    ap.add_argument("--fixed-rows", type=int, default=768)
    ap.add_argument("--triad-floats", type=int, default=8_000_000, help="floats per array (32 MB each: much more than the caches)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = dict(backend=a.backend, seconds=a.seconds, d=a.d, layers=a.layers, ctx=a.ctx, vocab=a.vocab, global_batch=a.global_batch, fixed_rows=a.fixed_rows,
               triad_floats=a.triad_floats, layers_repeat=True)
    print(f"cores available: {len(os.sched_getaffinity(0))} | backend {a.backend} | one thread per process, each process on its own core")
    print(f"{'P':>3}  {'GEMM fixed rows':>26}  {'GEMM training rows':>26}  {'triad GB/s per process':>26}")
    print(f"{'':>3}  {'GFLOP/s per process (min)':>26}  {'GFLOP/s per process (min)':>26}  {'(total over processes)':>26}")
    allres, first = {}, {}
    for P in a.procs:
        r = run(P, cfg)
        allres[P] = r
        m = lambda k: (float(np.mean(r[k])), float(np.min(r[k])))
        gf, gt, tb = m("gemm_fixed_gflops"), m("gemm_training_gflops"), m("triad_gbs")
        first.setdefault("gf", gf[0]); first.setdefault("gt", gt[0]); first.setdefault("tb", tb[0])
        print(f"{P:>3}  {gf[0]:>14.1f} ({gf[1]:>6.1f}) {gf[0] / first['gf']:>4.0%}  {gt[0]:>14.1f} ({gt[1]:>6.1f}) {gt[0] / first['gt']:>4.0%}  {tb[0]:>10.2f} (total {tb[0] * P:>6.1f}) {tb[0] / first['tb']:>4.0%}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(allres, f, indent=1)


# ----------------------------------------------------------------------------------------------------------
# python profiling.py sdpa: the attention backends of the GPU
# ----------------------------------------------------------------------------------------------------------


def ms(fn, warm=5, reps=30):
    """Time of one call of fn in milliseconds on the GPU, measured with CUDA events: warm-up calls, then the mean of reps calls."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def sdpa_main():
    """Command sdpa: time attention (forward + backward) with every backend of PyTorch (math, efficient, flash, cuDNN) for the shapes of the
    models, and compare with an fp32 reference."""
    if torch is None:
        sys.exit("profiling.py sdpa needs PyTorch (and a GPU)")
    print(torch.cuda.get_device_name(0), "| torch", torch.__version__)
    backends = [("auto (the training now)", None), ("math", SDPBackend.MATH), ("efficient", SDPBackend.EFFICIENT_ATTENTION), ("flash", SDPBackend.FLASH_ATTENTION)]
    if hasattr(SDPBackend, "CUDNN_ATTENTION"):
        backends.append(("cudnn", SDPBackend.CUDNN_ATTENTION))
    for heads, micros in ((8, (16, 32, 64)), (12, (32, 64))):
        T, hd = 512, 64
        d = heads * hd
        for B in micros:
            q = torch.randn(B, heads, T, hd, device="cuda", dtype=torch.float16, requires_grad=True)
            k, v = torch.randn_like(q, requires_grad=True), torch.randn_like(q, requires_grad=True)
            g = torch.randn_like(q)
            with sdpa_kernel(SDPBackend.MATH):
                ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
            flops = 12.0 * B * T * T * d                              # forward + backward, the convention of the MFU (counts the masked half too)
            print(f"\n{heads} heads (width {d}), micro-batch {B}: {B} x {heads} x {T} x {hd}, forward + backward")
            print(f"   {'backend':<26}{'ms':>9}{'TFLOP/s':>10}{'% of 125':>10}{'max |difference| to fp32':>26}")
            for name, be in backends:
                def run():
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    torch.autograd.grad(out, (q, k, v), g)
                try:
                    with (contextlib.nullcontext() if be is None else sdpa_kernel(be)):        # None = PyTorch's own choice, as in the training
                        t = ms(run)
                        err = (F.scaled_dot_product_attention(q, k, v, is_causal=True).float() - ref).abs().max().item()
                    print(f"   {name:<26}{t:>9.2f}{flops / t / 1e9:>10.1f}{flops / t / 1e9 / 125:>10.0%}{err:>26.4f}")
                except Exception as e:
                    print(f"   {name:<26}  not available here: {str(e).splitlines()[0][:80]}")


# ----------------------------------------------------------------------------------------------------------
# the help texts
# ----------------------------------------------------------------------------------------------------------


_DOC_GPU_TRACE = """
profiling.py gpu-trace -- the IDENTIFY step of the performance-engineering loop (course notes 15.5 and 15.13).

Reads trace.json written by  train_gpu.py --bench --profile --trace  and answers, from the GPU timeline:
  * how much of the time is the GPU busy, and how are the idle gaps distributed   (input / launch / synchronization problems)
  * which kinds of kernels use the time                                          (compute-bound or memory-bound)
  * how long is the communication (NCCL) and how much of it is hidden behind computation
and prints the bottleneck class with the fix that the notes' table suggests. The thresholds are rules of thumb, not laws.

  python profiling.py gpu-trace results/gpu_prof1/trace.json --steps 2
"""


_DOC_CPU_TRACE = """
profiling.py cpu-trace -- the IDENTIFY step of the performance-engineering loop (course notes 15.5, 15.13) for the CPU DDP training.

Reads trace.json written by  train_cpu.py --profile --trace  (rank 0, a few steps) and answers:
  * how long is each phase (forward, backward, optimizer) and what is inside it: matrix products, attention, softmax and loss, layer norm,
    element-wise work, copies, reductions, optimizer, communication
  * how much of the backward phase is NOT any operator (rank 0 is waiting: for the all-reduce of the other processes, or it is overhead)
With --baseline (the trace of the SAME model with ONE process) it compares, category by category, what 16 processes need with the ideal
(the single-process time divided by the number of processes; the optimizer is replicated in every process, so its ideal is NOT divided):
a category whose time per process is much more than ideal got slower for a reason that is not communication (shared memory bandwidth, caches).

  python profiling.py cpu-trace results/cpu_prof16/trace.json --baseline results/cpu_prof1/trace.json --nproc 16
"""


_DOC_GEMM = """
profiling.py gemm -- the CEILING for this model on this GPU (course notes 15.22: a micro-benchmark gives the ceiling, the end-to-end run
tells where you are, the gap is the next bottleneck).

The hardware 'peak' (125 TFLOP/s for the fp16 tensor cores of a V100) cannot be reached by real matrix products of these sizes. This script
times, alone on the GPU, exactly the matrix products of one training micro-step (forward, and the two backward products of every linear layer,
and the attention) and reports
  * TFLOP/s of each of them                                       (how close the individual kernels get to the peak)
  * the CEILING of the model's MFU: if everything else (elementwise, layer norm, loss, optimizer) were free, the MFU could not exceed this.
Compare the ceiling with the MFU of the real training step (train_gpu.py prints mfu): the difference is what fusion and the like can still win.

  python profiling.py gemm                   # the default model of train_gpu.py (8 layers, width 512, micro-batch 16, context 512)
"""


_DOC_CPU_CEILING = """
profiling.py cpu-ceiling -- is the per-core slowdown with many processes a MEMORY-BANDWIDTH / CACHE problem? No communication is involved here.

P processes (1, 2, 4, 8, 16), each pinned to its own core and using ONE thread, run at the same time
  (a) the matrix products of one training step of the model (forward and the two backward products of every linear layer, float32), and
  (b) a streaming "triad"  a = b + 2c  on arrays much bigger than the caches (a pure memory-bandwidth test)
and report GFLOP/s / GB/s PER PROCESS. If the matrix products of a process get slower when more processes run next to it, although they exchange
nothing, the cores share a bottleneck (memory bandwidth, last-level cache): that is the cost that no bucket size or batch size can remove.
Two sizes of the matrix products: FIXED rows (what one process of the 16-process run computes: 6 sequences x 128 = 768 rows, the same for every P) and
TRAINING rows (global batch 96 shared by P processes, as in the real runs: the work per process shrinks with P).

  python profiling.py cpu-ceiling --procs 1 2 4 8 16        (run it inside a 16-core job; torch is used unless --backend numpy)
"""


COMMANDS = {"gpu-trace": gpu_trace_main, "cpu-trace": cpu_trace_main, "gemm": gemm_main, "cpu-ceiling": cpu_ceiling_main, "sdpa": sdpa_main}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python profiling.py {gpu-trace|cpu-trace|gemm|cpu-ceiling|sdpa} [options]   (python profiling.py <command> --help)")
        sys.exit(2)
    COMMANDS[sys.argv.pop(1)]()
