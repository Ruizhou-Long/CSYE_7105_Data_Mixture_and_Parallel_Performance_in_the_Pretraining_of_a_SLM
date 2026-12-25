#!/bin/bash
#SBATCH --job-name=cpu_profile
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --constraint=cascadelake
#SBATCH --output=/scratch/long.ru/project/work/04_training/logs/cpu_profile_%j.out

# MEASURE / PROFILE / IDENTIFY for the CPU DDP training (course notes 15.5), all in ONE job so that everything runs on the same node:
#   1. profiling.py cpu-ceiling: the model's matrix products and a memory-streaming test in 1, 2, 4, 8, 16 processes at the same time (no communication)
#   2. a profile of 1 process and of 16 processes (rank 0, a few steps, with phase markers) -> trace.json -> profiling.py cpu-trace
#   3. 3 plain runs of 16 processes (median, IQR, GFLOP/s per core), the isolated all-reduce, and 2 sync probes (never all-reduce):
#      step time with all-reduce minus step time without = communication that is not hidden
# It uses train_cpu.py (the CPU trainer with the profiler markers and probes: --profile --trace, --sync-probe, --comm-bench). The final configuration is used: 16 processes x 1 thread, pinned (the default), global batch 96, bucket 1 MB, fused AdamW.
P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; SRC=${SRC:-${SLURM_SUBMIT_DIR:-$PWD}/src}; TOK=${TOK:-$P/data/tokens_dedup}; R=$T/results/cpu_prof
eval "$(conda shell.bash hook)"
conda activate /courses/CSYE7105.202710/students/long.ru/py2025
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH PYTHONNOUSERSITE=1 PYTHONPATH=$SRC OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $T; mkdir -p $R logs
echo "host $(hostname)"; lscpu | grep -E "Model name|^CPU\(s\)|Socket|NUMA node[0-9]"
python -c "import os; print('cores of this job:', sorted(os.sched_getaffinity(0)))"

echo; echo "===== 1. CEILING: the same work in P processes at the same time, no communication"
python -u $SRC/profiling.py cpu-ceiling --procs 1 2 4 8 16 --out $R/ceiling.json

COMMON="--tokens-dir $TOK --shard-list proxy_cpu_shards.txt --val-file val_random.bin --batch 96 --warmup 2 --lr 1e-3 --schedule cosine --threads 1 --bucket-mb 1 --fused-opt --no-eval --eval-every 0 --log-every 20 --seed 1234"
show() { grep -E 'model:|median_step_seconds|step_seconds_iqr|step_seconds_max|achieved_gflops|mfu_assumed|median_fwd|median_bwd|median_opt|isolated|Error|Traceback'; }

echo; echo "===== 2. PROFILE: 1 process, then 16 processes"
python -u $SRC/train_cpu.py $COMMON --nproc 1 --steps 14 --bench-warmup 3 --profile --trace --profile-from 6 --profile-steps 2 --out $R/n1 2>&1 | show
python -u $SRC/train_cpu.py $COMMON --nproc 16 --steps 40 --bench-warmup 10 --comm-bench --profile --trace --profile-from 20 --profile-steps 3 --out $R/n16 2>&1 | show
echo; echo "===== IDENTIFY"
python $SRC/profiling.py cpu-trace $R/n16/trace.json --baseline $R/n1/trace.json --nproc 16 | tee $R/analysis.txt

echo; echo "===== 3. MEASURE: 3 plain runs and 2 sync probes of 16 processes (40 steps, the first 10 left out)"
for i in 1 2 3; do echo "--- repeat $i"; python -u $SRC/train_cpu.py $COMMON --nproc 16 --steps 40 --bench-warmup 10 --out $R/rep$i 2>&1 | show; done
for i in 1 2; do echo "--- sync probe $i (never all-reduce, NOT a real run)"; python -u $SRC/train_cpu.py $COMMON --nproc 16 --steps 40 --bench-warmup 10 --sync-probe --out $R/probe$i 2>&1 | show; done
R=$R python - <<'PY'
import glob, json, os, statistics as st
R = os.environ["R"]
def med(pat): v = [json.load(open(f))["median_step_seconds"] for f in sorted(glob.glob(f"{R}/{pat}/summary_n16.json"))]; return st.median(v), v
a, va = med("rep*"); b, vb = med("probe*")
n1 = json.load(open(f"{R}/n1/summary_n1.json"))["median_step_seconds"]
print(f"step with all-reduce {a:.4f} s {va} | without {b:.4f} s {vb} | communication that is not hidden {a - b:.4f} s = {(a - b) / a:.1%} of the step")
print(f"1 process: {n1:.3f} s (the profiled steps are in these medians) | speedup {n1 / a:.2f} | efficiency {n1 / a / 16:.3f}")
PY
echo "===== done"
