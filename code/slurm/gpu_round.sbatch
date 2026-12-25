#!/bin/bash
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=/scratch/long.ru/project/work/04_training/logs/gpu_round_%x_%j.out

# ONE ROUND of the performance-engineering loop (course notes 15.5): MEASURE, PROFILE, IDENTIFY, (the change is the ONE option switched on), VALIDATE.
# Every round runs the same protocol, so the rounds can be compared; only the option(s) given as VAR=1 on the submit line differ.
#   MEASURE  3 separate runs of 70 steps, the first 10 are warm-up; median step time, IQR, GPU time of forward/backward/optimizer, TFLOP/s, MFU, memory
#   PROFILE  20 steps with the PyTorch profiler on steps 12-13 (rank 0) -> trace.json
#   IDENTIFY profiling.py gpu-trace: busy fraction, idle gaps, kinds of kernels, communication hidden or not, and the bottleneck class
#   2 GPUs   also: all-reduce alone (ceiling) and the sync probe (step time without any all-reduce) = communication that is not hidden
#   VALIDATE 40 real steps with the same seed: the loss must not change when only the speed is changed
# ---- the submitter: not inside a Slurm job -> bash slurm/gpu_round.sbatch submit NAME G [VAR=1 ...]
#   bash slurm/gpu_round.sbatch submit r0_base 1                 round 0: the baseline on 1 GPU      (partition gpu: 1 GPU per job, 4 jobs at a time)
#   bash slurm/gpu_round.sbatch submit r0_base 2                 round 0: the baseline on 2 GPUs     (partition gpu-short: 2 GPUs per job, at most 2 h)
#   bash slurm/gpu_round.sbatch submit r1_compile 1 COMPILE=1    a later round: ONE switch (FUSED, COMPILE, FP32, BVIEW, STATIC, MICRO=32, BUCKET=5, ...)
# ONNODE=d1020 runs the job on that node only (so that rounds are compared on the same hardware). DRY=1 only prints the command.
if [ -z "${SLURM_JOB_ID:-}" ] && [ "${1:-}" = submit ]; then
  P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; mkdir -p $T/logs $T/results
  SELF=${SELF:-${SLURM_SUBMIT_DIR:-$PWD}/slurm/gpu_round.sbatch}
  NAME=$2; G=$3; shift 3
  EXPORT="ALL,NAME=$NAME,G=$G"; for kv in "$@"; do EXPORT="$EXPORT,$kv"; done
  if [ "$G" = 1 ]; then PART="--partition=gpu --time=00:40:00"; else PART="--partition=gpu-short --time=01:00:00"; fi
  NODEOPT=""; [ -n "${ONNODE:-}" ] && NODEOPT="--nodelist=$ONNODE"
  C="sbatch $PART $NODEOPT --job-name=$NAME --gres=gpu:v100-sxm2:$G --export=$EXPORT $SELF"
  echo "$C"; [ "${DRY:-0}" = 1 ] || eval "$C"
  exit 0
fi
P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; SRC=${SRC:-${SLURM_SUBMIT_DIR:-$PWD}/src}; TOK=${TOK:-$P/data/tokens_dedup}
: ${G:?G is not set: submit with:  bash slurm/gpu_round.sbatch submit NAME G [VAR=1 ...]}; : ${NAME:?NAME is not set}
eval "$(conda shell.bash hook)"
conda activate /courses/CSYE7105.202710/students/long.ru/py2025
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH PYTHONNOUSERSITE=1 PYTHONPATH=$SRC OMP_NUM_THREADS=4 T NAME
cd $T; mkdir -p results logs

OPTS=""                                                   # the switches of this round
[ "${FUSED:-0}"   = 1 ] && OPTS="$OPTS --fused-opt"
[ "${COMPILE:-0}" = 1 ] && OPTS="$OPTS --compile"
[ "${FP32:-0}"    = 1 ] && OPTS="$OPTS --fp32"
[ "${BVIEW:-0}"   = 1 ] && OPTS="$OPTS --bucket-view"
[ "${STATIC:-0}"  = 1 ] && OPTS="$OPTS --static-graph"
OPTS="$OPTS --micro ${MICRO:-16} --bucket-mb ${BUCKET:-25}"
[ -n "${LAYERS:-}" ] && OPTS="$OPTS --layers $LAYERS"        # another model shape (default 8 layers, width 512, 8 heads = 51M parameters)
[ -n "${DMODEL:-}" ] && OPTS="$OPTS --d-model $DMODEL"
[ -n "${HEADS:-}" ]  && OPTS="$OPTS --heads $HEADS"
echo "round $NAME | $G GPU(s) | switches:$OPTS"
echo "host $(hostname)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ "$G" -gt 1 ] && { echo "interconnect (NV# = NVLink):"; nvidia-smi topo -m | head -6; }
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,clocks.sm,temperature.gpu,power.draw,memory.used --format=csv -l 1 > $T/results/smi_${NAME}_${SLURM_JOB_ID}.csv &
SMI=$!

head -2 $TOK/proxy_gpu_shards.txt > $T/gpu_bench_shards.txt     # two shards are enough for 70 steps
BASE="--tokens-dir $TOK --shard-list $T/gpu_bench_shards.txt --val-file val_random.bin --batch 128 --ctx 512 --seed 1234 $OPTS"
BENCH="$BASE --bench --bench-steps 70 --bench-warmup 10"
SHOW='model:|median_step|step_seconds|tokens_per_second_median|achieved_tflops|mfu|median_fwd|median_bwd|median_opt|peak_gpu|isolated|Error|Traceback|out of memory'
launch() {      # launch <output folder name> <the rest of the arguments>
  local out=$1; shift
  if [ "$G" = 1 ]; then python $SRC/train_gpu.py "$@" --out $T/results/$out 2>&1
  else torchrun --standalone --nproc_per_node=$G $SRC/train_gpu.py "$@" --out $T/results/$out 2>&1; fi
}

echo; echo "===== MEASURE: 3 separate runs (the spread between them is the run-to-run noise; a change smaller than that means nothing)"
for i in 1 2 3; do
  echo "--- repeat $i"
  X=""; [ "$G" -gt 1 ] && [ "$i" = 1 ] && X="--comm-bench"
  launch ${NAME}_rep$i $BENCH $X | grep -E "$SHOW"
done

if [ "$G" -gt 1 ]; then
  echo; echo "===== SYNC PROBE (never all-reduce, NOT a real run): the gap to the step time above is the communication that is not hidden"
  for i in 1 2; do echo "--- probe $i"; launch ${NAME}_probe$i $BENCH --sync-probe | grep -E "$SHOW"; done
  python - <<'PY'
import glob, json, os, statistics as st
T, N = os.environ["T"], os.environ["NAME"]
def med(prefix):
    v = [json.load(open(f))["median_step_seconds"] for f in sorted(glob.glob(f"{T}/results/{N}_{prefix}*/summary_n*.json"))]
    return st.median(v), v
a, va = med("rep"); b, vb = med("probe")
print(f"step with all-reduce {a:.4f} s {va} | without {b:.4f} s {vb} | communication not hidden {a - b:.4f} s = {(a - b) / a:.1%} of the step")
PY
fi

echo; echo "===== PROFILE (20 steps, profiled: steps 12-13) and IDENTIFY"
launch ${NAME}_prof $BASE --bench --bench-steps 20 --bench-warmup 10 --profile --profile-from 12 --profile-steps 2 --trace | grep -E "model:|Error|Traceback|out of memory"
python $SRC/profiling.py gpu-trace $T/results/${NAME}_prof/trace.json --steps 2 | tee $T/results/${NAME}_prof/analysis.txt

echo; echo "===== VALIDATE: 40 real steps, same seed (compare the last loss between rounds; fp16 and fusion change it in the 3rd decimal at most)"
launch ${NAME}_check $BASE --steps 40 --warmup 10 --log-every 10 --no-eval | grep -E "^step|Error|Traceback"
kill $SMI 2>/dev/null
echo "===== done"
