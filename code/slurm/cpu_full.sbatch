#!/bin/bash
#SBATCH --job-name=cpu_full
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:15:00
#SBATCH --constraint=cascadelake
#SBATCH --output=/scratch/long.ru/project/work/04_training/logs/cpu_full_%x_%j.out

# FULL-LENGTH CPU TRAINING of the 8M-parameter model (1,600 steps of 96 x 128 tokens = 19.7 M tokens; the strong-scaling runs used the steps of STEPS).
# Everything comes from the environment:
#   NAME (required)   NPROC [16]   THREADS [1]   STEPS [1600]   SEED [1234]   FUSED=1   FRAC (the fraction of the different data: 0.5 = half of it, seen twice)   EXTRA (more options)
#   LR WD SCHED       the recipe runs of the Dask search (with them: batch 96, warm-up 80, 1 MB bucket); without them the defaults of train_cpu.py
# Not inside a Slurm job:
#   STEPS=1600 bash slurm/cpu_full.sbatch submit full      full_n1 full_n2 full_n4 full_n8 full_n16 (default settings) and full_n1_seed2 (seed 4321): the strong-scaling set
#   bash slurm/cpu_full.sbatch submit tuned                tuned_best (lr 2e-3, wd 0, constant + cooldown) and tuned_wd01 (wd 0.1): the recipe found by the search
# (submit: H1 = hours of the 1-process run, estimated from the benchmark [4.0]; a job gets processes x threads cores and 1.6 x the ideal time + 0.5 h; DRY=1 only prints)
if [ -z "${SLURM_JOB_ID:-}" ]; then
  P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; mkdir -p $T/logs $T/results
  SELF=${SELF:-${SLURM_SUBMIT_DIR:-$PWD}/slurm/cpu_full.sbatch}; H1=${H1:-4.0}
  hhmm() { awk -v h="$1" 'BEGIN{m=int(h*60+0.999); printf "%02d:%02d:00", m/60, m%60}'; }
  one() {   # one <name> <processes> <seed> [threads] [extra exports]
    local name=$1 n=$2 seed=$3 thr=${4:-1} cores=$(( $2 * ${4:-1} )) hours
    hours=$(awk -v h=$H1 -v n=$cores 'BEGIN{printf "%.4f", h/n*1.6+0.5}')
    local C="sbatch --job-name=$name --cpus-per-task=$cores --mem=16G --time=$(hhmm $hours) --export=ALL,NAME=$name,NPROC=$n,THREADS=$thr,SEED=$seed,STEPS=${STEPS:-700}${5:-} $SELF"
    echo "$C"; [ "${DRY:-0}" = 1 ] || eval "$C"
  }
  case "${1:-}" in
  submit)
    case "${2:-}" in
    full) for n in 1 2 4 8 16; do one full_n$n $n 1234; done; one full_n1_seed2 1 4321 ;;
    tuned) sbatch --job-name=tuned_best --export=ALL,NAME=tuned_best,LR=2e-3,WD=0,SCHED=constant_cooldown $SELF
           sbatch --job-name=tuned_wd01 --export=ALL,NAME=tuned_wd01,LR=2e-3,WD=0.1,SCHED=constant_cooldown $SELF ;;
    *) echo "usage: bash slurm/cpu_full.sbatch submit full|tuned"; exit 1 ;;
    esac ;;
  *) echo "usage: bash slurm/cpu_full.sbatch submit full|tuned   (see the comments at the top)"; exit 1 ;;
  esac
  exit 0
fi

P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; SRC=${SRC:-${SLURM_SUBMIT_DIR:-$PWD}/src}; TOK=${TOK:-$P/data/tokens_dedup}
: ${NAME:?}; NPROC=${NPROC:-16}; THREADS=${THREADS:-1}; STEPS=${STEPS:-1600}; SEED=${SEED:-1234}
eval "$(conda shell.bash hook)"
conda activate /courses/CSYE7105.202710/students/long.ru/py2025
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH PYTHONNOUSERSITE=1 PYTHONPATH=$SRC OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $T
echo "host $(hostname) | $NAME | $NPROC x $THREADS | $STEPS steps | seed $SEED | lr ${LR:-default} wd ${WD:-default} ${SCHED:-} | FRAC ${FRAC:-1} | fused ${FUSED:-0}"
OPTS=""                                                      # FUSED=1: fused optimizer (same result); FRAC=0.5: use only half of the different data and see it twice
[ "${FUSED:-0}" = 1 ] && OPTS="$OPTS --fused-opt"
[ -n "${FRAC:-}" ] && OPTS="$OPTS --unique-fraction $FRAC"
[ -n "${LR:-}" ] && OPTS="$OPTS --batch 96 --warmup 80 --bucket-mb 1 --lr $LR --wd ${WD:?} --schedule ${SCHED:?}"       # the recipe runs
python $SRC/train_cpu.py --tokens-dir $TOK --shard-list proxy_cpu_shards.txt --val-file val_random.bin --out $T/results/$NAME \
  --nproc $NPROC --threads $THREADS --steps $STEPS --eval-every 100 --seed $SEED $OPTS $EXTRA
