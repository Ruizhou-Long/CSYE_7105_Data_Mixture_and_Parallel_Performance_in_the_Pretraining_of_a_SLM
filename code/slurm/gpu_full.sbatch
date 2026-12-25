#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/scratch/long.ru/project/work/04_training/logs/gpu_full_%x_%j.out

# (PROFILE=1 adds --profile on the 2-GPU baseline)
# A FULL-LENGTH GPU training (global batch 128 x 512 tokens, STEPS steps = 491.5M tokens) of the 51M model: the comparison with the baseline runs of gpu_final.sbatch.
# Two kinds of change, never mixed in one run:
#   the SYSTEM (COMPILE=1 MICRO=64 FUSED=1: only the speed should change, the loss should stay the same as the baseline: 3.7063 on 2 GPUs, 3.7080 on 1 GPU, seed 1234)
#   the RECIPE (LR, WD, SCHED: only the loss should change)
# Everything comes from the environment (see the submit mode below); the defaults are the baseline's recipe: lr 6e-4, weight decay 0.1, cosine, micro-batch 16.
# ---- the registry of the full-length runs: not inside a Slurm job -> bash slurm/gpu_full.sbatch submit sys2|sys1|r_lr2e3|r_cd|r_lr1e3|all
#   sys2 = 2 GPUs, the tuned SYSTEM (compile, micro-batch 64, fused AdamW), baseline recipe; sys1 = the same on 1 GPU; r_lr2e3 = tuned system + the CPU-tuned recipe verbatim
#   (lr 2e-3, weight decay 0, constant + cooldown); r_cd = only the shape and the weight decay of the CPU recipe (lr 6e-4); r_lr1e3 = only a higher LR (1e-3, wd 0.1, cosine).
#   The baseline runs of the report: bash slurm/gpu_full.sbatch submit g1 | g2 (baseline recipe, micro-batch 16, no compile). DRY=1 only prints; ONNODE=d1020 fixes the node.
if [ -z "${SLURM_JOB_ID:-}" ] && [ "${1:-}" = submit ]; then
  P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; mkdir -p $T/logs $T/results
  SELF=${SELF:-${SLURM_SUBMIT_DIR:-$PWD}/slurm/gpu_full.sbatch}
  G1="--partition=gpu --time=03:00:00 --gres=gpu:v100-sxm2:1"; G2="--partition=gpu-short --time=01:30:00 --gres=gpu:v100-sxm2:2"
  SYS="COMPILE=1,MICRO=64,FUSED=1"
  node() { [ -n "${ONNODE:-}" ] && echo "--nodelist=$ONNODE"; }
  run() { echo "$1"; [ "${DRY:-0}" = 1 ] || eval "$1"; }
  one() { case "$1" in
    sys2)     run "sbatch $G2 $(node) --job-name=ft_sys2 --export=ALL,G=2,NAME=ft_sys2,$SYS $SELF" ;;
    sys1)     run "sbatch $G1 --job-name=ft_sys1 --export=ALL,G=1,NAME=ft_sys1,$SYS $SELF" ;;
    r_lr2e3)  run "sbatch $G1 --job-name=ft_lr2e3 --export=ALL,G=1,NAME=ft_lr2e3,$SYS,LR=2e-3,WD=0,SCHED=constant_cooldown $SELF" ;;
    r_cd)     run "sbatch $G1 --job-name=ft_cd --export=ALL,G=1,NAME=ft_cd,$SYS,LR=6e-4,WD=0,SCHED=constant_cooldown $SELF" ;;
    r_lr1e3)  run "sbatch $G1 --job-name=ft_lr1e3 --export=ALL,G=1,NAME=ft_lr1e3,$SYS,LR=1e-3,WD=0.1,SCHED=cosine $SELF" ;;
    g1)       run "sbatch $G1 --job-name=g1 --export=ALL,G=1,NAME=g1,PROFILE=0 $SELF" ;;
    g2)       run "sbatch $G2 $(node) --job-name=g2 --export=ALL,G=2,NAME=g2,PROFILE=1 $SELF" ;;
    *) echo "usage: bash slurm/gpu_full.sbatch submit sys2 | sys1 | r_lr2e3 | r_cd | r_lr1e3 | g1 | g2 | all"; exit 1 ;;
  esac; }
  if [ "$2" = all ]; then for k in sys2 sys1 r_lr2e3 r_cd r_lr1e3; do one $k; done; else one "$2"; fi
  exit 0
fi
P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; SRC=${SRC:-${SLURM_SUBMIT_DIR:-$PWD}/src}; TOK=${TOK:-$P/data/tokens_dedup}
: ${G:?G (number of GPUs) is not set: submit with:  bash slurm/gpu_full.sbatch submit sys2|sys1|r_lr2e3|r_cd|r_lr1e3|all}; : ${NAME:?NAME is not set}
: ${SEED:=1234}; : ${STEPS:=7500}; : ${LR:=6e-4}; : ${WD:=0.1}; : ${SCHED:=cosine}; : ${MICRO:=16}
eval "$(conda shell.bash hook)"
conda activate /courses/CSYE7105.202710/students/long.ru/py2025
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH PYTHONNOUSERSITE=1 PYTHONPATH=$SRC OMP_NUM_THREADS=4
cd $T; mkdir -p results
OPTS=""
[ "${COMPILE:-0}" = 1 ] && OPTS="$OPTS --compile"
[ "${FUSED:-0}" = 1 ] && OPTS="$OPTS --fused-opt"
[ "${PROFILE:-0}" = 1 ] && OPTS="$OPTS --profile"      # the 2-GPU baseline of gpu_final.sbatch was run with --profile
echo "host $(hostname) | $NAME | $G GPU(s) | seed $SEED | $STEPS steps | lr $LR wd $WD $SCHED | micro $MICRO |$OPTS"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,clocks.sm,power.draw --format=csv -l 5 > $T/results/gpu_util_full_${NAME}_${SLURM_JOB_ID}.csv &
SMI=$!
ARGS="--tokens-dir $TOK --shard-list proxy_gpu_shards.txt --val-file val_random.bin --out $T/results/gpu_full_$NAME --batch 128 --micro $MICRO --ctx 512 --steps $STEPS --warmup $((STEPS / 20)) --lr $LR --wd $WD --schedule $SCHED --eval-every 500 --log-every 50 --seed $SEED $OPTS"
if [ "$G" = 1 ]; then python $SRC/train_gpu.py $ARGS; else torchrun --standalone --nproc_per_node=$G $SRC/train_gpu.py $ARGS; fi
kill $SMI 2>/dev/null
python - <<PY
import glob, json
f = sorted(glob.glob("$T/results/gpu_full_$NAME/summary_n*.json"))
if f:
    s = json.load(open(f[-1]))
    print("RESULT $NAME: final_val_loss", round(s["final_val_loss"], 4), "| train_hours", round(s.get("train_seconds", 0) / 3600, 3), "| tokens/s", s.get("tokens_per_second_median"), "| mfu", s.get("mfu"), "| peak_gpu_gb", s.get("peak_gpu_memory_gb"))
PY
echo "===== done"
