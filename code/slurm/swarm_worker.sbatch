#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/long.ru/project/work/04_training/logs/swarm_worker_%x_%j.out
# A WORKER: one GPU for up to 8 hours, taking the mixtures FIRST..LAST one after the other (the first one nobody has taken yet), until none is left or the time is too short for
# another run. Used instead of a job array because the cluster limits the number of jobs a user may submit (an array of 16 is 16 jobs). Several workers run at the same time
# (at most 4): a mixture is claimed by creating the directory claims/<id> (atomic on the file system), so no mixture is run twice.
# ---- NOT inside a Slurm job: the two helpers of the swarm
#   LR=.. WD=.. SCHED=.. [SAVE=1] [COOL=0.2] [MICRO=64] [DEP=<job id>] bash slurm/swarm_worker.sbatch submit MIXFILE FIRST LAST TOKENS TAG [N_WORKERS=4]
#        N_WORKERS single-GPU jobs of 8 hours (at most 4 can run at the same time), each taking the mixtures FIRST..LAST one after the other. The recipe has no default.
#        DEP=<id> starts the workers after that job succeeded; DRY=1 only prints.
#   bash slurm/swarm_worker.sbatch status TAG FIRST LAST       which mixtures are done, which are being run, which are free (and frees the claims of workers that are gone)
if [ -z "${SLURM_JOB_ID:-}" ]; then
  P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}
  SELF=${SELF:-${SLURM_SUBMIT_DIR:-$PWD}/slurm/swarm_worker.sbatch}
  MODE=${1:-}; shift
  case "$MODE" in
  submit)
  cd $T; mkdir -p logs results/swarm
  : ${LR:?set LR}; : ${WD:?set WD}; : ${SCHED:?set SCHED (cosine or constant_cooldown)}
  MIXFILE=$1; FIRST=$2; LAST=$3; TOKENS=$4; TAG=$5; NW=${6:-4}
  [ -n "$TAG" ] || { echo "usage: LR=.. WD=.. SCHED=.. [SAVE=1] [COOL=0.2] [DEP=<job id>] bash slurm/swarm_worker.sbatch submit MIXFILE FIRST LAST TOKENS TAG [N_WORKERS=4]"; exit 1; }
  [ -f "$MIXFILE" ] || { echo "REFUSED: the mixture file $MIXFILE does not exist (workers started on it would claim every mixture and fail them all)"; exit 1; }
  python3 -c "import json,sys; m=json.load(open('$MIXFILE'))['mixtures']; ids={x['id'] for x in m}; sys.exit(0 if all(i in ids for i in range($FIRST, $LAST + 1)) else 1)" || { echo "REFUSED: not every id from $FIRST to $LAST is in $MIXFILE"; exit 1; }
  DEPEND=""; [ -n "${DEP:-}" ] && DEPEND="--dependency=afterok:$DEP"
  for w in $(seq 1 $NW); do
    CMD="sbatch --partition=gpu --gres=gpu:v100-sxm2:1 --time=08:00:00 --job-name=swk_${TAG}_$w $DEPEND --export=ALL,MIXFILE=$MIXFILE,FIRST=$FIRST,LAST=$LAST,TOKENS=$TOKENS,TAG=$TAG,LR=$LR,WD=$WD,SCHED=$SCHED,COOL=${COOL:-0.2},MICRO=${MICRO:-64},SAVE=${SAVE:-0} $SELF"
    echo "$CMD"; [ "${DRY:-0}" = 1 ] || eval "$CMD"
  done

  ;;
  status)
  TAG=$1; FIRST=$2; LAST=$3; D=$T/results/swarm/$TAG
  [ -n "$LAST" ] || { echo "usage: bash slurm/swarm_worker.sbatch status TAG FIRST LAST"; exit 1; }
  done_=0; run=0; free=0; freed=""
  for i in $(seq $FIRST $LAST); do
    n=$(printf "sw%04d" $i)
    if [ -f $D/$n/summary_n1.json ]; then done_=$((done_ + 1))
    elif [ -d $D/claims/$i ]; then
      o=$(cat $D/claims/$i/owner 2>/dev/null)
      if [ -n "$o" ] && squeue -h -j $o 2>/dev/null | grep -q .; then run=$((run + 1)); else rm -rf $D/claims/$i; freed="$freed $i"; free=$((free + 1)); fi
    else free=$((free + 1)); fi
  done
  echo "$TAG mixtures $FIRST..$LAST: done $done_, running $run, free $free${freed:+ (claims freed:$freed)}"; [ -f $D/claims/failed.txt ] && echo "failed: $(tr '\n' ' ' < $D/claims/failed.txt)"
  grep -h RESULT $T/logs/swarm_worker_swk_${TAG}_*.out 2>/dev/null | tail -40
  ;;
  *) echo "usage: bash slurm/swarm_worker.sbatch submit|status ... (see the comments at the top of this file)"; exit 1 ;;
  esac
  exit 0
fi

P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; SRC=${SRC:-${SLURM_SUBMIT_DIR:-$PWD}/src}; TOK=${TOK:-$P/data/tokens_dedup}
: ${FIRST:?}; : ${LAST:?}; : ${TOKENS:?}; : ${TAG:?}
eval "$(conda shell.bash hook)"; conda activate /courses/CSYE7105.202710/students/long.ru/py2025
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH PYTHONNOUSERSITE=1 PYTHONPATH=$SRC OMP_NUM_THREADS=4
cd $T; CLAIMS=$T/results/swarm/$TAG/claims; mkdir -p $CLAIMS
EST=$(python3 -c "print(int($TOKENS / 150000 * 1.15 + 500))")             # seconds one run needs: 150k tokens/s (the measured speed is 168k) with a margin, plus loading and compiling
left_seconds() {                                                           # time left of this job, from squeue (D-HH:MM:SS, HH:MM:SS or MM:SS)
  local t d=0 h=0 m=0 s=0; t=$(squeue -h -j ${SLURM_JOB_ID:-0} -o %L 2>/dev/null | head -1); [ -z "$t" ] && { echo 999999; return; }
  case "$t" in *-*) d=${t%%-*}; t=${t#*-};; esac
  IFS=: read -r a b c <<< "$t"; if [ -n "$c" ]; then h=$a; m=$b; s=$c; else m=$a; s=$b; fi
  echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s ))
}
# ONE proxy run of the swarm on the GPU of this job (the body of swarm_run_one.sh): run_one ID; everything comes from the environment
run_one() (
ID=$1
: ${MIXFILE:?}; : ${TOKENS:?}; : ${TAG:?}; : ${LR:?}; : ${WD:?}; : ${SCHED:?}; : ${COOL:=0.2}; : ${MICRO:=64}; : ${SAVE:=0}; : ${POOLS:=$TOK/pools}
STEPS=$(( TOKENS / (128 * 512) )); WARM=$(( STEPS / 20 ))
NAME=$(printf "sw%04d" $ID); OUT=$T/results/swarm/$TAG/$NAME
cd $T; mkdir -p results/swarm/$TAG
if [ -f $OUT/summary_n1.json ]; then echo "$NAME already done"; exit 0; fi
echo "==== $(date +%T) host $(hostname) | $TAG $NAME | $TOKENS tokens = $STEPS steps | lr $LR wd $WD $SCHED cooldown $COOL warmup $WARM | micro $MICRO | save $SAVE"
OPTS="--compile --fused-opt"; [ "$SAVE" = 1 ] && OPTS="$OPTS --save-model"
python $SRC/train_gpu.py --tokens-dir $TOK --pools-dir $POOLS --mixtures-file $MIXFILE --mix-id $ID --val-file val_random.bin --val-topics $TOK/mix512/val_topics512 \
  --out $OUT --batch 128 --micro $MICRO --ctx 512 --steps $STEPS --warmup $WARM --lr $LR --wd $WD --schedule $SCHED --cooldown-frac $COOL \
  --eval-every 0 --log-every 200 $OPTS || { echo "FAILED $NAME (exit $?)"; exit 1; }
python - <<PY
import json, glob
f = sorted(glob.glob("$OUT/summary_n*.json"))
if f:
    s = json.load(open(f[-1]))
    print("RESULT $TAG $NAME: final_val_loss", round(s["final_val_loss"], 4), "| topic_val_macro", round(s["topic_val_macro"], 4) if s.get("topic_val_macro") else None,
          "| train_hours", round(s["train_seconds"] / 3600, 3), "| tokens/s", s["tokens_per_second_median"], "| mixture", s.get("mixture"), "| host", s["host"])
PY
# right after the training, on the same GPU: the evaluation on the answer-likelihood tasks and on the other domains (eval.json next to model.pt). It can not fail the run:
# the training result above is already written.
if [ "${EVAL:-1}" = 1 ] && [ -f $OUT/model.pt ] && [ -d $P/data/eval ]; then
  python $SRC/evaluation.py run --model $OUT/model.pt --data-dir $P/data/eval 2>&1 | grep -vE "UserWarning|warnings.warn" || echo "EVAL FAILED $NAME (the training result is safe)"
fi
)

echo "worker $SLURM_JOB_ID on $(hostname): mixtures $FIRST..$LAST, tag $TAG, $TOKENS tokens, one run needs about $EST s"
for ID in $(seq $FIRST $LAST); do
  NAME=$(printf "sw%04d" $ID)
  [ -f $T/results/swarm/$TAG/$NAME/summary_n1.json ] && continue
  mkdir $CLAIMS/$ID 2>/dev/null || continue                               # somebody else has it
  L=$(left_seconds)
  if [ "$L" -lt "$EST" ]; then rmdir $CLAIMS/$ID; echo "only $L s left (a run needs about $EST): stopping, mixture $ID stays free"; exit 0; fi
  echo ${SLURM_JOB_ID:-0} > $CLAIMS/$ID/owner
  run_one $ID || { echo "$ID" >> $CLAIMS/failed.txt; }
done
echo "worker $SLURM_JOB_ID: nothing left to take"
