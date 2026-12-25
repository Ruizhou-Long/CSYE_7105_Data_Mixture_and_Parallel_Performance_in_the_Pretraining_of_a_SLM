#!/bin/bash
#SBATCH --job-name=dask_cluster
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --constraint=cascadelake
# A DASK CLUSTER MADE OF SLURM JOBS, for the experiments that are parallel over tasks (dask_experiments.py tune / mix): ONE scheduler job (it also runs the client) and W single-core
# worker jobs (a job array), each worker takes one task at a time.
#   bash slurm/dask_cluster.sbatch launch tune 1 2 4 8 16     the weak-scaling experiment of the tuning: for every W in the list one scheduler job and W worker jobs
#   bash slurm/dask_cluster.sbatch launch tune baseline       the serial reference: configurations 0 and 1 as plain jobs, without Dask
#   bash slurm/dask_cluster.sbatch launch mix 18              the pilot of the screening: one scheduler job + 18 worker jobs (18 tasks, one each)
#   EXTRA="--steps 40" bash slurm/dask_cluster.sbatch launch tune 2     a short test (extra options for dask_experiments.py)
# Inside a job the variables KIND (tune | mix), ROLE (scheduler | worker | baseline), W (workers) and SCHED_JOB (worker jobs) are set by the launcher.
if [ -z "${SLURM_JOB_ID:-}" ]; then
  [ "${1:-}" = launch ] && [ -n "${2:-}" ] || { sed -n 9,12p "$0"; exit 1; }
  P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}
  SELF=${SELF:-${SLURM_SUBMIT_DIR:-$PWD}/slurm/dask_cluster.sbatch}
  KIND=$2; shift 2
  mkdir -p $T/logs $T/results/$KIND
  for W in "$@"; do
    if [ "$W" = baseline ]; then
      echo "baseline array: $(sbatch --parsable --export=ALL,ROLE=baseline,KIND=tune --job-name=tune_base --array=0-1 --time=03:00:00 --output=$T/logs/tune_baseline_%A_%a.out $SELF)"; continue
    fi
    J=$(sbatch --parsable --export=ALL,ROLE=scheduler,KIND=$KIND,W=$W --job-name=${KIND}_sched --mem=4G --output=$T/logs/${KIND}_sched_W${W}_%j.out $SELF)
    A=$(sbatch --parsable --export=ALL,ROLE=worker,KIND=$KIND,W=$W,SCHED_JOB=$J --job-name=${KIND}_worker --array=0-$((W - 1)) --output=$T/logs/${KIND}_worker_W${W}_%A_%a.out $SELF)
    echo "W=$W: scheduler job $J, worker array $A"
  done
  echo "state: squeue -u $USER     results: $T/results/$KIND/"
  exit 0
fi

P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; SRC=${SRC:-${SLURM_SUBMIT_DIR:-$PWD}/src}
: ${KIND:?KIND is not set: submit with  bash slurm/dask_cluster.sbatch launch tune|mix ...}; : ${ROLE:?ROLE is not set}
eval "$(conda shell.bash hook)"
conda activate /courses/CSYE7105.202710/students/long.ru/py2025
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH PYTHONNOUSERSITE=1 PYTHONPATH=$SRC OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $T
D=$T/results/$KIND
case "$ROLE" in
scheduler)
  : ${W:?W (number of workers) is not set}
  mkdir -p $D
  SCHED=$D/sched_W${W}_${SLURM_JOB_ID}.json
  # port 0 and dashboard :0 = a free port, so that several schedulers can run on the same node
  dask scheduler --scheduler-file $SCHED --port 0 --dashboard-address :0 > $D/scheduler_W${W}_${SLURM_JOB_ID}.log 2>&1 &
  SPID=$!
  for i in $(seq 1 90); do [ -f $SCHED ] && break; sleep 2; done
  [ -f $SCHED ] || { echo "the scheduler did not start"; cat $D/scheduler_W${W}_${SLURM_JOB_ID}.log; exit 1; }
  echo "scheduler on $(hostname), scheduler file $SCHED"
  python $SRC/dask_experiments.py $KIND run --workers $W --scheduler-file $SCHED --project $P $EXTRA
  kill $SPID 2>/dev/null
  echo finished ;;
worker)
  : ${SCHED_JOB:?SCHED_JOB is not set}
  SCHED=$D/sched_W${W}_${SCHED_JOB}.json
  [ "$KIND" = tune ] && WNAME=W || WNAME=MIX
  echo "worker ${SLURM_ARRAY_TASK_ID} on $(hostname); waiting for $SCHED"
  until [ -f $SCHED ]; do sleep 5; done
  # --nthreads 1: one task at a time; --memory-limit 0: the training runs in a child process, Dask must not judge its memory
  dask worker --scheduler-file $SCHED --nthreads 1 --memory-limit 0 --death-timeout 180 --name ${WNAME}${W}_${SLURM_ARRAY_TASK_ID} ;;
baseline)
  python $SRC/dask_experiments.py tune baseline --index $SLURM_ARRAY_TASK_ID --project $P $EXTRA ;;
*) echo "unknown ROLE $ROLE"; exit 1 ;;
esac
