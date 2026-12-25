#!/bin/bash
#SBATCH --job-name=mix_full
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --constraint=cascadelake
#SBATCH --output=/scratch/long.ru/project/work/04_training/logs/mix_full_%x_%j.out

# A FULL-LENGTH run (16 processes, 1,600 steps, the tuned hyperparameters, fused AdamW) on a mixture of the topic groups, drawn from the whole corpus
# by pools.py mixset. FRAC < 1: only that fraction of the different data (0.5 -> every sequence is seen twice, 0.25 -> four times); the number of
# steps stays 1,600. NAME, WFILE (json with the 7 weights), SEED and FRAC come from the environment: dask_experiments.py mix full writes the lines that set them.
P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; SRC=${SRC:-${SLURM_SUBMIT_DIR:-$PWD}/src}; TOK=${TOK:-$P/data/tokens_dedup}; MIX=$TOK/mix
: ${NAME:?}; : ${WFILE:?}; SEED=${SEED:-1234}; FRAC=${FRAC:-1}; MINSCORE=${MINSCORE:-0}
eval "$(conda shell.bash hook)"
conda activate /courses/CSYE7105.202710/students/long.ru/py2025
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH PYTHONNOUSERSITE=1 PYTHONPATH=$SRC OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $T; mkdir -p $MIX/sets/full results/mixfull
N=$(python -c "print(int(round($FRAC * 1600 * 96 * 128)))")                  # tokens of the training file: the different data this run may see
W=$(python -c "import json; print(' '.join(repr(x) for x in json.load(open('$WFILE'))['weights']))")
echo "host $(hostname) | $NAME | weights $W | fraction $FRAC ($N tokens) | seed $SEED | min score $MINSCORE"
python -u $SRC/pools.py mixset --tokens-dir $TOK --index $TOK/doc_index.npz --reserved $MIX/reserved_shards.txt --weights $W --tokens $N --seed $SEED \
   --min-int-score $MINSCORE --out $MIX/sets/full/$NAME.bin || exit 1
echo $MIX/sets/full/$NAME.bin > $MIX/sets/full/$NAME.list
UF=""; python -c "import sys; sys.exit(0 if float('$FRAC') < 1 else 1)" && UF="--unique-fraction $FRAC"
python -u $SRC/train_cpu.py --tokens-dir $TOK --shard-list $MIX/sets/full/$NAME.list --val-file val_random.bin --val-topics $MIX/val_topics \
  --out $T/results/mixfull/$NAME --nproc 16 --threads 1 --steps 1600 --eval-every 400 --seed $SEED --batch 96 --warmup 80 --bucket-mb 1 \
  --lr 2e-3 --wd 0 --schedule constant_cooldown --cooldown-frac 0.2 --min-lr-ratio 0.1 --fused-opt --save-model $UF
echo "exit code $?"
python - <<PY
import json
s = json.load(open("$T/results/mixfull/$NAME/summary_n16.json"))
print("RESULT $NAME: final_val_loss", round(s["final_val_loss"], 4), "| topic_val_macro", round(s["topic_val_macro"], 4), "| unique_fraction", s.get("unique_fraction"), "| epochs", round(s.get("epochs", 1), 2))
PY
