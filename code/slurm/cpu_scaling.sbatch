#!/bin/bash
#SBATCH --job-name=cpu_scaling
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:10:00
#SBATCH --constraint=cascadelake
#SBATCH --output=/scratch/long.ru/project/work/04_training/logs/cpu_scaling_%j.out

# CPU STRONG SCALING BENCHMARK: 20-step runs with 1 .. 16 processes in ONE job (the same node): the table of the report. The full-length runs are cpu_full.sbatch.
# Variables: NLIST (default 16 8 4 2 1), VARIANTS (default base fused). Submit from the folder that holds src/:  sbatch slurm/cpu_scaling.sbatch
# Final CPU strong-scaling table: 1, 2, 4, 8 and 16 processes, with the settings of round 1 ("base") and with the fused optimizer of round 2 ("fused"),
# all in THIS job (same node), two repetitions each, 20 steps, global batch 96, 1 MB bucket.
P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; SRC=${SRC:-${SLURM_SUBMIT_DIR:-$PWD}/src}; TOK=${TOK:-$P/data/tokens_dedup}
eval "$(conda shell.bash hook)"
conda activate /courses/CSYE7105.202710/students/long.ru/py2025
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $T
echo "host $(hostname)"; lscpu | grep -E "Model name|NUMA node"
COMMON="--tokens-dir $TOK --shard-list proxy_cpu_shards.txt --val-file val_random.bin --batch 96 --bucket-mb 1 --bench --bench-steps 20"
for N in ${NLIST:-16 8 4 2 1}; do
  for rep in a b; do
    for variant in ${VARIANTS:-base fused}; do
      OPT=""; [ "$variant" = fused ] && OPT="--fused-opt"
      echo "===== $variant N=$N ($rep)"
      python $SRC/train_cpu.py $COMMON --nproc $N --out $T/results/tune4_${variant}_n${N}_$rep $OPT 2>&1 | grep -E "median_step|median_opt|tokens_per_second_median|Error|error|Traceback" | head -6
    done
  done
done
echo "===== done"
