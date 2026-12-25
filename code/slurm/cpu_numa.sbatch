#!/bin/bash
#SBATCH --job-name=cpu_numa
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --constraint=cascadelake
#SBATCH --exclusive
#SBATCH --output=/scratch/long.ru/project/work/04_training/logs/cpu_numa_%j.out

# NUMA-aware pinning. A cascadelake node has 2 sockets; the CPU numbers alternate between them (node 0 = even numbers, node 1 = odd).
# Pinning ranks to "the first 16 CPUs" would put half of the processes on each socket. Here the processes are pinned on purpose:
#   one socket only (N = 1, 2, 4, 8, 16)  against  16 processes split over both sockets.
# The whole node is requested, so there are no neighbours: this is also a clean, repeatable strong-scaling measurement.
P=${P:-/scratch/long.ru/project}; T=${T:-$P/work/04_training}; SRC=${SRC:-${SLURM_SUBMIT_DIR:-$PWD}/src}; TOK=${TOK:-$P/data/tokens}; SYSFS=${SYSFS:-/sys}
eval "$(conda shell.bash hook)"
conda activate /courses/CSYE7105.202710/students/long.ru/py2025
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $T
echo "host $(hostname)"; lscpu | grep -E "Model name|Thread|NUMA"

# pick <numa node> <how many>: that many CPUs of the node, one per physical core (hyperthread siblings are skipped)
pick() {
python3 - "$1" "$2" "$SYSFS" <<'PY'
import sys
node, n, root = sys.argv[1], int(sys.argv[2]), sys.argv[3]
def expand(s):
    out = []
    for part in s.strip().split(","):
        if "-" in part:
            a, b = part.split("-"); out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out
seen, picked = set(), []
for c in expand(open(f"{root}/devices/system/node/node{node}/cpulist").read()):
    sib = open(f"{root}/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().strip()
    if sib not in seen:
        seen.add(sib); picked.append(c)
print(",".join(map(str, picked[:n])))
PY
}

# ROUND=1 (default): one socket against both, N = 1 .. 16, the other socket, split 8 + 8 and the "naive" first 16 CPU numbers.
# ROUND=2: the same comparison for 2, 4, 8 and 16 processes plus the bucket size under the better placement.  Outputs: results/numa_* (round 1), results/numa2_* (round 2).
ROUND=${ROUND:-1}; PREFIX=numa; [ "$ROUND" = 2 ] && PREFIX=numa2
# cfg <name> <cpu list> <processes> <bucket MB>: two repetitions of a 20-step benchmark, batch 96
cfg() {
  local name=$1 cpus=$2 n=$3 bucket=$4
  for rep in a b; do
    echo "===== $name ($rep): $n processes on CPUs $cpus, bucket $bucket MB"
    taskset -c $cpus python $SRC/train_cpu.py --tokens-dir $TOK --out $T/results/${PREFIX}_${name}_$rep --batch 96 --nproc $n --bucket-mb $bucket --bench --bench-steps 20 2>&1 | grep -E "median_step|tokens_per_second_median|logical CPUs|Error|error" | head -5
  done
}

if [ "$ROUND" = 1 ]; then
for n in 1 2 4 8 16; do cfg s0_n$n "$(pick 0 $n)" $n 1; done                  # one socket (node 0)
cfg s1_n16 "$(pick 1 16)" 16 1                                                  # the other socket: is it the same?
cfg split_n16 "$(pick 0 8),$(pick 1 8)" 16 1                                    # 8 + 8 over both sockets
cfg naive_n16 "0-15" 16 1                                                       # what "the first 16 CPU numbers" gives (alternating sockets)
else
cfg s0_n1 "$(pick 0 1)" 1 1                                                   # the reference: 1 process
for n in 2 4 8 16; do
  cfg s0_n$n "$(pick 0 $n)" $n 1                                              # all processes on one socket
  cfg spread_n$n "$(pick 0 $((n / 2))),$(pick 1 $((n / 2)))" $n 1             # half of the processes on each socket
done
cfg spread_n16_b5  "$(pick 0 8),$(pick 1 8)" 16 5                             # bucket size under the better placement
cfg spread_n16_b25 "$(pick 0 8),$(pick 1 8)" 16 25
fi
echo "===== done"
