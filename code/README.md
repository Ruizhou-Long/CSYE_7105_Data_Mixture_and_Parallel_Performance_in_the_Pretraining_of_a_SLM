# CSYE 7105 project, Team 1: parallel pretraining of a small language model and the mixture of its training data

Code of the project (FineWeb-Edu, 24 topics grouped into 7 macro-groups; an 8M-parameter model on 16 CPU cores and a 51M-parameter model on 1 to 2 V100 GPUs).
It answers two questions: **how fast can the training be made on the CPUs and the GPUs of the Explorer cluster** (data-parallel DDP, task parallelism with Dask,
performance engineering with profiles) and **does a better mixture of the topics exist** (a swarm of proxy runs, a regression, and a verification).

## What is in this folder

```
team1.ipynb              the notebook: every table and figure of the report, from the saved results (Kernel > Restart and Run All, started in this folder)
src/                     12 Python modules, 5,939 lines: one module per stage of the pipeline (table below)
slurm/                   9 job templates, 553 lines: how every experiment was launched on the cluster
results_small/           the small result files that the notebook reads (summaries, evaluations, mixtures, proposals, utilisation samples); the same layout as the project folder
figures/                 the figures of the report, written by the notebook
```
The data (28.5 GB of text) is not in the submission: the links are in `data_links.txt`. On the Explorer cluster the notebook reads the project folder
`/scratch/long.ru/project`; anywhere else it reads `results_small/` (chapter 5, the exploration of the corpus with Dask, then says that it needs the corpus and skips).

## The modules (read them in this order)

| module | lines | what it does | commands |
|---|---:|---|---|
| `llm.py` | 273 | the model core shared by the CPU and the GPU trainer: token files to batches, the learning-rate schedule, the GPT-2-style model, the optimizer, the FLOP count, the per-topic validation | (library) |
| `train_cpu.py` | 397 | CPU data-parallel training (DDP, Gloo): 1 to 16 processes, pinning, bucket size, fused AdamW, profiler and probes | `python train_cpu.py ...` |
| `train_gpu.py` | 377 | GPU data-parallel training (DDP, NCCL): mixed precision, micro-batches, `torch.compile`, mixture sampling from the topic pools, CUDA-event timing | `python train_gpu.py ...`, `torchrun --nproc_per_node=2 train_gpu.py ...` |
| `profiling.py` | 660 | the IDENTIFY step of the performance loop and the ceilings: GPU and CPU timelines, matrix-product and memory ceilings, attention backends | `gpu-trace`, `cpu-trace`, `gemm`, `cpu-ceiling`, `sdpa` |
| `dask_experiments.py` | 516 | the experiments that are parallel over tasks (Dask on Slurm): the hyperparameter search of the CPU model and its weak scaling, the mixture screening, the task-size sweep | `tune`, `mix`, `granularity` |
| `prep_data.py` | 468 | the corpus: download, tokenisation (GPT-2 BPE, uint16 shards), verification, the validation file, the shard lists of the proxy runs | `download`, `tokenize`, `verify`, `diagnose`, `make-val`, `proxy-sets` |
| `label_topics.py` | 663 | the 24 WebOrganizer topics of every document (classifier `WebOrganizer/TopicClassifier`), scheduled over GPUs with Dask | `dask`, `merge`, `stats` |
| `pools.py` | 762 | the topics and the 7 macro-groups, the document index, the 24 topic pools, the stratified validation set, and the sampler that turns a mixture into training sequences | `index`, `build`, `val`, `mixset`, `check` |
| `mixtures.py` | 296 | design of the mixtures: natural repetitions, the topic-balanced mixture, Dirichlet samples, the second stage, the verification runs | `make`, `local`, `verify-set` |
| `evaluation.py` | 428 | the targets that are not the training data: 6 multiple-choice tasks and 5 text domains, scored as bits per byte | `fetch`, `run` |
| `mixture_analysis.py` | 731 | analysis of the 51M-parameter swarm: token budget, noise, regression with constrained proposals, the second stage, the decision rule of the verification | `tokens`, `noise`, `fit`, `path`, `extra`, `verify` |
| `screening_analysis.py` | 368 | analysis of the 8M-parameter screening: Plackett-Burman effects, the global test, the rule of stage B, cross-topic transfer | `pilot`, `stage-b`, `transfer` |

Every module has a docstring with its commands; `python <module>.py <command> --help` lists the options.

## The job templates (`slurm/`)

| template | what it runs | how it is used |
|---|---|---|
| `cpu_scaling.sbatch` | the CPU strong-scaling benchmark: 1, 2, 4, 8, 16 processes in one job (the same node), two variants | `sbatch slurm/cpu_scaling.sbatch` |
| `cpu_numa.sbatch` | the placement of the 16 processes on one socket or on two (`ROUND=1`, `ROUND=2`) | `sbatch slurm/cpu_numa.sbatch` |
| `cpu_profile.sbatch` | the CPU ceilings, the profile of 1 and of 16 processes, the isolated all-reduce, the sync probe | `sbatch slurm/cpu_profile.sbatch` |
| `cpu_full.sbatch` | the full-length CPU runs (1,600 steps): the strong-scaling set and the runs with the tuned recipe | `bash slurm/cpu_full.sbatch submit full`, `submit tuned` |
| `dask_cluster.sbatch` | a Dask cluster made of Slurm jobs (one scheduler job and W single-core worker jobs) | `bash slurm/dask_cluster.sbatch launch tune 1 2 4 8 16` |
| `mix_full.sbatch` | the full-length CPU runs of the mixtures of the screening | written by `dask_experiments.py mix full` |
| `gpu_round.sbatch` | one round of the GPU performance loop: measure, profile, identify, validate | `bash slurm/gpu_round.sbatch submit NAME G [VAR=1 ...]` |
| `gpu_full.sbatch` | the full-length GPU runs (7,500 steps = 491.5 M tokens) with 1 or 2 GPUs | `bash slurm/gpu_full.sbatch submit sys2` |
| `swarm_worker.sbatch` | a worker of the mixture swarm: one GPU taking the proxy runs one after the other | `bash slurm/swarm_worker.sbatch submit ...`, `status ...` |

The templates read `P` (project folder, default `/scratch/long.ru/project`), `T` (work folder, `$P/work/04_training`) and `SRC` (the folder `src/`, default `$PWD/src`).
Submit them from this folder.

## The pipeline by stage

| stage | commands | templates |
|---|---|---|
| 1 corpus | `prep_data.py download`, `tokenize`, `verify`, `make-val`, `proxy-sets` | |
| 2 topics | `label_topics.py dask`, `merge`; `pools.py index`, `build`, `val` | |
| 3 CPU scaling and tuning (8M) | `train_cpu.py`; `dask_experiments.py tune`; `profiling.py cpu-ceiling`, `cpu-trace` | `cpu_scaling`, `cpu_numa`, `cpu_profile`, `cpu_full`, `dask_cluster` |
| 4 CPU mixture screening (8M) | `dask_experiments.py mix`; `screening_analysis.py` | `dask_cluster`, `mix_full` |
| 5 GPU performance (51M) | `train_gpu.py`; `profiling.py gemm`, `gpu-trace`, `sdpa` | `gpu_round`, `gpu_full` |
| 6 mixture swarm (51M) | `mixtures.py make`; `train_gpu.py --pools-dir`; `evaluation.py run`; `mixture_analysis.py` | `swarm_worker` |

## Environment

Northeastern Explorer cluster. CPU nodes: Intel Xeon Platinum 8276 (Cascade Lake), 2 sockets and 2 NUMA nodes, 16 cores per job. GPU nodes: Tesla V100-SXM2 32 GB, two GPUs of a node joined by NVLink.
PyTorch 2.14.1 (CUDA 12.6), Python 3.11.6, tiktoken, Dask, pyarrow (`results_small/env_py2025_freeze.txt`). The notebook needs only numpy, pandas and matplotlib to run on the saved results.

## How the code was checked

The experiments were run with about 100 scripts. They were reorganised into these modules afterwards, and every module was checked against the scripts it replaces: the code of each function is
copied unchanged and compared as text and as syntax tree; the training and evaluation were compared on the cluster (the CPU training losses are identical to the last digit, the GPU
validation loss agrees, the evaluation numbers are identical); the analysis commands print the same on the real results as the old scripts; the job templates issue the same commands as the old job scripts.
GPU runs are not bit-for-bit reproducible (the same code gives 7.5036 or 7.5037 as the validation loss of a 40-step run); CPU runs are.
