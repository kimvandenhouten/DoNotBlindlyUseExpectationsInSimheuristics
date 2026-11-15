# Running the experiments on Snellius

This guide explains how to run the experiments of the paper in parallel on Snellius, the Dutch national supercomputer, and how to check that the results equal the published ones. It assumes no prior experience with Slurm.

## Overview

Two files do the work.

- `scripts/rebuttal/run_experiments.py` is a Python runner with three subcommands.
  - `run` executes the runs of one experiment in parallel and writes one small CSV per run to `runs/<experiment>/`.
  - `merge` collects these files into one CSV per experiment in `results_new/`, in the same format as the published results in `results_rebuttal/results_paper/`.
  - `compare` matches the merged CSV row by row with the published CSV and reports every run whose cost differs.
- `scripts/rebuttal/snellius_job.sh` is a Slurm job script. It asks Snellius for a full compute node and starts `run_experiments.py run` on it.

The runner works the same on a laptop, so it can be tried locally first (see the README).

```
sbatch snellius_job.sh  ──>  compute node(s): run_experiments.py run  ──>  runs/<experiment>/*.csv
login node:                  run_experiments.py merge                ──>  results_new/<file>.csv
login node:                  run_experiments.py compare              ──>  differences with results_rebuttal/results_paper/
login node:                  results_rebuttal/analysis/make_tables.py ──>  LaTeX tables
```

## Experiments

Each experiment corresponds to one result CSV and to the tables built from it. The run grid is the same as in the original scripts in `scripts/main_experiments/` and `scripts/rebuttal/`: every combination of seed, instance, noise level ε, budget β ∈ {50,000, 100,000, 150,000, 200,000} and method.

| `--experiment` | Problem | Seeds | ε | Methods | Runs | Result file |
|---|---|---|---|---|---|---|
| `main_cvrp` | CVRP (CMT1, CMT2) | 20, 30, 2210, 98, 32 | 0.5, 1 | 6 methods + 10 single p | 1,280 | `main_experiments_cvrp.csv` |
| `main_pfsp` | PFSP (tai50_20_1, tai50_20_8) | 20, 30 | 0.5, 1 | 6 methods + 10 single p | 512 | `main_experiments_pfsp.csv` |
| `low_variance_cvrp` | CVRP | as above | 0.001 | 6 methods | 240 | `experiments_low_variance_cvrp.csv` |
| `low_variance_pfsp` | PFSP | as above | 0.001 | 6 methods | 96 | `experiments_low_variance_pfsp.csv` |
| `skewed_cvrp` | CVRP, geometric distributions | as above | 0.1 | 6 methods | 240 | `experiments_skewed_cvrp.csv` |
| `skewed_pfsp` | PFSP, geometric distributions | as above | 0.1 | 6 methods | 96 | `experiments_skewed_pfsp.csv` |

The six methods are `quantile`, `adaptive`, `mean`, `dcop`, `standard` and `restart`. `build_config` in the runner sets the configuration of each run exactly as the original scripts do. One setting differs per experiment: the published main experiments ran `adaptive`, `mean` and the single-p strategies with the outer acceptance `worse_accept` with probability 0, while the low-variance and skewness experiments used `hill_climbing` as in `configs/`. The runner therefore sets `worse_accept` for the two main experiments only (`WORSE_ACCEPT` in the runner).

Every run gets its seed from its own configuration. Results therefore do not depend on the order of the runs or on how many run at the same time.

## Slurm in short

Snellius has login nodes and compute nodes. You log in to a login node (`ssh <username>@snellius.surf.nl`), which is meant for editing, installing and short commands. Heavy computations run on compute nodes, which you request through the scheduler Slurm by submitting a job script with `sbatch`. The job waits in a queue until a node is free and then runs without further interaction. Whatever it prints goes to an output file.

The `#SBATCH` lines at the top of `snellius_job.sh` are the request.

| Line | Meaning |
|---|---|
| `--partition=rome` | node type: AMD Rome, 128 cores, no AVX-512 (the alternative `genoa` has 192 cores and AVX-512) |
| `--nodes=1`, `--ntasks=1`, `--cpus-per-task=128` | one full node for one program that uses all 128 cores |
| `--time=12:00:00` | maximum wall-clock time; Slurm stops the job after this |
| `--output=slurm-%x-%A_%a.out` | output file, named after the job name, the job id and the array index |

A job array starts the same script several times as separate jobs, each on its own node. `sbatch --array=0-1` starts two of them. Slurm gives each one the variables `SLURM_ARRAY_TASK_ID` (0 or 1) and `SLURM_ARRAY_TASK_COUNT` (2). The script passes these to the runner, which sorts the runs by budget (longest first) and lets task k take every n-th run. With `--array=0-1` each node thus does half of the runs, and the large and small budgets are spread evenly. `--workers "$SLURM_CPUS_PER_TASK"` runs 128 runs at the same time on each node.

`--export=ALL,EXPERIMENT=main_pfsp` passes environment variables to the job. `EXPERIMENT` selects the experiment; the optional `BETAS` restricts the budgets, for instance for a trial run.

The script also sets two kinds of environment variables.

- `NPY_DISABLE_CPU_FEATURES` switches off numpy's AVX-512 code. On CPUs with AVX-512, numpy 1.26 sorts ties in a different order, which changes the runs. Rome nodes have no AVX-512, so the variable is a safeguard in case the script is moved to Genoa.
- `OMP_NUM_THREADS=1` and similar keep numpy from starting extra threads in each run, since the 128 runs already occupy all cores.

Useful commands on the login node.

| Command | Purpose |
|---|---|
| `squeue --me` | your jobs in the queue (`PD` waiting, `R` running) |
| `scancel <jobid>` | cancel a job (all array tasks) |
| `sacct -j <jobid>` | state, run time and exit code of finished jobs |
| `tail -f slurm-simheuristics-<jobid>_0.out` | follow the output of array task 0 |
| `accinfo` | remaining budget of your account (SBU) |

## One-time setup

On the login node:

```bash
git clone <repository-url> DoNotUseExpectationsInSimheuristics
cd DoNotUseExpectationsInSimheuristics
curl -LsSf https://astral.sh/uv/install.sh | sh   # installs uv in your home directory
uv sync --frozen                                  # installs Python 3.10 and the exact versions from uv.lock
```

`--frozen` installs the versions in `uv.lock` without updating them. This matters because the results depend on the numpy version (1.26.4).

## Step 1: trial run

Submit from the repository root, because the job runs in the directory it was submitted from and reads the instances from `data/`.

```bash
sbatch --array=0 --export=ALL,EXPERIMENT=main_cvrp,BETAS=50000 scripts/rebuttal/snellius_job.sh
```

This runs the 320 runs of `main_cvrp` at β = 50,000 on one node. Afterwards:

```bash
uv run python -m scripts.rebuttal.run_experiments merge --experiment main_cvrp
uv run python -m scripts.rebuttal.run_experiments compare --experiment main_cvrp
```

`merge` reports the missing runs (here all runs with β > 50,000). `compare` should report that all common runs are equal, and the same number of runs only in the reference. The column `time` in `results_new/main_experiments_cvrp.csv` gives the run times, from which the size of the full jobs follows.

## Step 2: full runs

Submit each experiment, choosing the number of array tasks such that every task finishes within the 12 hours. For example:

```bash
sbatch --array=0-1 --export=ALL,EXPERIMENT=main_pfsp scripts/rebuttal/snellius_job.sh
sbatch --array=0-1 --export=ALL,EXPERIMENT=main_cvrp scripts/rebuttal/snellius_job.sh
sbatch --array=0   --export=ALL,EXPERIMENT=low_variance_pfsp scripts/rebuttal/snellius_job.sh
```

A run whose result file already exists is skipped. A job that hit the time limit or failed can thus be submitted again with the same command, and it continues with the remaining runs. Each result file is written to a temporary file first and then renamed, so an interrupted run never leaves a half-written result.

## Step 3: merge, compare and make the tables

For each experiment:

```bash
uv run python -m scripts.rebuttal.run_experiments merge --experiment main_pfsp
uv run python -m scripts.rebuttal.run_experiments compare --experiment main_pfsp
```

When all experiments are merged, the tables follow from

```bash
uv run python results_rebuttal/analysis/make_tables.py --results-dir results_new --out-dir tables_new
```

and can be compared with the tables made from `results_rebuttal/results_paper/`. To copy the results to your own computer, run on your own computer `scp -r <username>@snellius.surf.nl:DoNotUseExpectationsInSimheuristics/results_new .`

## Where things end up

| Path | Content |
|---|---|
| `runs/<experiment>/<instance>_eps<ε>_beta<β>_seed<seed>_<method>.csv` | one result row per run |
| `results_new/<result file>` | merged results per experiment |
| `slurm-simheuristics-<jobid>_<task>.out` | printed output of each array task, one line per finished run |

`runs/`, `results_new/` and `slurm-*.out` are ignored by git.
