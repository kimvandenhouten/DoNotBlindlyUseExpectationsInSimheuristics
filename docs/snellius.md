# Running the experiments on Snellius

This guide explains how to run the experiments of the paper in parallel on Snellius, the Dutch national supercomputer, and how to check that the results equal the published ones. It assumes no prior experience with Slurm.

## Overview

Two files do the work.

- `scripts/rebuttal/run_experiments.py` is a Python runner with four subcommands.
  - `run` executes the runs of one experiment in parallel and writes one small CSV per run.
  - `status` counts per experiment how many runs are done, also while a job is running.
  - `merge` collects the run files into one CSV per experiment, in the same format as the published results in `results_rebuttal/results_paper/`, and copies the logs of the label next to it.
  - `compare` matches the merged CSV row by row with the published CSV, reports every run whose cost differs and saves this report next to the merged CSV.
- `scripts/rebuttal/snellius_job.sh` is a Slurm job script. It asks Snellius for a full compute node and starts `run_experiments.py run` on it.

The runner works the same on a laptop, so it can be tried locally first (see the README).

```
sbatch snellius_job.sh  ──>  compute node(s): run_experiments.py run    ──>  runs/<label>/<experiment>/*.csv, logs/<label>/*.log
login node:                  run_experiments.py status                 ──>  progress per experiment
login node:                  run_experiments.py merge                  ──>  results_new/<label>/<result file>, results_new/<label>/logs/
login node:                  run_experiments.py compare                ──>  results_new/<label>/compare_<experiment>.txt
login node:                  results_rebuttal/analysis/make_tables.py  ──>  LaTeX tables
```

## Labels

Every set of runs gets a label, passed as `LABEL` to the job script and as `--label` to the runner. All files of a label go into their own folders, so runs of different code versions never mix.

| Path | Content |
|---|---|
| `runs/<label>/<experiment>/<instance>_eps<value>_beta<β>_seed<seed>_<method>.csv` | one result row per run |
| `logs/<label>/<start time>_<experiment>_job<job id>_task<k>.log` | log of one array task (see below) |
| `logs/slurm_<job id>_<k>.out` | everything Slurm captured from array task k, including error messages |
| `results_new/<label>/<result file>` | merged results per experiment (written by `merge`) |
| `results_new/<label>/logs/` | copies of the task logs and Slurm output files of the label (written by `merge`) |
| `results_new/<label>/compare_<experiment>.txt` | comparison with the published results (written by `compare`) |

`results_new/<label>/` thus holds everything needed to trace the results of a label. A run whose result file exists is skipped. Within a label this makes resubmitting after a time-out safe; a new code version therefore needs a new label. For the revision we use `verify` (unchanged code, compared with the published results) and `revision` (the final re-run with the corrected code). Local checks can use any other label, such as `test`.

`runs/`, `results_new/` and `logs/` are ignored by git. Results that belong to the paper are copied to `results/` and committed there (see the last section).

## Traceability

Every result can be traced back to the code and the job that produced it.

- Each result row has, after the columns of the published results, the columns `label`, `code_version` (the git commit), `slurm_job`, `host` and `finished_at`. `slurm_job` leads to the task log and the Slurm output file of that job.
- On the cluster the runner only starts if the tracked files have no uncommitted changes, so `code_version` always refers to a commit. Commit and push changes before submitting a job. Locally it only warns, and `code_version` then says `with uncommitted changes`.

## Experiments

Each experiment corresponds to one result CSV and to the tables built from it. The run grids are those of the paper: every combination of seed, instance, distribution parameter, budget β ∈ {50,000, 100,000, 150,000, 200,000} and method, with η = 50 and τ = 50. The CVRP instances are CMT1 and CMT2, the PFSP instances tai50_20_1 and tai50_20_8 with deadlines (`data/`). The preliminary check of η and τ (`tuning_*`) uses one instance per problem (CMT1, tai50_20_1), β ∈ {50,000, 200,000} and its own seeds 1, 2 and 3, which the other experiments do not use, and varies η or τ over {10, 50, 100, 200} with the other at 50: η for `mean`, since it sets the simulation budget per solution in the same way for all methods, and τ for `mean`, `quantile` and `restart`, since it also sets how often `quantile` switches between p-strategies and how often `restart` restarts. Run it before the other experiments, since η and τ are chosen from its results; the other experiments use η = τ = 50 unless the check shows a clearly better value.

| `--experiment` | Problem and distributions | Seeds | Parameter (`var_factor`) | Methods | Runs | Result file |
|---|---|---|---|---|---|---|
| `main_cvrp` | CVRP, uniform demands | 20, 30, 2210, 98, 32 | ε ∈ {0.5, 1} | 6 methods + single p = 0.1, ..., 1 | 1,280 | `main_experiments_cvrp.csv` |
| `main_pfsp` | PFSP, uniform processing times | 20, 30, 2210, 98, 32 | ε ∈ {0.5, 1} | 6 methods + single p = 0.1, ..., 1 | 1,280 | `main_experiments_pfsp.csv` |
| `low_variance_cvrp` | CVRP, uniform demands | 20, 30, 2210, 98, 32 | ε = 0.001 | 6 methods | 240 | `experiments_low_variance_cvrp.csv` |
| `low_variance_pfsp` | PFSP, uniform processing times | 20, 30, 2210, 98, 32 | ε = 0.001 | 6 methods | 240 | `experiments_low_variance_pfsp.csv` |
| `skewed_cvrp` | CVRP, nominal demand + geometric | 20, 30, 2210, 98, 32 | λ = 0.1 | 6 methods | 240 | `experiments_skewed_cvrp.csv` |
| `skewed_pfsp` | PFSP, nominal processing time + geometric | 20, 30, 2210, 98, 32 | λ = 0.1 | 6 methods | 240 | `experiments_skewed_pfsp.csv` |
| `tuning_cvrp` | CVRP CMT1, uniform demands | 1, 2, 3 | ε = 1 | η for `mean`, τ for `mean`, `quantile` and `restart` (15 settings) | 90 | `tuning_cvrp.csv` |
| `tuning_pfsp` | PFSP tai50_20_1, uniform processing times | 1, 2, 3 | ε = 1 | η for `mean`, τ for `mean`, `quantile` and `restart` (15 settings) | 90 | `tuning_pfsp.csv` |

The six methods are `quantile`, `adaptive`, `mean`, `dcop`, `standard` and `restart`. In the skewness experiments, λ is the success probability of the geometric distribution (appendix of the paper), and `quantile` and `adaptive` use the mean and p = 0.1, ..., 0.9, since the 1-quantile of a geometric distribution is unbounded. `build_config` in the runner sets the configuration of each run as the original scripts do, with the outer acceptance `hill_climbing` from `configs/` in all experiments. The published main experiments ran `adaptive`, `mean` and the single-p strategies with a different outer acceptance (accept only strictly better solutions, drawing a random number otherwise); the code that reproduces the published results exactly is tagged `results-first-submission`.

Every run gets its seed from its own configuration. Results therefore do not depend on the order of the runs or on how many run at the same time.

## Slurm in short

Snellius has login nodes and compute nodes. You log in to a login node (`ssh <username>@snellius.surf.nl`), which is meant for editing, installing and short commands. Heavy computations run on compute nodes, which you request through the scheduler Slurm by submitting a job script with `sbatch`. The job waits in a queue until a node is free and then runs without further interaction.

The `#SBATCH` lines at the top of `snellius_job.sh` are the request.

| Line | Meaning |
|---|---|
| `--partition=rome` | node type: AMD Rome, 128 cores (the alternative `genoa` has 192 cores) |
| `--nodes=1`, `--ntasks=1`, `--cpus-per-task=128` | one full node for one program that uses all 128 cores |
| `--time=12:00:00` | maximum wall-clock time; Slurm stops the job after this |
| `--output=logs/slurm_%A_%a.out` | file for all output, with the job id (`%A`) and the array index (`%a`) |

A job array starts the same script several times as separate jobs, each on its own node. `sbatch --array=0-1` starts two of them. Slurm gives each one the variables `SLURM_ARRAY_TASK_ID` (0 or 1) and `SLURM_ARRAY_TASK_COUNT` (2). The script passes these to the runner, which sorts the runs by budget (longest first) and lets task k take every n-th run. With `--array=0-1` each node thus does half of the runs, and the large and small budgets are spread evenly. `--workers "$SLURM_CPUS_PER_TASK"` runs 128 runs at the same time on each node.

`--export=ALL,LABEL=verify,EXPERIMENT=main_pfsp` passes environment variables to the job. `LABEL` and `EXPERIMENT` are required; the optional `BETAS` restricts the budgets, for instance for a trial run.

The script also sets `OMP_NUM_THREADS=1` and similar environment variables, which keep numpy from starting extra threads in each run, since the 128 runs already occupy all cores.

Useful commands on the login node.

| Command | Purpose |
|---|---|
| `squeue --me` | your jobs in the queue (`PD` waiting, `R` running) |
| `scancel <job id>` | cancel a job (all array tasks) |
| `sacct -j <job id> --format=JobID,State,Elapsed,MaxRSS,ExitCode` | state, run time, memory use and exit code of a job |
| `accinfo` | remaining budget of your account |

### How many nodes

Use one node per experiment (`--array=0`) and submit all experiments at once; they then run at the same time as separate jobs. A node runs 128 runs at once, and an experiment cannot finish faster than its longest single run, about 50 minutes for PFSP at β = 200,000. The paper reports 121 hours of sequential computation for the main PFSP table and 56 hours for the main CVRP table, which on 128 cores comes down to one to two hours per experiment. More nodes would hardly shorten this but leave more cores idle while the last runs finish, and Snellius charges a full node per hour regardless of how many cores are busy. Use `--array=0-1` only if the trial run shows that an experiment would come close to the 12-hour limit on one node, which is most likely for `main_pfsp` with its 1,280 runs.

## Progress and logs

There are three ways to follow a job.

- `squeue --me` shows whether the job is still waiting or running.
- `uv run python -m scripts.rebuttal.run_experiments status --label verify` shows for each experiment how many runs are done and when the last one finished.
- The task log `logs/<label>/<start time>_<experiment>_job<job id>_task<k>.log` starts with the label, the experiment, the number of runs, the git commit of the code, the node and the job id, and then has one line per finished run with its time stamp, a counter and its run time, for example `2026-11-20 14:03:12 [183/512] wrote runs/verify/main_pfsp/... (412 s)`. It ends with `finished`. `tail -f` on the log follows it live.

The methods themselves log every iteration; the runner suppresses this output, except for errors. If a job stops without `finished` in its log, the reason is in `logs/slurm_<job id>_<k>.out`.

## One-time setup

On the login node:

```bash
git clone git@github.com:<owner>/DoNotUseExpectationsInSimheuristics.git
cd DoNotUseExpectationsInSimheuristics
curl -LsSf https://astral.sh/uv/install.sh | sh   # installs uv in your home directory
uv sync --frozen                                  # installs Python 3.10 and the exact versions from uv.lock
```

`--frozen` installs the versions in `uv.lock` without updating them. This matters because the results depend on the numpy version (1.26.4).

Cloning with `git@github.com:` and pushing from Snellius require an SSH key that GitHub knows. Create one with `ssh-keygen -t ed25519`, add the contents of `~/.ssh/id_ed25519.pub` to GitHub under Settings, SSH and GPG keys, and set your name and email with `git config --global user.name` and `git config --global user.email`.

## Step 1: trial run

Submit from the repository root, because the job runs in the directory it was submitted from and reads the instances from `data/`.

```bash
sbatch --array=0 --export=ALL,LABEL=verify,EXPERIMENT=main_cvrp,BETAS=50000 scripts/rebuttal/snellius_job.sh
```

This runs the 320 runs of `main_cvrp` at β = 50,000 on one node. Afterwards:

```bash
uv run python -m scripts.rebuttal.run_experiments merge --label verify --experiment main_cvrp
uv run python -m scripts.rebuttal.run_experiments compare --label verify --experiment main_cvrp
```

`merge` reports the missing runs (here all runs with β > 50,000). `compare` should report that all common runs are equal, and the remaining runs as only in the reference. The run times are in the task log and in the column `time` of the merged CSV, and `sacct` shows the memory use (the node has 2 GiB per core).

## Step 2: full runs

Submit each experiment under the same label; the trial runs are then skipped.

```bash
for experiment in main_cvrp main_pfsp low_variance_cvrp low_variance_pfsp skewed_cvrp skewed_pfsp; do
    sbatch --array=0 --export=ALL,LABEL=verify,EXPERIMENT=$experiment scripts/rebuttal/snellius_job.sh
done
```

A job that hit the time limit or failed can be submitted again with the same command, and it continues with the remaining runs. Each result file is written to a temporary file first and then renamed, so an interrupted run never leaves a half-written result.

## Step 3: merge, compare and make the tables

For each experiment:

```bash
uv run python -m scripts.rebuttal.run_experiments merge --label verify --experiment main_pfsp
uv run python -m scripts.rebuttal.run_experiments compare --label verify --experiment main_pfsp
```

When all experiments are merged, the tables follow from

```bash
uv run python results_rebuttal/analysis/make_tables.py --results-dir results_new/verify --out-dir tables_verify
```

and can be compared with the tables made from `results_rebuttal/results_paper/`.

## Committing results

Results are committed from Snellius, per label, as the folder `results_new/<label>/` after `merge` and `compare` have been run for all experiments. The individual run files in `runs/` are not committed, since the merged CSVs contain the same rows.

| Label | Committed | Folder |
|---|---|---|
| `verify` | logs and comparison reports; the merged CSVs would duplicate the published results | `results/verify/` |
| `revision` | everything: merged CSVs, logs and reports | `results/revision/` |

For example, for the final runs:

```bash
git pull
cp -r results_new/revision results/revision
git add results/revision
git commit -m "Add results of the revision runs"
git push
```

and for the verification:

```bash
mkdir -p results/verify && cp -r results_new/verify/logs results_new/verify/compare_*.txt results/verify/
```

Run `git pull` on your own computer afterwards. When commits are made both on Snellius and elsewhere, pull before you start working on either.
