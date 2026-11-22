# Running the experiments on Snellius

This guide explains how to run the experiments of the paper in parallel on Snellius, the Dutch national supercomputer, and how to check that the results equal those in `results/revision/`. It assumes no prior experience with Slurm. The experiments, the runner and its labels are described in the README.

## Overview

`scripts/snellius_job.sh` is a Slurm job script. It asks Snellius for a full compute node and starts `scripts/run_experiments.py run` on it. The other steps run on the login node.

```
sbatch snellius_job.sh  ──>  compute node: run_experiments.py run  ──>  runs/<label>/<experiment>/*.csv, logs/<label>/*.log
login node:                  run_experiments.py status            ──>  progress per experiment
login node:                  run_experiments.py merge             ──>  results_new/<label>/<result file>, results_new/<label>/logs/
login node:                  run_experiments.py compare           ──>  results_new/<label>/compare_<experiment>.txt
login node:                  make_tables.py                       ──>  LaTeX tables
```

| Path | Content |
|---|---|
| `runs/<label>/<experiment>/<instance>_eps<value>_beta<β>_seed<seed>_<method>.csv` | one result row per run |
| `logs/<label>/<start time>_<experiment>_job<job id>_task<k>.log` | log of one array task (see below) |
| `logs/slurm_<job id>_<k>.out` | everything Slurm captured from array task k, including error messages |
| `results_new/<label>/<result file>` | merged results per experiment (written by `merge`) |
| `results_new/<label>/logs/` | copies of the task logs and Slurm output files of the label (written by `merge`) |
| `results_new/<label>/compare_<experiment>.txt` | comparison with `results/revision/` (written by `compare`) |

`runs/`, `results_new/` and `logs/` are ignored by git.

Every result can be traced back to the code and the job that produced it. Each result row records the label, the git commit of the code (`code_version`), the Slurm job, the node and the finishing time. On the cluster the runner only starts if the tracked files have no uncommitted changes, so `code_version` always refers to a commit; commit and push changes before submitting a job. Locally it only warns, and `code_version` then says `with uncommitted changes`.

## Slurm in short

Snellius has login nodes and compute nodes. You log in to a login node (`ssh <username>@snellius.surf.nl`), which is meant for editing, installing and short commands. Heavy computations run on compute nodes, which you request through the scheduler Slurm by submitting a job script with `sbatch`. The job waits in a queue until a node is free and then runs without further interaction.

The `#SBATCH` lines at the top of `snellius_job.sh` are the request.

| Line | Meaning |
|---|---|
| `--partition=rome` | node type: AMD Rome, 128 cores (the alternative `genoa` has 192 cores) |
| `--nodes=1`, `--ntasks=1`, `--cpus-per-task=128` | one full node for one program that uses all 128 cores |
| `--time=12:00:00` | maximum wall-clock time; Slurm stops the job after this |
| `--output=logs/slurm_%A_%a.out` | file for all output, with the job id (`%A`) and the array index (`%a`) |

A job array starts the same script several times as separate jobs, each on its own node. `sbatch --array=0-1` starts two of them, and each takes half of the runs. `--export=ALL,LABEL=repro,EXPERIMENT=main_pfsp` passes environment variables to the job. `LABEL` and `EXPERIMENT` are required; the optional `BETAS` restricts the budgets, for instance for a trial run. The script also sets `OMP_NUM_THREADS=1` and similar variables, which keep numpy from starting extra threads in each run, since the 128 runs already occupy all cores.

Useful commands on the login node.

| Command | Purpose |
|---|---|
| `squeue --me` | your jobs in the queue (`PD` waiting, `R` running) |
| `scancel <job id>` | cancel a job (all array tasks) |
| `sacct -j <job id> --format=JobID,State,Elapsed,MaxRSS,ExitCode` | state, run time, memory use and exit code of a job |
| `accinfo` | remaining budget of your account |

One node per experiment (`--array=0`) is enough. A node runs 128 runs at once, and an experiment cannot finish faster than its longest single run, about 75 minutes for PFSP at β = 200,000. On one Rome node, `main_pfsp` takes about six hours, `skewed_pfsp` three, `low_variance_pfsp` one and a half, `tuning_pfsp` about one, and each CVRP experiment less than an hour. Snellius charges a full node per hour regardless of how many cores are busy, so more nodes per experiment mainly add idle cores.

## Progress and logs

- `squeue --me` shows whether a job is still waiting or running.
- `uv run python -m scripts.run_experiments status --label repro` shows for each experiment how many runs are done and when the last one finished.
- The task log starts with the label, the experiment, the number of runs, the git commit of the code, the node and the job id, and then has one line per finished run with its time stamp, a counter and its run time. It ends with `finished`. `tail -f` on the log follows it live.

The methods themselves log every iteration; the runner suppresses this output, except for errors. If a job stops without `finished` in its log, the reason is in `logs/slurm_<job id>_<k>.out`.

## One-time setup

On the login node:

```bash
git clone git@github.com:kimvandenhouten/DoNotUseExpectationsInSimheuristics.git
cd DoNotUseExpectationsInSimheuristics
curl -LsSf https://astral.sh/uv/install.sh | sh   # installs uv in your home directory
uv sync --frozen                                  # installs Python 3.10 and the exact versions from uv.lock
```

Cloning with `git@github.com:` and pushing from Snellius require an SSH key that GitHub knows. Create one with `ssh-keygen -t ed25519`, add the contents of `~/.ssh/id_ed25519.pub` to GitHub under Settings, SSH and GPG keys, and set your name and email with `git config --global user.name` and `git config --global user.email`.

## Step 1: trial run

Submit from the repository root, because the job runs in the directory it was submitted from and reads the instances from `data/`.

```bash
sbatch --array=0 --export=ALL,LABEL=repro,EXPERIMENT=low_variance_cvrp,BETAS=50000 scripts/snellius_job.sh
```

This runs the 60 runs of `low_variance_cvrp` with β = 50,000, in a few minutes. Afterwards:

```bash
uv run python -m scripts.run_experiments merge --label repro --experiment low_variance_cvrp
uv run python -m scripts.run_experiments compare --label repro --experiment low_variance_cvrp
```

`merge` reports the runs with β > 50,000 as missing. `compare` should report the 60 common runs as equal and the remaining runs as only in the reference.

## Step 2: full runs

Submit each experiment under the same label; the trial runs are then skipped. All experiments can run at the same time, as separate jobs.

```bash
for e in tuning_cvrp tuning_pfsp main_cvrp main_pfsp low_variance_cvrp low_variance_pfsp skewed_cvrp skewed_pfsp \
         small_budget_cvrp small_budget_pfsp; do
    sbatch --array=0 --export=ALL,LABEL=repro,EXPERIMENT=$e scripts/snellius_job.sh
done
```

A job that hit the time limit or failed can be submitted again with the same command, and it continues with the remaining runs. Each result file is written to a temporary file first and then renamed, so an interrupted run never leaves a half-written result.

## Step 3: merge, compare and make the tables

When `status` shows all runs as done:

```bash
for e in tuning_cvrp tuning_pfsp main_cvrp main_pfsp low_variance_cvrp low_variance_pfsp skewed_cvrp skewed_pfsp \
         small_budget_cvrp small_budget_pfsp; do
    uv run python -m scripts.run_experiments merge --label repro --experiment $e
    uv run python -m scripts.run_experiments compare --label repro --experiment $e
done
uv run python -m scripts.make_tables --results-dir results_new/repro --out-dir tables_repro
```

Each `compare` report in `results_new/repro/` should state that all runs are equal, and the tables in `tables_repro/` then equal those of the paper.

## Committing results

This is only needed when results change, for example after a change to the code that is meant to change them. The results in the paper are the merged CSVs in `results/revision/`, together with the logs of the jobs that produced them. Copy the new CSVs and the new logs over the old ones, remove the logs of runs that are no longer in the CSVs, and commit:

```bash
git pull
cp results_new/<label>/<result file> results/revision/
cp results_new/<label>/logs/<new log files> results/revision/logs/
git add results/revision
git commit -m "..."
git push
```

The individual run files in `runs/` are not committed, since the merged CSVs contain the same rows. Run `git pull` on your own computer afterwards.
