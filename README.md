# Quantile-Simheuristics

This repository contains the implementation of the algorithms described in the paper "Do not use expectations in Simheuristics". Simheuristics are a class of optimization algorithms that combine simulation and heuristics to solve stochastic combinatorial optimization problems.

## Description
Note that we use ALNS-based metaheuristics using (adjusted) implementations from https://alns.readthedocs.io/en/latest/index.html.

The stochastic optimization problems that are included in this library are:
 - Capacitated vehicle routing problem with uncertain demand.
 - Stochastic permutation flowshop scheduling problem with uncertain processing times and tardiness minimization.

## Terms

The code follows the notation of the paper.

- SCOP: the stochastic combinatorial optimization problem, minimizing the expected cost E[f(X, π)] over solutions π, where X are the random parameters (demands or processing times).
- DCOP: a deterministic version of the SCOP, in which every parameter is replaced by a deterministic representation, such as its mean or its p-quantile. The metaheuristic (ALNS) optimizes a DCOP.
- p-strategy: the representation a DCOP uses, the mean or a p-quantile with p ∈ {0.1, ..., 0.9, 1} (p = 1 is implemented as p = 0.9999, the maximum of the support).
- η: the number of scenarios in a short simulation, which estimates the SCOP cost of a solution.
- τ: the number of ALNS iterations without a new best DCOP solution after which a search with one p-strategy stops.
- β: the total budget, counted in cost evaluations: one per ALNS iteration and η per short simulation. The final evaluation of the returned solution with 5,000 scenarios is not counted.
- ε: the variance level of the uniform distributions. A parameter with nominal value a is uniform on the integers from round(a − ε√a) to round(a + ε√a), and at least 0.
- λ: the success probability of the geometric distributions in the skewness experiments, where a parameter is a + Z with Z geometric, so that its mean is a + 1/λ.

## Code overview

Three layers work together. A **problem** holds the instance data, the distribution of the uncertain parameters and the deterministic representation currently in use. A **solver** runs ALNS on the DCOP, i.e. on the problem with that representation. A **simheuristic** decides which representation the solver uses, when a solution is simulated, and which solution is returned.

```
src/
├── problem.py                          Problem: base class (interface below)
├── problems/
│   ├── cvrp_problem.py                 CVRPProblem: uncertain customer demands
│   └── pfsp_problem.py                 PFSPTardinessProblem: uncertain processing times
├── solver.py                           Solver: base class
├── solvers/
│   ├── cvrp_solver.py                  CVRPSolver: nearest-neighbour start, destroy/repair operators
│   ├── pfsp_solver.py                  PFSPSolver: NEH start, destroy/repair operators
│   ├── ALNS.py                         adjusted ALNS loop (iterate_adjusted), continues from a given current and best solution
│   └── Statistics.py                   per-iteration log (objectives, runtimes, operator outcomes); filled but not returned by iterate_adjusted
├── stop/
│   └── NoImprovement.py                inner-loop stop: τ iterations without a new best DCOP solution, or budget used
├── simheuristic.py                     BaseSimHeuristicSolver: common random numbers, short and long simulation
├── simheuristics/                      one class per method (see table below)
│   ├── adaptive_simheuristic.py        AdaptiveSimHeuristic
│   ├── dcop_simheuristic.py            DCOPSimHeuristic
│   ├── standard_simheuristic.py        StandardSimHeuristic
│   └── random_restart_simheuristic.py  RandomRestartSimHeuristic
├── select/                             strategy selection for AdaptiveSimHeuristic
│   ├── SelectionScheme.py              StrategySelectionScheme: base class
│   ├── RouletteWheel.py                used in the paper
│   ├── RandomSelect.py, AlphaUCB.py    alternatives, not used in the paper
│   └── Outcome.py                      outcome of an outer iteration (new best SCOP, new best DCOP, no improvement)
└── utils.py                            logging setup (reads pyproject.toml)
configs/
├── base_configs.py                     hyperparameters per method, uniform distributions
└── skewness_configs.py                 same, geometric distributions (skewness experiments)
scripts/
├── run_experiments.py                  runs all experiments of the paper in parallel, one result file per run
└── snellius_job.sh                     job script for the Snellius cluster (docs/snellius.md)
results/
├── results_paper/                      collected results of the paper's experiments
├── tuning/, small_budgets/             tuning runs and small-budget runs
└── analysis/                           create_table_*.py: tables of the paper (run from the repository root)
results_rebuttal/
├── results_paper/                      results/results_paper/ with the restart runs merged in
├── random_restart/                     raw restart runs, one CSV per script run
└── analysis/                           create_table_*.py including restart
data/                                   CVRP (CMT*.vrp) and PFSP (tai50_20_*) instances
```

A problem class provides `set_deterministic_representation` (sets the parameter values the DCOP uses, mean or p-quantile), `sampling` (draws one scenario), `simulate` (evaluates a solution in a scenario) and `random_solution` (used by `restart`). Short simulations use η scenarios and count towards the budget; the final long simulation uses 5,000 scenarios and does not.

### Methods and their classes

| Method in the paper | Class | Configuration |
|---|---|---|
| `quantile` | `AdaptiveSimHeuristic` | `base_config_quantile`: all strategies (mean and p = 0.1, ..., 1), selected uniformly at random |
| `adaptive` | `AdaptiveSimHeuristic` | `base_config_adaptive`: same strategies, Roulette Wheel selection |
| `mean` and single-p strategies | `AdaptiveSimHeuristic` | `base_config_adaptive` with one strategy (`["mean"]` or `[p]`) |
| `dcop` | `DCOPSimHeuristic` | Full budget on ALNS with the mean, one simulation at the end |
| `standard` | `StandardSimHeuristic` | ALNS with the mean; every new best DCOP solution is simulated |
| `restart` | `RandomRestartSimHeuristic` | ALNS with the mean from a new random solution in every outer iteration |

### One run of `AdaptiveSimHeuristic`

1. Set the representation of the first strategy and simulate the initial solution.
2. Run ALNS until τ = 50 iterations pass without a new best DCOP solution (`run_solver_max_iters_no_improv`).
3. Simulate the best DCOP solution found by ALNS and keep it if its simulated SCOP value is the best so far.
4. Update the strategy scores, select the next strategy and set its representation. Repeat from step 2 until the budget β is used.
5. Simulate the best SCOP solution with 5,000 scenarios and return that value.

The ALNS state (current solution, best DCOP solution, temperature, operator weights) is kept between outer iterations; only the representation changes. Because `objective()` reads the current representation, all stored solutions are evaluated under the new p as soon as it is set. The budget counts one unit per ALNS iteration and η units per short simulation.

# Installation and reproducing our results
## Installation with uv

We make use of uv (https://github.com/astral-sh/uv) for the installation and testing. `--frozen` installs the exact versions in `uv.lock`.

`git clone https://github.com/kimvandenhouten/DoNotUseExpectationsInSimheuristics.git`

`cd DoNotUseExpectationsInSimheuristics`

`uv sync --frozen --all-extras --all-groups`

## Before committing / pushing

We make use of pre-commit (https://pre-commit.com/) for formatting of our files.

`uv run pre-commit install`

`uv run pre-commit run --all-files`

## Running the experiments

`scripts/run_experiments.py` runs the experiments behind the results tables of the paper (main, low-variance and skewness experiments, each including `restart`) and the preliminary check of η and τ in parallel, with one result file per run, and merges these into the result CSVs. Its run grids are those of the paper (`docs/snellius.md`). The code behind the results of the first submission is at the tag `results-first-submission`.

The option `--experiment` selects one of these experiments; `docs/snellius.md` lists their run grids.

| `--experiment` | Experiment |
|---|---|
| `main_cvrp`, `main_pfsp` | main experiments, uniform distributions with ε ∈ {0.5, 1}; the six methods and the single-p strategies |
| `low_variance_cvrp`, `low_variance_pfsp` | lower variance, uniform distributions with ε = 0.25; the six methods |
| `skewed_cvrp`, `skewed_pfsp` | skewness, nominal value plus a geometric distribution with λ = 0.1; the six methods |
| `tuning_cvrp`, `tuning_pfsp` | preliminary check of η and τ (see below) |

Before the other experiments, `tuning_cvrp` and `tuning_pfsp` check the simulation budget η and the stopping parameter τ, on seeds 1, 2 and 3, which the other experiments do not use. One of the two is varied over {10, 50, 100, 200} with the other at 50: η for `mean`, and τ for `mean`, `quantile` and `restart`. The other experiments use the values `ETA`, `TAU` and `TAU_RESTART` in the runner, which are set based on this check: η = 50 and τ = 50, except for `restart`, where τ sets how often the search restarts from a random solution and τ = 100.

The full experiments take about 1,000 core-hours, mostly PFSP, and are meant for a cluster (`docs/snellius.md`). Locally, `--betas 50000` limits a run to the smallest budget, for instance for a trial.

A quick trial, which takes a few minutes:

`uv run python -m scripts.run_experiments run --label test --experiment tuning_cvrp --betas 50000 --workers 8`

The commands of the runner:

- `run --label test --experiment main_cvrp --workers 8` runs the runs of an experiment that have no result file yet, 8 at a time.
- `status --label test` shows for each experiment how many of its runs are done.
- `merge --label test --experiment main_cvrp` collects the result files of an experiment into one CSV in `results_new/test/`.
- `compare --label test --experiment main_cvrp` compares the merged results run by run with a reference, by default the results of the first submission in `results_rebuttal/results_paper/`; these only match for the code at the tag `results-first-submission`. With `--reference-dir results_new/<label>` it compares two sets of runs, for example from two machines.

The tables of the paper are made from the merged results of a label:

`uv run python results_rebuttal/analysis/make_tables.py --results-dir results_new/test --out-dir tables_test`

Every set of runs gets a label, a name you choose, for example `test` for a trial or `revision` for the runs of the paper. The run files, merged results and logs of a label go to `runs/<label>/`, `results_new/<label>/` and `logs/<label>/`, so sets of runs with different code versions or purposes stay apart. Repeating a command with the same label skips the runs that already have a result file, so an interrupted set can be resumed. Each result row also records the label, the git commit of the code, the Slurm job, the node and the finishing time.

See [docs/snellius.md](docs/snellius.md) for running them on the Snellius cluster with Slurm.
