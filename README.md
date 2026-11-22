# Do Not Blindly Use Expectations in Simheuristics

Code and results of the paper "Do Not Blindly Use Expectations in Simheuristics". A simheuristic solves a stochastic combinatorial optimization problem (SCOP) by letting a metaheuristic optimize a deterministic version of it (DCOP) and simulating promising solutions. Usually the DCOP replaces every random parameter by its expected value. The paper proposes to switch between DCOPs with different quantiles of the parameters instead, and compares this with simheuristics based on the expected value.

The two problems in the paper are

- the capacitated vehicle routing problem with uncertain customer demands (CVRP), and
- the permutation flow shop scheduling problem with uncertain processing times and tardiness minimization (PFSP).

The metaheuristic is ALNS, using an adjusted version of the [ALNS package](https://alns.readthedocs.io/en/latest/index.html).

## Repository layout

```
src/                     problems, ALNS solvers and simheuristics (see "Code overview" below)
configs/                 hyperparameters of the methods; skewness_configs.py for the geometric distributions
data/                    the instances of the paper: CMT1, CMT2 (CVRP) and tai50_20_1, tai50_20_8 with deadlines (PFSP)
scripts/
├── run_experiments.py   runs and merges all experiments of the paper
├── make_tables.py       makes the tables of the paper from the merged results
└── snellius_job.sh      Slurm job script for the Snellius cluster
docs/snellius.md         running the experiments on Snellius
results/revision/        the results in the paper: one CSV per experiment, and the logs of the runs
```

## Installation

The project uses [uv](https://github.com/astral-sh/uv) and Python 3.10. `--frozen` installs the exact package versions in `uv.lock`.

```bash
git clone https://github.com/kimvandenhouten/DoNotUseExpectationsInSimheuristics.git
cd DoNotUseExpectationsInSimheuristics
uv sync --frozen --all-extras --all-groups
```

## Reproducing the paper

| `--experiment` | Experiment | Runs |
|---|---|---|
| `tuning_cvrp`, `tuning_pfsp` | preliminary check of η and τ, on seeds 1, 2 and 3 (appendix) | 90 each |
| `main_cvrp`, `main_pfsp` | uniform distributions with ε ∈ {0.5, 1}; the six methods and the single-p strategies | 1,280 each |
| `low_variance_cvrp`, `low_variance_pfsp` | uniform distributions with ε = 0.25; the six methods | 240 each |
| `skewed_cvrp`, `skewed_pfsp` | nominal value plus a geometric distribution with λ = 0.1; the six methods | 240 each |
| `small_budget_cvrp`, `small_budget_pfsp` | as `main_cvrp` and `main_pfsp`, with β ∈ {1,000, 5,000, 10,000}; the six methods | 360 each |

All experiments except the preliminary check use seeds 20, 30, 2210, 98 and 32 and two instances per problem, and all except the small-budget experiments use budgets β ∈ {50,000, 100,000, 150,000, 200,000}. They use η = 50 and τ = 50, except τ = 100 for `restart`, as chosen from the preliminary check (`ETA`, `TAU` and `TAU_RESTART` in the runner).

The following commands run all experiments, merge them and make the tables:

```bash
for e in tuning_cvrp tuning_pfsp main_cvrp main_pfsp low_variance_cvrp low_variance_pfsp skewed_cvrp skewed_pfsp \
         small_budget_cvrp small_budget_pfsp; do
    uv run python -m scripts.run_experiments run --label repro --experiment $e
    uv run python -m scripts.run_experiments merge --label repro --experiment $e
    uv run python -m scripts.run_experiments compare --label repro --experiment $e
done
uv run python -m scripts.make_tables --results-dir results_new/repro --out-dir tables_repro
```

`compare` checks every run against `results/revision/` and writes a report to `results_new/repro/`. The runs are deterministic: every run is seeded through its own configuration, so its result does not depend on the machine, the order of the runs or the number of parallel workers. `make_tables` applied to `results/revision/` (its default) gives the tables of the paper.

All experiments together take about 1,000 core-hours, mostly PFSP, and are meant for a cluster; see [docs/snellius.md](docs/snellius.md) for Snellius with Slurm. The code behind the results of the first submission of the paper is at the tag `results-first-submission`.

### Quick trial

This takes a few minutes and compares the runs with the results in the paper:

```bash
uv run python -m scripts.run_experiments run --label test --experiment low_variance_cvrp --betas 50000 --workers 8
uv run python -m scripts.run_experiments merge --label test --experiment low_variance_cvrp
uv run python -m scripts.run_experiments compare --label test --experiment low_variance_cvrp
```

`merge` reports the runs with a larger budget as missing, and `compare` reports the 60 runs with β = 50,000 as equal.

## The runner

`scripts/run_experiments.py` has four commands, each with `--label` and, except `status`, `--experiment`.

- `run` executes the runs of an experiment that have no result file yet, `--workers` at a time, with one result file per run. `--betas` restricts the budgets.
- `status` shows for each experiment how many of its runs are done.
- `merge` collects the result files of an experiment into one CSV in `results_new/<label>/`.
- `compare` compares that CSV run by run with the CSV in `--reference-dir`, by default `results/revision/`.

A label is a name you choose for a set of runs. Its run files, merged results and logs go to `runs/<label>/`, `results_new/<label>/` and `logs/<label>/`, so sets of runs with different code versions or purposes stay apart. Repeating a command with the same label skips the runs that already have a result file, so an interrupted set can be resumed.

Each row of a result CSV is one run, with its budget `beta`, `seed`, `instance`, `eta`, `tau`, noise parameter `var_factor` (ε, or λ for the skewed experiments), `method`, `strategy`, and the cost `best_scop` of the returned solution in the final evaluation. `method` is the class used: `adaptive` (for `quantile`, `adaptive`, `mean` and the single-p strategies, told apart by `strategy`), `dcop`, `standard` or `random_restart` (the method `restart`, whose `strategy` is `mean`). The last columns record the label, the git commit of the code, the Slurm job, the node and the finishing time.

## Terms

The code follows the notation of the paper.

- SCOP: minimizing the expected cost E[f(X, π)] over solutions π, where X are the random parameters (demands or processing times).
- DCOP: the SCOP with every parameter replaced by a deterministic representation, the expected value or a p-quantile. ALNS optimizes a DCOP.
- p-strategy: the representation a DCOP uses, the expected value or a p-quantile with p ∈ {0.1, ..., 0.9, 1} (p = 1 is implemented as p = 0.9999, the maximum of the support).
- η: the number of scenarios in a short simulation, which estimates the SCOP cost of a solution.
- τ: the number of ALNS iterations without a new best DCOP solution after which a search with one p-strategy stops.
- β: the budget, counted in cost evaluations: one per ALNS iteration and η per short simulation. The final evaluation of the returned solution with 5,000 independent scenarios is not counted.
- ε: the noise level of the uniform distributions. A parameter with nominal value a is uniform on the integers from round(a − ε√a) to round(a + ε√a), and at least 0.
- λ: the success probability of the geometric distributions in the skewness experiments, where a parameter is a + Z with Z geometric.

## Code overview

A problem (`src/problems/`) holds the instance, the distribution of the random parameters and the representation currently in use. A solver (`src/solvers/`) runs ALNS on the DCOP with that representation. A simheuristic (`src/simheuristics/`) decides which representation the solver uses, which solutions are simulated and which solution is returned. `src/simheuristic.py` contains their common part: the short simulations with common random numbers and the final evaluation.

| Method in the paper | Class | Configuration (`configs/`) |
|---|---|---|
| `quantile` | `AdaptiveSimHeuristic` | `base_config_quantile`: all p-strategies, selected uniformly at random (a Roulette Wheel whose weights stay equal) |
| `adaptive` | `AdaptiveSimHeuristic` | `base_config_adaptive`: all p-strategies, Roulette Wheel selection (`src/select/`) |
| `mean` and single p | `AdaptiveSimHeuristic` | `base_config_adaptive` with one p-strategy |
| `dcop` | `DCOPSimHeuristic` | ALNS with the expected value for the whole budget, no simulation during the search |
| `standard` | `StandardSimHeuristic` | ALNS with the expected value; every new best DCOP solution is simulated |
| `restart` | `RandomRestartSimHeuristic` | ALNS with the expected value, from a new random solution in every outer iteration |

`AdaptiveSimHeuristic` follows Algorithm 2 of the paper. It starts with the expected value and simulates the initial solution. In every outer iteration, ALNS runs until τ iterations pass without a new best DCOP solution; that solution is simulated if it changed since its last simulation and kept if its estimated SCOP cost is the best so far. The selection scheme is then updated and the next p-strategy is selected, until the budget is used. The returned solution is evaluated with 5,000 scenarios. The ALNS state is kept between outer iterations; only the representation changes.

## Development

Formatting and type checks run with [pre-commit](https://pre-commit.com/) (ruff, mypy), also in the GitHub CI:

```bash
uv run pre-commit install
uv run pre-commit run --all-files
```
