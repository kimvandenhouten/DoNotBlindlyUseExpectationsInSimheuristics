"""
Runs the experiments of the paper in parallel, one result file per run, and merges them into the result CSVs.

The run grids and configurations are those behind the results tables of the paper (main experiments, low variance,
skewness, each including restart). Each run is seeded through its own configuration, so results do not depend on the
order or the number of parallel workers.

Usage:
    python -m scripts.rebuttal.run_experiments run --experiment main_cvrp --out-dir runs --workers 8
    python -m scripts.rebuttal.run_experiments merge --experiment main_cvrp --out-dir runs --results-dir results_new
    python -m scripts.rebuttal.run_experiments compare --experiment main_cvrp --results-dir results_new \
        --reference-dir results_rebuttal/results_paper

For results identical to the published ones, numpy must not use AVX-512 (see README):
    NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"
"""

import argparse
import copy
import os
import time
from multiprocessing import Pool
from typing import Dict, List, Tuple, Union

import pandas as pd

from configs import base_configs, skewness_configs
from src.problems.cvrp_problem import CVRPProblem
from src.problems.pfsp_problem import PFSPTardinessProblem
from src.simheuristics.adaptive_simheuristic import AdaptiveSimHeuristic
from src.simheuristics.dcop_simheuristic import DCOPSimHeuristic
from src.simheuristics.random_restart_simheuristic import RandomRestartSimHeuristic
from src.simheuristics.standard_simheuristic import StandardSimHeuristic
from src.solvers.cvrp_solver import CVRPSolver
from src.solvers.pfsp_solver import PFSPSolver

SEEDS_CVRP = [20, 30, 2210, 98, 32]
SEEDS_PFSP = [20, 30]
INSTANCES = {"cvrp": ["CMT1", "CMT2"], "pfsp_tardiness": ["tai50_20_1_deadlines", "tai50_20_8_deadlines"]}
BETAS = [50000, 100000, 150000, 200000]
SINGLE_STRATEGIES: List[object] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
METHODS = ["quantile", "adaptive", "mean", "dcop", "standard", "restart"]
ETA = 50

# The main experiments of the paper used the outer acceptance below for the adaptive configuration; the low-variance
# and skewness experiments used hill climbing, as in the configs.
WORSE_ACCEPT = {"accept_simheuristic": "worse_accept", "accept_simheuristic_kwargs": {"start_prob": 0, "end_prob": 0, "step": 0}}

EXPERIMENTS: Dict[str, dict] = {
    "main_cvrp": {"problem": "cvrp", "seeds": SEEDS_CVRP, "noise": [0.5, 1], "strategies": METHODS + SINGLE_STRATEGIES},
    "main_pfsp": {"problem": "pfsp_tardiness", "seeds": SEEDS_PFSP, "noise": [0.5, 1], "strategies": METHODS + SINGLE_STRATEGIES},
    "low_variance_cvrp": {"problem": "cvrp", "seeds": SEEDS_CVRP, "noise": [0.001], "strategies": METHODS},
    "low_variance_pfsp": {"problem": "pfsp_tardiness", "seeds": SEEDS_PFSP, "noise": [0.001], "strategies": METHODS},
    "skewed_cvrp": {"problem": "cvrp", "seeds": SEEDS_CVRP, "noise": [0.1], "strategies": METHODS, "skewed": True},
    "skewed_pfsp": {"problem": "pfsp_tardiness", "seeds": SEEDS_PFSP, "noise": [0.1], "strategies": METHODS, "skewed": True},
}
for _name in ["main_cvrp", "main_pfsp"]:
    EXPERIMENTS[_name]["adaptive_overrides"] = WORSE_ACCEPT

# File names of the merged results, as read by results_rebuttal/analysis/make_tables.py
RESULT_FILES = {
    "main_cvrp": "main_experiments_cvrp.csv",
    "main_pfsp": "main_experiments_pfsp.csv",
    "low_variance_cvrp": "experiments_low_variance_cvrp.csv",
    "low_variance_pfsp": "experiments_low_variance_pfsp.csv",
    "skewed_cvrp": "experiments_skewed_cvrp.csv",
    "skewed_pfsp": "experiments_skewed_pfsp.csv",
}
KEYS = ["instance", "seed", "var_factor", "beta", "strategy"]


def runs(experiment: str) -> List[dict]:
    spec = EXPERIMENTS[experiment]
    return [
        {"experiment": experiment, "instance": instance, "seed": seed, "var_factor": noise, "beta": beta, "strategy": strategy}
        for seed in spec["seeds"]
        for instance in INSTANCES[spec["problem"]]
        for noise in spec["noise"]
        for beta in BETAS
        for strategy in spec["strategies"]
    ]


def run_name(run: dict) -> str:
    return f"{run['instance']}_eps{run['var_factor']}_beta{run['beta']}_seed{run['seed']}_{run['strategy']}"


def build_config(run: dict) -> Tuple[dict, str]:
    """Returns the configuration and the method of a run, as set by the original experiment scripts."""
    spec = EXPERIMENTS[run["experiment"]]
    configs = skewness_configs if spec.get("skewed") else base_configs
    strategy = run["strategy"]
    all_strategies: List[object] = ["mean", 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] + ([] if spec.get("skewed") else [1])

    if strategy == "quantile":
        method, config = "adaptive", copy.deepcopy(configs.base_config_quantile)
    elif strategy in ["adaptive", "mean"] + SINGLE_STRATEGIES:
        method, config = "adaptive", copy.deepcopy(configs.base_config_adaptive)
        config.update(copy.deepcopy(spec.get("adaptive_overrides", {})))
    elif strategy == "restart":
        method, config = "random_restart", copy.deepcopy(configs.base_config)
    else:
        method, config = strategy, copy.deepcopy(configs.base_config)

    extension = "vrp" if spec["problem"] == "cvrp" else "txt"
    config.update(
        project_name="main_simheur",
        use_wandb=False,
        problem=spec["problem"],
        seed=run["seed"],
        seed_simulation=run["seed"],
        instance_name=run["instance"],
        instance_location=f"data/{run['instance']}.{extension}",
        var_factor=run["var_factor"],
        eta=ETA,
        beta=run["beta"],
        method=method,
        strategies=all_strategies if strategy in ["adaptive", "quantile"] else ["mean" if strategy == "restart" else strategy],
    )
    if spec["problem"] == "cvrp":
        config["penalty_coefficient"] = 10
    return config, method


def execute(run: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, run["experiment"], f"{run_name(run)}.csv")
    if os.path.exists(path):
        return f"skipped {path}"

    config, method = build_config(run)
    problem: Union[CVRPProblem, PFSPTardinessProblem]
    solver: Union[CVRPSolver, PFSPSolver]
    if config["problem"] == "cvrp":
        problem = CVRPProblem(config)
        solver = CVRPSolver(problem, config)
    else:
        problem = PFSPTardinessProblem(config)
        solver = PFSPSolver(problem, config)
    runner_class = {
        "adaptive": AdaptiveSimHeuristic,
        "dcop": DCOPSimHeuristic,
        "standard": StandardSimHeuristic,
        "random_restart": RandomRestartSimHeuristic,
    }[method]

    start = time.time()
    result = runner_class(problem, solver, config).run()
    best_scop = result[1] if method == "dcop" else result
    row = {
        "beta": run["beta"],
        "nsim_long": config["nsim_long"],
        "seed": run["seed"],
        "instance": run["instance"],
        "eta": ETA,
        "best_scop": best_scop,
        "time": time.time() - start,
        "var_factor": run["var_factor"],
        "method": method,
        "strategy": "mean" if method == "random_restart" else run["strategy"],
    }

    # Write to a temporary file first, so that an interrupted run never leaves an incomplete result file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame([row]).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return f"wrote {path} ({row['time']:.0f} s)"


def _execute(arguments: Tuple[dict, str]) -> str:
    return execute(*arguments)


def run_experiment(args: argparse.Namespace):
    if not os.environ.get("NPY_DISABLE_CPU_FEATURES"):
        print("Warning: NPY_DISABLE_CPU_FEATURES is not set; results may differ from the published ones on AVX-512 CPUs.")
    selected = [r for r in runs(args.experiment) if not args.betas or r["beta"] in args.betas]
    # Longest runs first for a balanced load; task k of n takes every n-th run
    selected = sorted(selected, key=lambda r: -r["beta"])[args.task_id :: args.num_tasks]
    with Pool(args.workers) as pool:
        for message in pool.imap_unordered(_execute, [(r, args.out_dir) for r in selected]):
            print(message, flush=True)


def label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["strategy"] = df["strategy"].astype(str).where(df["method"] != "random_restart", "restart")
    df["var_factor"] = df["var_factor"].astype(float)
    return df


def merge(args: argparse.Namespace):
    files = {run_name(r): r for r in runs(args.experiment)}
    run_dir = os.path.join(args.out_dir, args.experiment)
    found = {f[: -len(".csv")] for f in os.listdir(run_dir) if f.endswith(".csv")} if os.path.isdir(run_dir) else set()
    missing = sorted(set(files) - found)
    if missing:
        print(f"{len(missing)} of {len(files)} runs missing, e.g. {missing[:5]}")
    rows = [pd.read_csv(os.path.join(run_dir, f"{name}.csv")) for name in sorted(found & set(files))]
    if not rows:
        print(f"No finished runs in {run_dir}")
        return
    os.makedirs(args.results_dir, exist_ok=True)
    path = os.path.join(args.results_dir, RESULT_FILES[args.experiment])
    pd.concat(rows, ignore_index=True).to_csv(path)
    print(f"Wrote {len(rows)} runs to {path}")


def compare(args: argparse.Namespace):
    new = label(pd.read_csv(os.path.join(args.results_dir, RESULT_FILES[args.experiment]), index_col=0))
    reference = label(pd.read_csv(os.path.join(args.reference_dir, RESULT_FILES[args.experiment]), index_col=0))
    both = new.merge(reference, on=KEYS, how="outer", suffixes=("", "_reference"), indicator=True)
    matched = both[both["_merge"] == "both"]
    equal = (matched["best_scop"] - matched["best_scop_reference"]).abs() <= args.tolerance
    print(f"{args.experiment}: {equal.sum()} of {len(matched)} common runs equal (tolerance {args.tolerance})")
    print(f"  only in new results: {(both['_merge'] == 'left_only').sum()}, only in reference: {(both['_merge'] == 'right_only').sum()}")
    if (~equal).any():
        print(matched.loc[~equal, KEYS + ["best_scop", "best_scop_reference"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["run", "merge", "compare"]:
        command = commands.add_parser(name)
        command.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
        if name in ["run", "merge"]:
            command.add_argument("--out-dir", default="runs", help="folder with one result file per run")
        if name in ["merge", "compare"]:
            command.add_argument("--results-dir", default="results_new", help="folder with the merged result CSVs")
        if name == "run":
            command.add_argument("--workers", type=int, default=os.cpu_count())
            command.add_argument("--task-id", type=int, default=0, help="index of this task when the runs are split over tasks")
            command.add_argument("--num-tasks", type=int, default=1)
            command.add_argument("--betas", type=int, nargs="*", help="only run these budgets, e.g. for a trial run")
        if name == "compare":
            command.add_argument("--reference-dir", default="results_rebuttal/results_paper")
            command.add_argument("--tolerance", type=float, default=1e-6)
    arguments = parser.parse_args()
    {"run": run_experiment, "merge": merge, "compare": compare}[arguments.command](arguments)
