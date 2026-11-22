"""
Runs the experiments of the paper in parallel, one result file per run, and merges them into the result CSVs.

The run grids and configurations are those behind the results tables of the paper (main experiments, lower variance,
skewness, small budgets, each including restart) and the preliminary check of eta and tau in its appendix. Each run is
seeded through its own configuration, so results do not depend on the order or the number of parallel workers.

Every set of runs gets a label (for instance the phase of the revision it belongs to), which keeps the run files, merged
results and logs of different code versions apart: runs/<label>/, results_new/<label>/ and logs/<label>/.

Usage:
    python -m scripts.run_experiments run --label test --experiment main_cvrp --workers 8
    python -m scripts.run_experiments status --label test
    python -m scripts.run_experiments merge --label test --experiment main_cvrp
    python -m scripts.run_experiments compare --label test --experiment main_cvrp
"""

import argparse
import contextlib
import copy
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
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

SEEDS = [20, 30, 2210, 98, 32]
INSTANCES = {"cvrp": ["CMT1", "CMT2"], "pfsp_tardiness": ["tai50_20_1_deadlines", "tai50_20_8_deadlines"]}
BETAS = [50000, 100000, 150000, 200000]
# Small budgets, asked for by a reviewer, run with the settings of the main experiments
SMALL_BETAS = [1000, 5000, 10000]
SINGLE_STRATEGIES: List[object] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
METHODS = ["quantile", "adaptive", "mean", "dcop", "standard", "restart"]
# Simulation budget per solution and number of iterations without improvement that ends a search (max_iters_no_improv)
ETA = 50
TAU = 50
# In restart, tau sets how often the search restarts from a random solution; the preliminary check showed that tau = 50
# is clearly worse for restart than tau = 100, while 100 and 200 did not differ beyond the spread between the seeds
TAU_RESTART = 100
# The preliminary check of eta and tau, on seeds that the other experiments do not use, varies one of them over these
# values with the other at 50: eta for mean, as it sets the simulation budget per solution in the same way for all
# methods, and tau for mean, quantile (where it also sets how often p switches) and restart (where it sets how often the
# search restarts)
TUNING_VALUES = [10, 50, 100, 200]
TUNING_SETTINGS: List[Tuple[int, int, object]] = sorted(
    {(value, TAU, "mean") for value in TUNING_VALUES}
    | {(ETA, value, strategy) for value in TUNING_VALUES for strategy in ["mean", "quantile", "restart"]},
    key=str,
)
TUNING_SPEC = {"seeds": [1, 2, 3], "betas": [50000, 200000], "noise": [1], "settings": TUNING_SETTINGS}

EXPERIMENTS: Dict[str, dict] = {
    "main_cvrp": {"problem": "cvrp", "noise": [0.5, 1], "strategies": METHODS + SINGLE_STRATEGIES},
    "main_pfsp": {"problem": "pfsp_tardiness", "noise": [0.5, 1], "strategies": METHODS + SINGLE_STRATEGIES},
    "low_variance_cvrp": {"problem": "cvrp", "noise": [0.25], "strategies": METHODS},
    "low_variance_pfsp": {"problem": "pfsp_tardiness", "noise": [0.25], "strategies": METHODS},
    "skewed_cvrp": {"problem": "cvrp", "noise": [0.1], "strategies": METHODS, "skewed": True},
    "skewed_pfsp": {"problem": "pfsp_tardiness", "noise": [0.1], "strategies": METHODS, "skewed": True},
    "small_budget_cvrp": {"problem": "cvrp", "noise": [0.5, 1], "strategies": METHODS + SINGLE_STRATEGIES, "betas": SMALL_BETAS},
    "small_budget_pfsp": {"problem": "pfsp_tardiness", "noise": [0.5, 1], "strategies": METHODS + SINGLE_STRATEGIES, "betas": SMALL_BETAS},
    "tuning_cvrp": {"problem": "cvrp", "instances": ["CMT1"], **TUNING_SPEC},
    "tuning_pfsp": {"problem": "pfsp_tardiness", "instances": ["tai50_20_1_deadlines"], **TUNING_SPEC},
}

# File names of the merged results, as read by scripts/make_tables.py
RESULT_FILES = {
    "main_cvrp": "main_experiments_cvrp.csv",
    "main_pfsp": "main_experiments_pfsp.csv",
    "low_variance_cvrp": "experiments_low_variance_cvrp.csv",
    "low_variance_pfsp": "experiments_low_variance_pfsp.csv",
    "skewed_cvrp": "experiments_skewed_cvrp.csv",
    "skewed_pfsp": "experiments_skewed_pfsp.csv",
    "small_budget_cvrp": "experiments_small_budget_cvrp.csv",
    "small_budget_pfsp": "experiments_small_budget_pfsp.csv",
    "tuning_cvrp": "tuning_cvrp.csv",
    "tuning_pfsp": "tuning_pfsp.csv",
}
KEYS = ["instance", "seed", "var_factor", "beta", "strategy"]


def runs(experiment: str) -> List[dict]:
    spec = EXPERIMENTS[experiment]
    return [
        {
            "experiment": experiment,
            "instance": instance,
            "seed": seed,
            "var_factor": noise,
            "beta": beta,
            "strategy": strategy,
            "eta": eta,
            "tau": tau,
        }
        for seed in spec.get("seeds", SEEDS)
        for instance in spec.get("instances", INSTANCES[spec["problem"]])
        for noise in spec["noise"]
        for beta in spec.get("betas", BETAS)
        for eta, tau, strategy in spec.get(
            "settings", [(ETA, TAU_RESTART if strategy == "restart" else TAU, strategy) for strategy in spec.get("strategies", [])]
        )
    ]


def run_name(run: dict) -> str:
    # Only the runs of the preliminary check name eta and tau, so the names of the other runs are as before
    varied = f"_eta{run['eta']}_tau{run['tau']}" if "settings" in EXPERIMENTS[run["experiment"]] else ""
    return f"{run['instance']}_eps{run['var_factor']}_beta{run['beta']}{varied}_seed{run['seed']}_{run['strategy']}"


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
        eta=run["eta"],
        max_iters_no_improv=run["tau"],
        beta=run["beta"],
        method=method,
        strategies=all_strategies if strategy in ["adaptive", "quantile"] else ["mean" if strategy == "restart" else strategy],
    )
    if spec["problem"] == "cvrp":
        config["penalty_coefficient"] = 10
    return config, method


def execute(run: dict, run_dir: str, provenance: Dict[str, str]) -> str:
    path = os.path.join(run_dir, run["experiment"], f"{run_name(run)}.csv")
    if os.path.exists(path):
        return f"skipped {path}"

    config, method = build_config(run)
    runner_class = {
        "adaptive": AdaptiveSimHeuristic,
        "dcop": DCOPSimHeuristic,
        "standard": StandardSimHeuristic,
        "random_restart": RandomRestartSimHeuristic,
    }[method]

    # The methods log (partly at level WARNING) and print every iteration; keep only errors and the progress lines of the runner
    logging.disable(logging.WARNING)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        problem: Union[CVRPProblem, PFSPTardinessProblem]
        solver: Union[CVRPSolver, PFSPSolver]
        if config["problem"] == "cvrp":
            problem = CVRPProblem(config)
            solver = CVRPSolver(problem, config)
        else:
            problem = PFSPTardinessProblem(config)
            solver = PFSPSolver(problem, config)
        start = time.time()
        result = runner_class(problem, solver, config).run()
    best_scop = result[1] if method == "dcop" else result
    row = {
        "beta": run["beta"],
        "nsim_long": config["nsim_long"],
        "seed": run["seed"],
        "instance": run["instance"],
        "eta": run["eta"],
        "tau": run["tau"],
        "best_scop": best_scop,
        "time": time.time() - start,
        "var_factor": run["var_factor"],
        "method": method,
        "strategy": "mean" if method == "random_restart" else run["strategy"],
        # Provenance of the run: label, git commit and Slurm job (see the task log), node and finishing time
        **provenance,
        "host": socket.gethostname(),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Write to a temporary file first, so that an interrupted run never leaves an incomplete result file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame([row]).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return f"wrote {path} ({row['time']:.0f} s)"


def _execute(arguments: Tuple[dict, str, Dict[str, str]]) -> str:
    return execute(*arguments)


def code_version() -> Tuple[str, bool]:
    """Returns the current git commit and whether the tracked files are unchanged since that commit."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        changes = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False
    return commit, not changes.stdout.strip()


def finished_runs(run_dir: str, experiment: str) -> List[str]:
    folder = os.path.join(run_dir, experiment)
    if not os.path.isdir(folder):
        return []
    names = {run_name(r) for r in runs(experiment)}
    return sorted(f[: -len(".csv")] for f in os.listdir(folder) if f.endswith(".csv") and f[: -len(".csv")] in names)


def run_experiment(args: argparse.Namespace):
    selected = [r for r in runs(args.experiment) if not args.betas or r["beta"] in args.betas]
    # Longest runs first for a balanced load; task k of n takes every n-th run
    selected = sorted(selected, key=lambda r: -r["beta"])[args.task_id :: args.num_tasks]

    job = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID", "local"))
    commit, clean = code_version()
    # On the cluster, every result must belong to a commit, so that it can be traced back to the code that produced it
    if not clean and job != "local":
        sys.exit(f"The code ({commit}) has uncommitted changes or is not a git checkout. Commit and push it before running on the cluster.")

    # One log per task, named after its start time, next to the printed output (the Slurm output file on Snellius)
    log_path = os.path.join(args.log_dir, args.label, f"{time.strftime('%Y%m%d-%H%M%S')}_{args.experiment}_job{job}_task{args.task_id}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as log:

        def report(message: str):
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        report(f"label {args.label}, experiment {args.experiment}, task {args.task_id} of {args.num_tasks}, {len(selected)} runs")
        version = commit if clean else f"{commit} with uncommitted changes"
        report(f"code {version}, host {socket.gethostname()}, {args.workers} workers, Slurm job {job}")
        if not clean:
            report("Warning: the code has uncommitted changes, so these results cannot be traced back to a commit.")
        run_dir = os.path.join(args.out_dir, args.label)
        provenance = {"label": args.label, "code_version": version, "slurm_job": job}
        with Pool(args.workers) as pool:
            for i, message in enumerate(pool.imap_unordered(_execute, [(r, run_dir, provenance) for r in selected]), start=1):
                report(f"[{i}/{len(selected)}] {message}")
        report("finished")


def status(args: argparse.Namespace):
    run_dir = os.path.join(args.out_dir, args.label)
    for experiment in [args.experiment] if args.experiment else list(EXPERIMENTS):
        done = finished_runs(run_dir, experiment)
        line = f"{experiment}: {len(done)} of {len(runs(experiment))} runs done"
        if done:
            last = max(os.path.getmtime(os.path.join(run_dir, experiment, f"{name}.csv")) for name in done)
            line += f", last result {time.strftime('%Y-%m-%d %H:%M', time.localtime(last))}"
        print(line)


def label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["strategy"] = df["strategy"].astype(str).where(df["method"] != "random_restart", "restart")
    df["var_factor"] = df["var_factor"].astype(float)
    return df


def copy_logs(log_dir: str, label_name: str, destination: str) -> int:
    """Copies the task logs of a label, and the Slurm output file of each task, to destination."""
    source = os.path.join(log_dir, label_name)
    if not os.path.isdir(source):
        return 0
    os.makedirs(destination, exist_ok=True)
    copied = 0
    for name in sorted(os.listdir(source)):
        shutil.copy2(os.path.join(source, name), destination)
        copied += 1
        match = re.search(r"_job(.+)_task(\d+)\.log$", name)
        slurm_output = os.path.join(log_dir, f"slurm_{match.group(1)}_{match.group(2)}.out") if match else ""
        if os.path.exists(slurm_output):
            shutil.copy2(slurm_output, destination)
            copied += 1
    return copied


def merge(args: argparse.Namespace):
    run_dir = os.path.join(args.out_dir, args.label)
    done = finished_runs(run_dir, args.experiment)
    missing = sorted({run_name(r) for r in runs(args.experiment)} - set(done))
    if missing:
        print(f"{len(missing)} of {len(runs(args.experiment))} runs missing, e.g. {missing[:5]}")
    if not done:
        print(f"No finished runs in {os.path.join(run_dir, args.experiment)}")
        return
    rows = [pd.read_csv(os.path.join(run_dir, args.experiment, f"{name}.csv")) for name in done]
    path = os.path.join(args.results_dir, args.label, RESULT_FILES[args.experiment])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(path)
    print(f"Wrote {len(rows)} runs to {path}")
    copied = copy_logs(args.log_dir, args.label, os.path.join(args.results_dir, args.label, "logs"))
    print(f"Copied {copied} log files to {os.path.join(args.results_dir, args.label, 'logs')}")


def compare(args: argparse.Namespace):
    # The runs of the preliminary check also differ in eta and tau
    keys = KEYS + (["eta", "tau"] if "settings" in EXPERIMENTS[args.experiment] else [])
    new_path = os.path.join(args.results_dir, args.label, RESULT_FILES[args.experiment])
    reference_path = os.path.join(args.reference_dir, RESULT_FILES[args.experiment])
    if not os.path.exists(reference_path):
        sys.exit(f"No reference results {reference_path}; set --reference-dir")
    new, reference = label(pd.read_csv(new_path, index_col=0)), label(pd.read_csv(reference_path, index_col=0))
    both = new.merge(reference, on=keys, how="outer", suffixes=("", "_reference"), indicator=True)
    matched = both[both["_merge"] == "both"]
    equal = (matched["best_scop"] - matched["best_scop_reference"]).abs() <= args.tolerance
    lines = [
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} comparison of {new_path} with {reference_path}",
        f"{args.experiment}: {equal.sum()} of {len(matched)} common runs equal (tolerance {args.tolerance})",
        f"  only in new results: {(both['_merge'] == 'left_only').sum()}, only in reference: {(both['_merge'] == 'right_only').sum()}",
    ]
    if (~equal).any():
        lines.append(matched.loc[~equal, keys + ["best_scop", "best_scop_reference"]].to_string(index=False))
    report = "\n".join(lines) + "\n"
    print(report, end="")
    report_path = os.path.join(args.results_dir, args.label, f"compare_{args.experiment}.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["run", "status", "merge", "compare"]:
        command = commands.add_parser(name)
        command.add_argument("--label", required=True, help="name of this set of runs, e.g. test or repro")
        command.add_argument("--experiment", required=name != "status", choices=list(EXPERIMENTS))
        if name in ["run", "status", "merge"]:
            command.add_argument("--out-dir", default="runs", help="folder with one result file per run, per label")
        if name in ["merge", "compare"]:
            command.add_argument("--results-dir", default="results_new", help="folder with the merged result CSVs, per label")
        if name in ["run", "merge"]:
            command.add_argument("--log-dir", default="logs", help="folder with one log per task, per label")
        if name == "run":
            command.add_argument("--workers", type=int, default=os.cpu_count())
            command.add_argument("--task-id", type=int, default=0, help="index of this task when the runs are split over tasks")
            command.add_argument("--num-tasks", type=int, default=1)
            command.add_argument("--betas", type=int, nargs="*", help="only run these budgets, e.g. for a trial run")
        if name == "compare":
            command.add_argument("--reference-dir", default="results/revision")
            command.add_argument("--tolerance", type=float, default=1e-6)
    arguments = parser.parse_args()
    {"run": run_experiment, "status": status, "merge": merge, "compare": compare}[arguments.command](arguments)
