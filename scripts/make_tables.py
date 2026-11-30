"""
Writes every results table of the paper as a LaTeX tabular, one .tex file per table, for use with \\input in the manuscript.

Costs are shown as the relative gap 100 * (cost - best) / best, in percent, where best is the lowest cost found for the
same instance, seed and noise level by any method at any budget in the table. The tables of the preliminary check of eta
and tau show the mean cost and its standard deviation over the seeds. The tables of the small budgets (results and paired
t-tests) use the best cost of the main experiments. Both are only made if their results are present.

Usage, from the repository root: python -m scripts.make_tables --results-dir results/revision --out-dir tables
"""

import argparse
import os
from itertools import combinations
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import scipy.stats as stats

# The seeds and budgets of the experiments in scripts/run_experiments.py
SEEDS = {"cvrp": [20, 30, 2210, 98, 32], "pfsp": [20, 30, 2210, 98, 32]}
BETAS = [50000, 100000, 150000, 200000]
SMALL_BETAS = [1000, 5000, 10000]
SINGLE_STRATEGIES = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1"]
# The order of the rows in the tables: first the quantile methods, then the baselines
QUANTILE_METHODS = ["quantile", "adaptive"]
BASELINES = ["dcop", "standard", "mean", "restart"]
METHODS = QUANTILE_METHODS + BASELINES
MACROS = {s: f"\\{s}" for s in METHODS}


def budget(beta: int, math: bool = False) -> str:
    """Formats a budget with a thousands separator, e.g., 50,000 (with {,} in math mode for the spacing)."""
    return f"{beta:,}".replace(",", "{,}" if math else ",")


def load(results_dir: str, file: str, problem: str, noise_levels: List[float], betas: List[int] = BETAS) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(results_dir, f"{file}_{problem}.csv"), index_col=0)
    df["strategy"] = df["strategy"].astype(str)
    df.loc[df["method"] == "random_restart", "strategy"] = "restart"
    return df[df["seed"].isin(SEEDS[problem]) & df["var_factor"].isin(noise_levels) & df["beta"].isin(betas)]


def normalize(df: pd.DataFrame, strategies: List[str]) -> pd.DataFrame:
    """Adds the relative gap in percent to the lowest cost per (instance, seed, noise level) over all methods and budgets."""
    df = df[df["strategy"].isin(strategies)].copy()
    best = df.groupby(["instance", "seed", "var_factor"])["best_scop"].transform("min")
    df["normalized"] = 100 * (df["best_scop"] - best) / best
    return df


def mean_with_ci(values: pd.Series) -> str:
    """The mean and its 95% confidence interval, as two table cells."""
    mean, n = values.mean(), len(values)
    half_width = stats.t.ppf(0.975, n - 1) * values.std() / np.sqrt(n)
    return f"{mean:.2f} & [{mean - half_width:.2f}, {mean + half_width:.2f}]"


def main_table(df: pd.DataFrame, betas: List[int] = BETAS) -> str:
    """Mean relative gap with its 95% confidence interval per method and budget, in groups of methods. Each budget has two
    columns, one for the mean and one for the interval, so that the numbers are aligned."""
    cells = df.groupby(["strategy", "beta"])["normalized"].apply(mean_with_ci)
    n_columns = 2 * len(betas) + 1
    header = "$\\beta$ & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{budget(beta)}}}}}" for beta in betas) + " \\\\"
    rules = "".join(f"\\cmidrule(lr){{{2 * k + 2}-{2 * k + 3}}}" for k in range(len(betas)))
    subheader = " & " + " & ".join("gap & 95\\% CI" for _ in betas) + " \\\\"

    def rows(strategies: List[str]) -> List[str]:
        return [" & ".join([MACROS.get(s, s)] + [cells[s, beta] for beta in betas]) + " \\\\" for s in strategies]

    lines = ["\\begin{tabular}{l" + "rr" * len(betas) + "}", "\\toprule", header, rules, subheader, "\\midrule"]
    groups = [("quantile methods", QUANTILE_METHODS), ("baseline methods", BASELINES), ("single strategies", SINGLE_STRATEGIES)]
    for i, (title, strategies) in enumerate(groups):
        lines += [f"\\multicolumn{{{n_columns}}}{{l}}{{\\textbf{{{title}}}}} \\\\ \\midrule"] + rows(strategies)
        lines[-1] += "" if i == len(groups) - 1 else " \\midrule"
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def test_table(df: pd.DataFrame, alpha: float = 0.05) -> str:
    """Paired t-tests of the quantile methods against each other and the baselines, pooled over budgets and noise levels.
    Significance (*) uses a Sidak correction for the number of tests in the table."""
    keys = ["instance", "seed", "var_factor", "beta"]
    pairs = [(a, b) for a, b in combinations(METHODS, 2) if a in QUANTILE_METHODS or b in QUANTILE_METHODS]
    corrected_alpha = 1 - (1 - alpha) ** (1 / len(pairs))
    lines = ["\\begin{tabular}{lrr}", "\\hline", "\\textbf{Strategy Pair} & \\textbf{t-stat.} & \\textbf{p} \\\\ \\hline"]
    for a, b in pairs:
        paired = df[df["strategy"] == a].merge(df[df["strategy"] == b], on=keys, suffixes=("_a", "_b"))
        t_stat, p_value = stats.ttest_rel(paired["normalized_a"], paired["normalized_b"])
        p_text = "<0.001" if p_value < 0.001 else f"{p_value:.3f}"
        mark = "*" if p_value < corrected_alpha else ""
        lines.append(f"{MACROS[a]} \\ vs {MACROS[b]} & {t_stat:.3f} & {p_text}{mark} \\\\")
    return "\n".join(lines + ["\\hline", "\\end{tabular}"]) + "\n"


def costs_table(df: pd.DataFrame, noise_levels: List[float], noise_label: Optional[Dict[float, str]] = None) -> str:
    """Mean normalized cost per method and budget, one block of columns per noise level. Missing cells are shown as --."""
    means = df.groupby(["strategy", "var_factor", "beta"])["normalized"].mean()
    columns = [(noise, beta) for noise in noise_levels for beta in BETAS]
    budget_header = " & ".join(f"\\textbf{{{beta // 1000}}}" for beta in BETAS)
    lines = ["\\begin{tabular}{l" + "|rrrr" * len(noise_levels) + "}" if noise_label else "\\begin{tabular}{lrrrr}", "\\hline"]
    if noise_label:
        blocks = [f"\\multicolumn{{4}}{{|c}}{{\\textbf{{{noise_label[noise]}}}}}" for noise in noise_levels]
        lines.append(" & " + " & ".join(blocks) + " \\\\ \\hline")
    lines.append("\\textbf{$\\beta$ (in thousands)} & " + " & ".join([budget_header] * len(noise_levels)) + " \\\\ \\hline")
    for s in METHODS:
        cells = [f"{means[s, noise, beta]:.2f}" if (s, noise, beta) in means.index else "--" for noise, beta in columns]
        lines.append(" & ".join([MACROS[s]] + cells) + " \\\\")
    return "\n".join(lines + ["\\hline", "\\end{tabular}"]) + "\n"


def tuning_table(df: pd.DataFrame, default: int = 50) -> str:
    """Mean cost and standard deviation over the seeds per method and budget, in two columns per budget: first eta varied
    for mean, then tau varied for each method, with the other parameter at its default. Missing cells are shown as --."""
    df = df.copy()
    df["strategy"] = df["strategy"].astype(str)
    df.loc[df["method"] == "random_restart", "strategy"] = "restart"
    betas = sorted(df["beta"].unique())
    cells = df.groupby(["eta", "tau", "strategy", "beta"])["best_scop"].agg(["mean", "std"])

    def row(label: str, eta: int, tau: int, strategy: str) -> str:
        values = [
            f"{cells.loc[(eta, tau, strategy, beta), 'mean']:.1f} & ({cells.loc[(eta, tau, strategy, beta), 'std']:.1f})"
            if (eta, tau, strategy, beta) in cells.index
            else "\\multicolumn{2}{c}{--}"
            for beta in betas
        ]
        return " & ".join([label, MACROS.get(strategy, strategy)] + values) + " \\\\"

    header = "\\textbf{Setting} & \\textbf{Method} & "
    header += " & ".join(f"\\multicolumn{{2}}{{c}}{{$\\beta = {budget(beta, math=True)}$}}" for beta in betas)
    header += " \\\\"
    lines = ["\\begin{tabular}{ll" + "rr" * len(betas) + "}", "\\hline", header, "\\hline"]
    settings = cells.index.droplevel("beta").unique()
    lines += [row(f"$\\eta = {eta}$", eta, tau, s) for eta, tau, s in sorted(settings) if tau == default and s == "mean"]
    lines.append("\\hline")
    for strategy in sorted({s for eta, tau, s in settings if eta == default}, key=METHODS.index):
        lines += [row(f"$\\tau = {tau}$", eta, tau, s) for eta, tau, s in sorted(settings) if eta == default and s == strategy]
    return "\n".join(lines + ["\\hline", "\\end{tabular}"]) + "\n"


def make_tables(results_dir: str) -> Dict[str, str]:
    tables = {}
    noise_label = {0.25: "$\\epsilon=0.25$", 0.5: "$\\epsilon=0.5$", 1.0: "$\\epsilon=1$"}
    for problem in ["cvrp", "pfsp"]:
        main = load(results_dir, "main_experiments", problem, [0.5, 1])
        main_normalized = normalize(main, METHODS + SINGLE_STRATEGIES)
        tables[f"main_{problem}"] = main_table(main_normalized)
        tables[f"stat_{problem}"] = test_table(main_normalized)

        low_variance = load(results_dir, "experiments_low_variance", problem, [0.25])
        variance = normalize(pd.concat([low_variance, main]), METHODS)
        tables[f"effect_variances_{problem}"] = costs_table(variance, [0.25, 0.5, 1.0], noise_label)

        skewed = normalize(load(results_dir, "experiments_skewed", problem, [0.1]), METHODS)
        tables[f"skewness_{problem}_0.1"] = costs_table(skewed, [0.1])

        # The small budgets use the best cost of the main experiments, so that their gaps are comparable with the main
        # table; the check makes sure that no small-budget run finds a lower cost, which would change that best cost
        if os.path.exists(os.path.join(results_dir, f"experiments_small_budget_{problem}.csv")):
            small = load(results_dir, "experiments_small_budget", problem, [0.5, 1], SMALL_BETAS)
            groups = ["instance", "seed", "var_factor"]
            best_main, best_small = main.groupby(groups)["best_scop"].min(), small.groupby(groups)["best_scop"].min()
            assert (best_small >= best_main.loc[best_small.index]).all(), "a small-budget run beats the main experiments"
            small_normalized = normalize(pd.concat([main, small]), METHODS + SINGLE_STRATEGIES)
            small_normalized = small_normalized[small_normalized["beta"].isin(SMALL_BETAS)]
            tables[f"small_budget_{problem}"] = main_table(small_normalized, SMALL_BETAS)
            tables[f"stat_small_budget_{problem}"] = test_table(small_normalized)

        tuning_path = os.path.join(results_dir, f"tuning_{problem}.csv")
        if os.path.exists(tuning_path):
            tables[f"tuning_{problem}"] = tuning_table(pd.read_csv(tuning_path, index_col=0))
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-dir", default="results/revision")
    parser.add_argument("--out-dir", default="tables")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for name, table in make_tables(args.results_dir).items():
        with open(os.path.join(args.out_dir, f"{name}.tex"), "w") as f:
            f.write(table)
        print(f"Wrote {os.path.join(args.out_dir, name)}.tex")
