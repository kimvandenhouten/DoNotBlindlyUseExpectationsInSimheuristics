import numpy as np
import pandas as pd
from scipy.stats import t

normalized = True

for problem, seeds in [
    ("cvrp", [20, 30, 2210, 98, 32]),
    ("pfsp", [20, 30]),
]:
    for var_factors in [[0.5, 1]]:
        # Load data
        df = pd.read_csv(f"results_rebuttal/results_paper/main_experiments_{problem}.csv")

        # Random restart as separate strategy
        df.loc[df["method"] == "random_restart", "strategy"] = "random_restart"

        # Filter variance factors and seeds
        df = df[df["var_factor"].isin(var_factors)]
        df = df[df["seed"].isin(seeds)]

        # ---------------------------------------------------------
        # Optional Min-Max normalization
        # ---------------------------------------------------------
        if normalized:

            def min_max_normalize(x):
                x_min = x.min()
                x_max = x.max()

                # Avoid division by zero
                if x_max == x_min:
                    return pd.Series(np.zeros(len(x)), index=x.index)

                return (x - x_min) / (x_max - x_min)

            df["best_scop"] = df.groupby(["instance", "seed", "var_factor"])["best_scop"].transform(min_max_normalize)

        # ---------------------------------------------------------
        # Total computation time
        # ---------------------------------------------------------
        total_time_spent = df["time"].sum()

        print(
            f"\nTotal time to run these experiments is "
            f"{round(total_time_spent)} seconds, "
            f"i.e. {round(total_time_spent / 60)} min, "
            f"i.e. {round(total_time_spent / 3600)} hour, "
            f"i.e. {round(total_time_spent / (3600 * 24))} days"
        )

        # ---------------------------------------------------------
        # Mean + 95% confidence interval
        #
        # IMPORTANT:
        # The mean is calculated exactly as in the original script.
        # ---------------------------------------------------------
        aggregated_df = df.groupby(["strategy", "beta"])["best_scop"].agg(["mean", "std", "count"]).reset_index()

        # Standard error
        aggregated_df["se"] = aggregated_df["std"] / np.sqrt(aggregated_df["count"])

        # t critical value for a 95% CI
        aggregated_df["t_critical"] = t.ppf(0.975, aggregated_df["count"] - 1)

        # CI half-width
        aggregated_df["ci95"] = aggregated_df["t_critical"] * aggregated_df["se"]

        # Lower and upper bounds
        aggregated_df["ci_lower"] = aggregated_df["mean"] - aggregated_df["ci95"]

        aggregated_df["ci_upper"] = aggregated_df["mean"] + aggregated_df["ci95"]

        # ---------------------------------------------------------
        # Print detailed results
        # ---------------------------------------------------------
        print(f"\nResults for {problem} with var_factors={var_factors}")

        print(
            aggregated_df[
                [
                    "strategy",
                    "beta",
                    "mean",
                    "std",
                    "count",
                    "se",
                    "ci_lower",
                    "ci_upper",
                ]
            ].to_string(index=False)
        )

        # ---------------------------------------------------------
        # Format:
        #
        #     mean [lower, upper]
        #
        # Example:
        #     0.40 [0.36, 0.44]
        # ---------------------------------------------------------
        aggregated_df["mean_ci"] = aggregated_df.apply(
            lambda row: (f"{row['mean']:.2f} " f"[{row['ci_lower']:.2f}, " f"{row['ci_upper']:.2f}]"),
            axis=1,
        )

        # ---------------------------------------------------------
        # Pivot table
        #
        # Rows    = strategies
        # Columns = beta
        # Values  = mean + 95% CI
        # ---------------------------------------------------------
        pivot_df = aggregated_df.pivot_table(columns="beta", index="strategy", values="mean_ci", aggfunc="first", fill_value="")

        # ---------------------------------------------------------
        # Convert to LaTeX
        # ---------------------------------------------------------
        latex_table = pivot_df.to_latex(
            caption=(
                f"Average performance with 95\\% confidence intervals " f"for {problem.upper()}, with " f"$\\epsilon \\in {var_factors}$."
            ),
            label=f"tab:main_{problem}",
            escape=False,
        )

        print("\nLaTeX table:\n")
        print(latex_table)
