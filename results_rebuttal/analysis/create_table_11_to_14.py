import pandas as pd

normalized = True
strategies = ["dcop", "standard", "quantile", "mean", "adaptive"]

for problem, seeds in [("cvrp", [20, 30, 2210, 98, 32]), ("pfsp", [20, 30])]:
    for var_factors in [[0.5], [1]]:
        df = pd.read_csv(f"results_rebuttal/results_paper/main_experiments_{problem}.csv")
        df.loc[df["method"] == "random_restart", "strategy"] = "random_restart"
        df = df[df["var_factor"].isin(var_factors)]
        df = df[df["seed"].isin(seeds)]
        df = df[df["strategy"].isin(strategies)]

        if normalized:
            print("normalize)")
            # Min-Max normalization within each (instance, seed, variance) group
            df["best_scop"] = df.groupby(["instance", "seed", "var_factor"])["best_scop"].transform(
                lambda x: (x - x.min()) / (x.max() - x.min())
            )

        total_time_spent = sum(df["time"])
        print(
            f"Total time to run these experiments is {round(total_time_spent)} seconds, i.e. {round(total_time_spent/60)} min,"
            f" i.e. {round(total_time_spent/3600)} hour i.e. {round(total_time_spent/(3600*24))} days"
        )
        aggregated_df = df.groupby(["strategy", "beta"]).agg({"best_scop": "count"})
        aggregated_df = df.groupby(["strategy", "beta"]).agg({"best_scop": "mean"})
        aggregated_df = aggregated_df.reset_index()

        # Filter the DataFrame for the current strategy
        strategy_df = aggregated_df

        # Pivot to get beta as rows, eta as columns, and best_scop as values
        pivot_df = strategy_df.pivot_table(columns="beta", index="strategy", values="best_scop", fill_value=0)

        latex_table = pivot_df.to_latex(
            caption=f"Main experiment {problem} {var_factors}", label=f"tab:main_{problem}", float_format="%.2f"
        )

        # Print LaTeX code to console
        print(latex_table)
