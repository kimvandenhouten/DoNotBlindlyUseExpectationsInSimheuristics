import pandas as pd

for problem in ["pfsp"]:
    df = pd.read_csv(f"results/sensitivity_analysis_rho_{problem}.csv")
    df = df[df["var_factor"].isin([1])]
    aggregated_df = df.groupby(["strategy", "beta", "rho"]).agg({"best_scop": "count"})
    aggregated_df = df.groupby(["strategy", "beta", "rho"]).agg({"best_scop": "mean"})
    aggregated_df = aggregated_df.reset_index()

    # Dictionary to store pivot tables for each strategy
    strategy_tables = {}
    for strategy in aggregated_df["strategy"].unique():
        # Filter the DataFrame for the current strategy
        strategy_df = aggregated_df[aggregated_df["strategy"] == strategy]

        # Pivot to get beta as rows, eta as columns, and best_scop as values
        pivot_df = strategy_df.pivot_table(index="beta", columns="rho", values="best_scop", fill_value=0)

        # Store in the dictionary
        strategy_tables[strategy] = pivot_df

        # Print the table for this strategy
        # Convert pivot table to LaTeX
        latex_table = pivot_df.to_latex(
            caption=f"Sensitivity Analysis Rho {problem} {strategy}", label=f"tab:sensitivity_{problem}_{strategy}_rho", float_format="%.2f"
        )

        # Save to a .tex file
        with open("table_strategy_A.tex", "w") as f:
            f.write(latex_table)

        # Print LaTeX code to console
        print(latex_table)
