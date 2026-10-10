from itertools import combinations

import pandas as pd
import scipy.stats as stats

select_strategies = False
normalized = True

strategies = ["dcop", "adaptive", "mean", "standard", "quantile", "random_restart"]
for problem, seeds in [("cvrp", [20, 30, 2210, 98, 32]), ("pfsp", [20, 30])]:
    print(f"\nStart for problem {problem}")
    for var_factors in [[0.5, 1]]:
        df = pd.read_csv(f"results_rebuttal/results_paper/main_experiments_{problem}.csv")
        df.loc[df["method"] == "random_restart", "strategy"] = "random_restart"
        df = df[df["var_factor"].isin(var_factors)]
        if select_strategies:
            df = df[df["strategy"].isin(strategies)]
        df = df[df["seed"].isin(seeds)]

        print(df.shape)
        if normalized:
            # Min-Max normalization within each (instance, seed, variance) group
            df["best_scop"] = df.groupby(["instance", "seed", "var_factor"])["best_scop"].transform(
                lambda x: (x - x.min()) / (x.max() - x.min())
            )

        df = df.sort_values(by=["seed", "eta", "instance", "beta", "var_factor", "strategy"]).reset_index(drop=True)

        # Group data by 'strategy'
        groups = df.groupby("strategy")["best_scop"]

        # Extract all combinations of strategy pairs
        strategy_pairs_ = list(combinations(groups.groups.keys(), 2))

        strategy_pairs = []
        for a, b in strategy_pairs_:
            if a == "adaptive" or b == "adaptive" or a == "quantile" or b == "quantile":
                strategy_pairs.append((a, b))

        # Perform pairwise t-tests
        results = []
        for pair in strategy_pairs:
            group1 = groups.get_group(pair[0])
            group2 = groups.get_group(pair[1])
            if len(group1) != len(group2):
                print(pair, len(group1), len(group2))
            # Perform paired t-test
            t_stat, p_value = stats.ttest_rel(group1, group2)

            alpha = 0.05
            if select_strategies is False:
                num_tests = 11
            else:
                num_tests = 4
            corrected_alpha = 1 - (1 - alpha) ** (1 / num_tests)

            results.append(
                {
                    "Strategy Pair": f"{pair[0]} vs {pair[1]}",
                    "t-statistic": round(t_stat, 6),
                    "p-value": round(p_value, 6),
                    "significant": "significant" if p_value < corrected_alpha else "",
                }
            )

        # Create a DataFrame to display results
        results_df = pd.DataFrame(results)
        results_df.to_csv(f"results_rebuttal/results_paper/statistics_main_experiments_{problem}.csv")
        print(results_df)
