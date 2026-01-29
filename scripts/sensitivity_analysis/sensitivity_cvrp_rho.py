# TO DO

# FOR BOTH CVRP AND PFSP, TAKE VAR_FACTOR=1, and a few seeds
# Show for beta=100000
# Show effect of eta
# Show effect of rho
# Show effect of selection strategy ? not sure yet

import time
from typing import Union

import pandas as pd

from configs.base_configs import base_config as config_base
from configs.base_configs import base_config_adaptive as config_adaptive
from src.problems.cvrp_problem import CVRPProblem
from src.problems.pfsp_problem import PFSPTardinessProblem
from src.simheuristics.adaptive_simheuristic import AdaptiveSimHeuristic
from src.simheuristics.dcop_simheuristic import DCOPSimHeuristic
from src.simheuristics.expected_value_simheuristic import ExpectedValueSimHeuristic
from src.simheuristics.standard_simheuristic import StandardSimHeuristic
from src.solvers.cvrp_solver import CVRPSolver
from src.solvers.pfsp_solver import PFSPSolver
from src.utils import get_logger

now = time.time()
logger = get_logger(__name__)

data = []
for config in config_base, config_adaptive:
    config["project_name"] = "main_simheur"
    config["use_wandb"] = False

# Define scope of experiments
problem_name = "cvrp"
var_factor = 1
eta = 50
# Run experiments
for seed in [20, 30, 2210]:
    for instance_name in ["CMT1"]:
        instance_location = f"data/{instance_name}.vrp"
        for rho in [50, 500, 1000, 2000]:
            for beta in [50000, 100000, 150000, 200000]:
                for strategy in ["mean", "adaptive"]:
                    if strategy in ["mean", 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, "adaptive"]:
                        method = "adaptive"
                    else:
                        method = strategy
                    if method == "adaptive":
                        config = config_adaptive
                    else:
                        config = config_base
                    config["penalty_coefficient"] = 10
                    config["max_iters_no_improv"] = rho
                    config["problem"] = problem_name
                    config["seed"] = seed
                    config["seed_simulation"] = seed
                    config["instance_name"] = instance_name
                    config["instance_location"] = instance_location
                    config["var_factor"] = var_factor
                    config["eta"] = eta
                    config["beta"] = beta
                    config["method"] = method
                    if strategy == "adaptive":
                        config["strategies"] = ["mean", 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
                    else:
                        config["strategies"] = [strategy]

                    # Print config settings
                    logger.info(f"Running with config {config}")
                    start = time.time()

                    # Type hints
                    problem: Union[PFSPTardinessProblem, CVRPProblem]
                    solver: Union[PFSPSolver, CVRPSolver]
                    runner: Union[ExpectedValueSimHeuristic, StandardSimHeuristic, AdaptiveSimHeuristic, DCOPSimHeuristic]

                    # Initialize problem
                    if config["problem"] == "pfsp_tardiness":
                        problem = PFSPTardinessProblem(config)
                        solver = PFSPSolver(problem, config)

                    elif config["problem"] == "cvrp":
                        problem = CVRPProblem(config)
                        solver = CVRPSolver(problem, config)
                    else:
                        raise NotImplementedError

                    # Run the adaptive simheuristic
                    if config["method"] == "expected_value":
                        runner = ExpectedValueSimHeuristic(problem, solver, config)
                    elif config["method"] == "standard":
                        runner = StandardSimHeuristic(problem, solver, config)
                    elif config["method"] == "adaptive":
                        runner = AdaptiveSimHeuristic(problem, solver, config)
                    elif config["method"] == "dcop":
                        runner = DCOPSimHeuristic(problem, solver, config)
                    else:
                        raise NotImplementedError()

                    if method == "dcop":
                        best_dcop, best_scop = runner.run()
                    else:
                        best_scop = runner.run()
                        best_dcop = None

                    logger.info(f"Best Scop: {best_scop}")
                    finish = time.time()
                    logger.info(f"This run took {finish - start} sec")
                    data.append(
                        {
                            "beta": beta,
                            "nsim_long": config["nsim_long"],
                            "seed": seed,
                            "instance": config["instance_name"],
                            "eta": eta,
                            "best_scop": best_scop,
                            "time": finish - start,
                            "var_factor": var_factor,
                            "method": method,
                            "strategy": strategy,
                            "rho": rho,
                        }
                    )

                    data_df = pd.DataFrame(data)
                    data_df.to_csv(f"results/sensitivity_analysis_rho_cvrp_{now}.csv")
