import random

import numpy.random as rnd
import wandb

from src.problem import Problem
from src.simheuristic import BaseSimHeuristicSolver, SimHeuristicSolution
from src.solver import Solver
from src.utils import get_logger

logger = get_logger(__name__)


class DCOPSimHeuristic(BaseSimHeuristicSolver):
    def __init__(self, problem: Problem, solver: Solver, config: dict):
        # Make subclass
        super().__init__(problem, solver, config)

        # Initialize algorithm
        random.seed(config["seed"])
        self._rnd_state = rnd.RandomState(config["seed"])
        self.total_budget_used = 0
        self.best_scop_objective = float("inf")
        self.current_scop_solution = None
        self.best_scop_solution = None

        if config["use_wandb"]:
            wandb.init(project=config["project_name"])

        # Initialize accept
        self.initialize_accept(config)

    def run_initialization(self):
        # Optimize the DCOP with the mean as deterministic representation
        self.problem.set_deterministic_representation(mode="mean")

    def log_to_wandb(self, new_best_dcop_objective):
        wandb.log({"DCOP_value": new_best_dcop_objective, "total_budget_used": self.total_budget_used})

    def run_main_loop(self):
        # Spend the full budget on the DCOP. The result is not simulated within the budget: only at the end, with the
        # long simulation that evaluates the result of every method
        iterations = self.solver.run_solver_fixed_budget(self.config["beta"])
        self.total_budget_used += iterations
        logger.info(f"Ran DCOP with {iterations} iterations")

        self.best = SimHeuristicSolution(self.solver.best, self.solver.best.objective(), None)
        if self.use_wandb:
            self.log_to_wandb(self.best.objective(scop=False))

    def run(self):
        logger.info(f'Start new adaptive algorithm for seed {self.config["seed"]}')
        self.run_initialization()
        self.run_main_loop()
        logger.info(f"Total budget used: {self.total_budget_used}")

        best_solution = self.best.solution
        final_scop_value = self._simulate_solution(best_solution, mode="long")
        final_dcop_value = self.best.solution.objective()

        if self.use_wandb:
            wandb.log({"final_best_SCOP": final_scop_value, "total_budget_used": self.total_budget_used})
            wandb.finish()

        return final_dcop_value, final_scop_value
