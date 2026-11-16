import copy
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
        # Start from the mean
        self.problem.set_deterministic_representation(mode="mean")
        self.current = SimHeuristicSolution(
            self.solver.current, self.solver.current.objective(), self._simulate_solution(self.solver.current)
        )
        self.best = copy.deepcopy(self.current)

        if self.use_wandb:
            self.log_to_wandb(self.current.objective(scop=False))

    def log_to_wandb(self, new_best_dcop_objective):
        wandb.log(
            {
                "DCOP_value": new_best_dcop_objective,
                "SCOP_value": self.current.objective(scop=True),
                "total_budget_used": self.total_budget_used,
            }
        )

    def run_main_loop(self):
        # The budget left after the simulation of the initial solution, keeping eta for the simulation of the result
        budget = self.config["beta"] - self.total_budget_used - self.eta

        iterations = self.solver.run_solver_fixed_budget(budget)
        self.total_budget_used += iterations
        logger.info(f"Ran DCOP with {iterations} iterations")

        new_best_dcop_solution = self.solver.best
        new_best_dcop_objective = new_best_dcop_solution.objective()
        new_best_scop_objective = self._simulate_solution(new_best_dcop_solution)
        self.best = SimHeuristicSolution(new_best_dcop_solution, new_best_dcop_objective, new_best_scop_objective)
        self.current = copy.deepcopy(self.best)
        if self.use_wandb:
            self.log_to_wandb(self.current.objective(scop=False))

    def run(self):
        logger.info(f'Start new adaptive algorithm for seed {self.config["seed"]}')
        self.run_initialization()
        self.run_main_loop()
        logger.info(f"Best SCOP objective at the end of the run: {self.best.objective(scop=True)}")
        logger.info(f"Total budget used: {self.total_budget_used}")

        best_solution = self.best.solution
        final_scop_value = self._simulate_solution(best_solution, mode="long")
        final_dcop_value = self.best.solution.objective()

        if self.use_wandb:
            wandb.log({"final_best_SCOP": final_scop_value, "total_budget_used": self.total_budget_used})
            wandb.finish()

        return final_dcop_value, final_scop_value
