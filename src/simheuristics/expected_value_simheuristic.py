import copy
import random

import numpy.random as rnd
import wandb

from src.problem import Problem
from src.simheuristic import BaseSimHeuristicSolver, SimHeuristicSolution
from src.solver import Solver
from src.utils import get_logger

logger = get_logger(__name__)


class ExpectedValueSimHeuristic(BaseSimHeuristicSolver):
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

        if self.config["warmstart_with_mean"]:
            max_budget = self.config["beta"] - self.total_budget_used - self.eta
            iterations = self.solver.run_solver_max_iters_no_improv(self.config["max_iters_warmstart"], max_budget)
            self.total_budget_used += iterations

            # Update and log to wandb
            self.current = SimHeuristicSolution(
                self.solver.current, self.solver.current.objective(), self._simulate_solution(self.solver.current)
            )
            self.best = copy.deepcopy(self.current)

            if self.use_wandb:
                self.log_to_wandb(self.current.objective(scop=False))

    def run_main_loop(self):
        # Continue while the budget allows at least one search iteration and the simulation of its result
        while self.total_budget_used + self.eta < self.config["beta"]:
            max_budget = self.config["beta"] - self.total_budget_used - self.eta

            if self.config["current_update"]:
                self.solver.current = copy.deepcopy(self.current.solution)
            self.current.update_dcop_objective(self.current.solution.objective())
            iterations = self.solver.run_solver_max_iters_no_improv(self.config["max_iters_no_improv"], max_budget)
            self.total_budget_used += iterations

            new_best_dcop_solution = self.solver.best
            new_best_dcop_objective = new_best_dcop_solution.objective()
            new_best_scop_objective = self._simulate_solution(new_best_dcop_solution)
            candidate = SimHeuristicSolution(new_best_dcop_solution, new_best_dcop_objective, new_best_scop_objective)

            logger.info(f"Candidate SCOP has objective {candidate.objective()} while best SCOP has objective " f"{self.best.objective()}")

            self.best, self.current = self._evaluate_candidate(self.best, self.current, candidate)
            logger.info(f"Total budget used is {self.total_budget_used}")
            logger.info(f"The best SCOP is {self.best.solution.solution()}")
            logger.info(f"The best SCOP has objective {self.best.objective(scop=True)}")
            logger.info(f"The current SCOP is {self.current.solution.solution()}")
            logger.info(f"The current SCOP has objective {self.current.objective(scop=True)}")

            # Log metrics for each iteration in main loop
            if self.use_wandb:
                self.log_to_wandb(new_best_dcop_objective)

    def log_to_wandb(self, new_best_dcop_objective):
        wandb.log(
            {
                "DCOP_value": new_best_dcop_objective,
                "SCOP_value": self.current.objective(scop=True),
                "total_budget_used": self.total_budget_used,
            }
        )

    def run(self):
        logger.info(f'Start new adaptive algorithm for seed {self.config["seed"]}')
        self.run_initialization()
        self.run_main_loop()
        logger.info(f"Best SCOP objective at the end of the run: {self.best.objective(scop=True)}")
        logger.info(f"Total budget used: {self.total_budget_used}")

        best_solution = self.best.solution
        final_scop_value = self._simulate_solution(best_solution, mode="long")

        if self.use_wandb:
            wandb.log({"final_best_SCOP": final_scop_value, "total_budget_used": self.total_budget_used})
            wandb.finish()

        return final_scop_value
