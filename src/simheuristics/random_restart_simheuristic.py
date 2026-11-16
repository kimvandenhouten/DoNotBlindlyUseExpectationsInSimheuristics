import copy
import random

import numpy.random as rnd
import wandb

from src.problem import Problem
from src.simheuristic import BaseSimHeuristicSolver, SimHeuristicSolution
from src.solver import Solver
from src.utils import get_logger

logger = get_logger(__name__)


class RandomRestartSimHeuristic(BaseSimHeuristicSolver):
    def __init__(self, problem: Problem, solver: Solver, config: dict):
        super().__init__(problem, solver, config)

        random.seed(config["seed"])
        self._rnd_state = rnd.RandomState(config["seed"])

        self.total_budget_used = 0
        self.restart = 0

        self.initialize_accept(config)

    def _random_restart(self):
        """
        Replace solver.current with a random feasible solution.

        Adapt this method to however your Solver/Problem represents
        and generates solutions.
        """

        random_solution = self.problem.random_solution()
        print(f"Random restart: {random_solution}")
        print(random_solution)
        self.solver.restart(random_solution)

    def run_initialization(self):
        self.problem.set_deterministic_representation(mode="mean")

        # Start with a random solution instead of the existing current solution.
        self._random_restart()

        self.current = SimHeuristicSolution(
            self.solver.current,
            self.solver.current.objective(),
            self._simulate_solution(self.solver.current),
        )

        self.best = copy.deepcopy(self.current)

        if self.use_wandb:
            self.log_to_wandb(self.current.objective(scop=False))

    def run_main_loop(self):
        # Continue while the budget allows at least one search iteration and the simulation of its result
        while self.total_budget_used + self.eta < self.config["beta"]:
            remaining_budget = self.config["beta"] - self.total_budget_used - self.eta

            # Start this local-search run from a new random solution.
            self._random_restart()
            self.restart += 1

            logger.info(f"Random restart {self.restart}, " f"budget remaining: {remaining_budget}")

            iterations = self.solver.run_solver_max_iters_no_improv(
                self.config["max_iters_no_improv"],
                remaining_budget,
            )

            self.total_budget_used += iterations

            # Best deterministic solution discovered during this restart.
            candidate_solution = copy.deepcopy(self.solver.best)

            candidate_dcop_objective = candidate_solution.objective()
            candidate_scop_objective = self._simulate_solution(candidate_solution)

            candidate = SimHeuristicSolution(
                candidate_solution,
                candidate_dcop_objective,
                candidate_scop_objective,
            )

            logger.info(f"Restart candidate SCOP objective: " f"{candidate.objective(scop=True)}")

            # Keep your existing acceptance/evaluation mechanism.
            self.best, self.current = self._evaluate_candidate(
                self.best,
                self.current,
                candidate,
            )

            logger.info(f"Best SCOP objective: " f"{self.best.objective(scop=True)}")
            logger.info(f"Total budget used: {self.total_budget_used}")

            if self.use_wandb:
                self.log_to_wandb(candidate_dcop_objective)

    def log_to_wandb(self, dcop_objective):
        wandb.log(
            {
                "DCOP_value": dcop_objective,
                "SCOP_value": self.current.objective(scop=True),
                "best_SCOP_value": self.best.objective(scop=True),
                "total_budget_used": self.total_budget_used,
                "restart": self.restart,
            }
        )

    def run(self):
        logger.info(f'Start random-restart algorithm for seed ' f'{self.config["seed"]}')

        self.run_initialization()
        self.run_main_loop()

        logger.info(f"Best SCOP objective at end: " f"{self.best.objective(scop=True)}")

        best_solution = self.best.solution
        final_scop_value = self._simulate_solution(
            best_solution,
            mode="long",
        )

        if self.use_wandb:
            wandb.log(
                {
                    "final_best_SCOP": final_scop_value,
                    "total_budget_used": self.total_budget_used,
                    "num_restarts": self.restart,
                }
            )
            wandb.finish()

        return final_scop_value
