import copy
import random

import numpy.random as rnd
import wandb

from src.problem import Problem
from src.select.Outcome import Outcome
from src.simheuristic import BaseSimHeuristicSolver, SimHeuristicSolution
from src.solver import Solver
from src.utils import get_logger

logger = get_logger(__name__)


class AdaptiveSimHeuristic(BaseSimHeuristicSolver):
    def __init__(self, problem: Problem, solver: Solver, config: dict):
        # Make subclass
        super().__init__(problem, solver, config)

        # Initialize algorithm
        random.seed(config["seed"])
        self._rnd_state = rnd.RandomState(config["seed"])
        self.total_budget_used = 0
        self.strategies = config["strategies"]
        self.eta = self.config["eta"]
        self.best_scop_objective = float("inf")
        self.current_scop_solution = None
        self.best_scop_solution = None

        # Initialize accept
        self.initialize_accept(config)

        # Initialize select
        self.initialize_select_strategy()

    def initialize_select_strategy(self):
        strategy_type = self.config["select_strategy"]
        if strategy_type == "random_select":
            from src.select.RandomSelect import RandomSelect

            self.select = RandomSelect(num_strategies=len(self.strategies))
        elif strategy_type == "roulette_wheel":
            from src.select.RouletteWheel import RouletteWheel

            self.select = RouletteWheel(
                scores=self.config["select_scores"], decay=self.config["select_decay"], num_strategies=len(self.strategies)
            )
        elif strategy_type == "aUCB":
            from src.select.AlphaUCB import AlphaUCB

            self.select = AlphaUCB(scores=self.config["select_scores"], alpha=0.05, num_strategies=len(self.strategies))
        else:
            raise NotImplementedError("Invalid select strategy")

    def determine_outcome(self, best_scop, new_best_scop, new_best_dcop_found) -> Outcome:
        if new_best_scop < best_scop:
            logger.info("Outcome is new best SCOP")
            return Outcome.BEST
        elif new_best_dcop_found:
            logger.info("Outcome is better DCOP")
            return Outcome.BETTER
        else:
            logger.info("Outcome is reject")
            return Outcome.REJECT

    def run_initialization(self):
        # Start from the mean
        if self.strategies[0] == "mean":
            self.problem.set_deterministic_representation(mode="mean")

        else:
            self.problem.set_deterministic_representation(mode="quantile", p=self.strategies[0])

        # A copy, since the metaheuristic continues from its current solution
        self.best = copy.deepcopy(
            SimHeuristicSolution(self.solver.current, self.solver.current.objective(), self._simulate_solution(self.solver.current))
        )

        if self.use_wandb:
            self.log_to_wandb(self.best.objective(scop=False), self.best.objective(scop=True))

        # Initialize the best solution of the adaptive simheuristic
        if self.config["warmstart_with_mean"]:
            max_budget = self.config["beta"] - self.total_budget_used - self.eta
            iterations = self.solver.run_solver_max_iters_no_improv(self.config["max_iters_warmstart"], max_budget)
            self.total_budget_used += iterations

            # Update and log to wandb
            self.best = copy.deepcopy(
                SimHeuristicSolution(self.solver.current, self.solver.current.objective(), self._simulate_solution(self.solver.current))
            )

            if self.use_wandb:
                self.log_to_wandb(self.best.objective(scop=False), self.best.objective(scop=True))

    def run_main_loop(self):
        s_idx = 0
        # The last simulated solution and its estimate; the common random numbers make a new simulation of the same
        # solution give the same estimate, so it is reused instead of spending eta of the budget again
        last_simulated, last_scop_objective = copy.deepcopy(self.best.solution.solution()), self.best.objective()
        # Per strategy, the best DCOP objective found in the outer iterations that used it
        best_dcop_objective_per_strategy = {}
        # Continue while the budget allows at least one search iteration and the simulation of its result
        while self.total_budget_used + self.eta < self.config["beta"]:
            max_budget = self.config["beta"] - self.total_budget_used - self.eta
            iterations = self.solver.run_solver_max_iters_no_improv(self.config["max_iters_no_improv"], max_budget)
            self.total_budget_used += iterations

            new_best_dcop_solution = self.solver.best
            new_best_dcop_objective = new_best_dcop_solution.objective()
            # A new best DCOP solution for the current strategy improves on all solutions found with it before
            best_dcop_objective = best_dcop_objective_per_strategy.get(s_idx, float("inf"))
            new_best_dcop_found = new_best_dcop_objective < best_dcop_objective
            best_dcop_objective_per_strategy[s_idx] = min(best_dcop_objective, new_best_dcop_objective)
            if new_best_dcop_solution.solution() == last_simulated:
                new_best_scop_objective = last_scop_objective
            else:
                new_best_scop_objective = self._simulate_solution(new_best_dcop_solution)
                last_simulated, last_scop_objective = copy.deepcopy(new_best_dcop_solution.solution()), new_best_scop_objective
            candidate = SimHeuristicSolution(new_best_dcop_solution, new_best_dcop_objective, new_best_scop_objective)

            logger.info(f"Candidate SCOP has objective {candidate.objective()} while best SCOP has objective " f"{self.best.objective()}")

            outcome = self.determine_outcome(
                best_scop=self.best.objective(scop=True),
                new_best_scop=new_best_scop_objective,
                new_best_dcop_found=new_best_dcop_found,
            )

            if candidate.objective() <= self.best.objective():
                self.best = candidate
            self.select.update(s_idx, outcome)

            logger.info(f"Total budget used is {self.total_budget_used}")
            logger.info(f"The best SCOP is {self.best.solution.solution()}")
            logger.info(f"The best SCOP has objective {self.best.objective(scop=True)}")

            # Log metrics for each iteration in main loop
            if self.use_wandb:
                self.log_to_wandb(new_best_dcop_objective, new_best_scop_objective)

            # Select a strategy
            s_idx = self.select(self._rnd_state)
            strategy = self.strategies[s_idx]
            logger.info(f"strategy is {strategy}")

            # Set the deterministic representation and count budget left
            if strategy == "mean":
                self.problem.set_deterministic_representation(mode="mean")
            else:
                self.problem.set_deterministic_representation(mode="quantile", p=strategy)

    def log_to_wandb(self, new_best_dcop_objective, new_best_scop_objective):
        wandb.log(
            {
                "best_DCOP": new_best_dcop_objective,
                "best_SCOP": self.best.objective(scop=True),
                "DCOP": new_best_dcop_objective,
                "SCOP": new_best_scop_objective,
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
