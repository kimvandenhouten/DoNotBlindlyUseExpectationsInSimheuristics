import copy

import numpy.random as rnd
import wandb

from src.simheuristic import BaseSimHeuristicSolver, SimHeuristicSolution
from src.utils import get_logger

logger = get_logger(__name__)


class StandardSimHeuristic(BaseSimHeuristicSolver):
    def __init__(self, problem, solver, config):
        # Problem related inputs
        super().__init__(problem, solver, config)

        self.nsim = config["eta"]
        self.seed = config["seed"]
        self.seed_simulation = config["seed_simulation"]
        self.beta = config["beta"]
        if config["use_wandb"]:
            wandb.init(project=config["project_name"])

        # Initialize attributes for the algorithm
        self.total_budget_used = 0
        self._rnd_state = rnd.RandomState(config["seed"])

        # Initialize accept
        self.initialize_accept(config)

    def log_to_wandb(self, new_best_dcop_objective):
        wandb.log(
            {
                "DCOP_value": new_best_dcop_objective,
                "SCOP_value": self.current.objective(scop=True),
                "total_budget_used": self.total_budget_used,
            }
        )

    def run(self):
        # Initialize solvers and solutions
        logger.info("Evaluate the initial solutions of the solver")
        scop_value = self._simulate_solution(self.solver.current_solution)
        self.current = SimHeuristicSolution(self.solver.current_solution, self.solver.current_solution.objective(), scop_value)
        logger.info(
            f"Start main loop of standard simheuristic with total budget use {self.total_budget_used} and current "
            f"objective {self.current.objective(scop=False)}"
        )
        self.best = copy.deepcopy(self.current)
        self.best_dcop = copy.deepcopy(self.solver.best)
        if self.use_wandb:
            self.log_to_wandb(self.current.objective(scop=False))

        # Begin iterative solving
        logger.info(f"Check beta {self.beta}")
        # Continue while the budget allows one more iteration and, if it finds a new best DCOP solution, its simulation
        while self.total_budget_used + self.eta < self.beta:
            self.solver.run_solver_fixed_budget(1)
            candidate = copy.deepcopy(self.solver.current)
            self.total_budget_used += 1

            # Check if there is a new best DCOP solution
            if candidate.objective() < self.best_dcop.objective():
                print(f"DCOP candidate {candidate.objective()}")
                logger.info("A new best solution for the DCOP has been found with obj, triggering simulation")
                scop_value = self._simulate_solution(candidate)
                logger.warning(f"New SCOP value {scop_value}")

                candidate = SimHeuristicSolution(candidate, candidate.objective(), scop_value)
                logger.warning(f"Candidate with SCOP objective {candidate.objective()}")
                self.best, self.current = self._evaluate_candidate(self.best, self.current, candidate)

                logger.warning(f"Best SCOP objective {self.best.objective()}")
                self.best_dcop = copy.deepcopy(candidate.solution)

                # Log updated best values after a new best is found
                if self.use_wandb:
                    print(f"Logged DCOP candidate {candidate.objective()}")
                    wandb.log(
                        {
                            "total_budget_used": self.total_budget_used,
                            "DCOP": candidate.objective(scop=False),
                            "best_DCOP": self.best_dcop.objective(),
                            "SCOP": scop_value,
                            "best_SCOP": self.best.scop_objective,
                        }
                    )

        if self.use_wandb:
            wandb.log(
                {
                    "total_budget_used": self.total_budget_used,
                    "DCOP_value": self.best_dcop.objective(),
                    "SCOP_value": self.best.scop_objective,
                }
            )

        best_solution = self.best.solution
        best_scop_objective_brief = self.best.objective(scop=True)
        logger.warning(f"The best solution has with brief simulation SCOP value {best_scop_objective_brief}")
        final_scop_value = self._simulate_solution(best_solution, mode="long")
        logger.warning(f"The best solution has with long simulation SCOP value {final_scop_value}")

        if self.use_wandb:
            wandb.log({"final_best_SCOP": final_scop_value, "total_budget_used": self.total_budget_used})
            wandb.finish()

        return final_scop_value

    def _update_budget(self, solving=False):
        self.total_budget_used += 1
        if solving:
            self.total_budget_used_solving += 1
