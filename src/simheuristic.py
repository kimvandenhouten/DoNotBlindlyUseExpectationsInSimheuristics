import numpy as np
import numpy.random as rnd
import wandb

from src.problem import Problem
from src.solver import Solver
from src.utils import get_logger

logger = get_logger(__name__)


class SimHeuristicSolution:
    def __init__(self, solution, dcop_objective, scop_objective):
        self.solution = solution
        self.dcop_objective = dcop_objective
        self.scop_objective = scop_objective

    def objective(self, scop=True):
        if scop:
            return self.scop_objective
        else:
            return self.dcop_objective

    def solution(self):
        return self.solution


class BaseSimHeuristicSolver:
    def __init__(self, problem: Problem, solver: Solver, config: dict):
        # Problem related inputs
        self.problem = problem
        self.solver = solver
        self.config = config

        # Initialize common random numbers for simulation
        self.eta = config["eta"]
        self.nsim_long = config["nsim_long"]

        np.random.seed(self.config["seed_simulation"])
        self.common_random_numbers = [self.problem.sampling() for _ in range(self.eta)]
        logger.debug(f"Common random numbers idx 0 is {self.common_random_numbers[0]}")

        # The final evaluation uses its own scenarios, independent of the eta scenarios on which the solution was chosen
        np.random.seed([self.config["seed_simulation"], 1])
        self.common_random_numbers_long = [self.problem.sampling() for _ in range(self.nsim_long)]

        self.seed = config["seed"]
        self.seed_simulation = config["seed_simulation"]
        self.beta = config["beta"]

        # Initialize attributes for the algorithm
        self.total_budget_used = 0
        self._rnd_state = rnd.RandomState(config["seed"])

        # Initialize Weights and Biases
        self.use_wandb = config["use_wandb"]
        if self.use_wandb:
            wandb.init(project=config["project_name"], config=config)

    def _simulate_solution(self, solution: SimHeuristicSolution, mode="short"):
        if mode == "short":
            logger.info(f"Simulating SCOP objective for solution {solution.solution()}")
            scop_value = np.mean([self.problem.simulate(solution, sample) for sample in self.common_random_numbers])
            self.total_budget_used += self.eta
            logger.info(f"The scop value is {scop_value}")
            logger.info(f"Total budget used: {self.total_budget_used}")

        if mode == "long":
            logger.info(f"Test phase: doing long simulation for final solution {solution.solution()}")
            scop_value = np.mean([self.problem.simulate(solution, sample) for sample in self.common_random_numbers_long])

        return scop_value

    def run(self):
        raise NotImplementedError
