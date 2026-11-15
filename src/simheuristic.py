import numpy as np
import numpy.random as rnd
import wandb
from alns.accept import GreatDeluge, HillClimbing, RecordToRecordTravel, SimulatedAnnealing

from src.accept.WorseAccept import WorseAccept
from src.problem import Problem
from src.solver import Solver
from src.utils import get_logger

logger = get_logger(__name__)


class SimHeuristicSolution:
    def __init__(self, solution, dcop_objective, scop_objective):
        self.solution = solution
        self.dcop_objective = dcop_objective
        self.scop_objective = scop_objective

    def update(self, solution, dcop_objective, scop_objective):
        self.solution = solution
        self.dcop_objective = dcop_objective
        self.scop_objective = scop_objective

    def update_dcop_objective(self, new_dcop_objective):
        self.dcop_objective = new_dcop_objective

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

        np.random.seed(self.config["seed_simulation"])
        self.common_random_numbers_long = [self.problem.sampling() for _ in range(self.nsim_long)]

        self.seed = config["seed"]
        self.seed_simulation = config["seed_simulation"]
        self.beta = config["beta"]

        # Initialize attributes for the algorithm
        self.total_budget_used = 0
        self._rnd_state = rnd.RandomState(config["seed"])

        # Initialize accept
        self.initialize_accept(config)

        # Initialize Weights and Biases
        self.use_wandb = config["use_wandb"]
        if self.use_wandb:
            wandb.init(project=config["project_name"], config=config)

    def initialize_accept(self, config: dict):
        """
        Initializes the accept criterion used within the SimHeuristic Class
        :param config:
        :return:
        """
        acceptance = config["accept_simheuristic"]
        accept_params = config["accept_simheuristic_kwargs"]
        if acceptance == GreatDeluge:
            self.accept = GreatDeluge(**accept_params)
        elif acceptance == "simulated_annealing":
            self.accept = SimulatedAnnealing(**accept_params)
        elif acceptance == "record_to_record_travel":
            self.accept = RecordToRecordTravel(**accept_params)
        elif acceptance == "worse_accept":
            self.accept = WorseAccept(**accept_params)
        elif acceptance == "hill_climbing":
            self.accept = HillClimbing()
        else:
            print(f"{acceptance} not known")
            raise NotImplementedError

    def _evaluate_candidate(self, best: SimHeuristicSolution, curr: SimHeuristicSolution, cand: SimHeuristicSolution):
        """
        Considers the candidate solution by comparing it against the best and
        current solutions. Candidate solutions are accepted based on the
        passed-in acceptance criterion. The (possibly new) best and current
        solutions are returned, along with a weight index (best, better,
        accepted, rejected).

        Returns
        -------
        tuple
            A tuple of the best and current solution, along with the weight
            index.
        """
        if self.accept(self._rnd_state, best, curr, cand):
            if cand.objective() < best.objective():
                return cand, cand
            else:
                return best, cand
        else:
            return best, curr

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
