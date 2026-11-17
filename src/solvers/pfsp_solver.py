import copy
from copy import deepcopy
from typing import List, Optional, Tuple

import numpy as np
import numpy.random as rnd
from alns.accept import SimulatedAnnealing
from alns.select import AlphaUCB
from alns.stop import MaxIterations

from src.solver import Solver
from src.solvers.ALNS import ALNS
from src.stop.NoImprovement import NoImprovement
from src.utils import get_logger

logger = get_logger(__name__)


class PFSPSolver(Solver):
    def __init__(self, problem, config, init=None, best=None):
        def compute_completion_times(schedule):
            """
            Compute the completion time for each job of the passed-in schedule.
            """
            completion = np.zeros(problem.processing_times.shape, dtype=int)

            for idx, job in enumerate(schedule):
                for machine in range(problem.n_machines):
                    prev_job = completion[machine, schedule[idx - 1]] if idx > 0 else 0
                    prev_machine = completion[machine - 1, job] if machine > 0 else 0
                    processing = problem.processing_times[machine, job]

                    completion[machine, job] = max(prev_job, prev_machine) + processing

            return completion

        def compute_tardiness(schedule):
            completion_times = compute_completion_times(schedule)
            lateness = np.zeros(problem.n_jobs, dtype=int)

            for _, job in enumerate(schedule):
                lateness[job] = max(0, completion_times[-1, job] - problem.deadlines[job])

            tardiness = np.max(lateness)

            return tardiness

        class Solution:
            def __init__(self, schedule: List[int], unassigned: Optional[List[int]] = None):
                self.schedule = schedule
                self.unassigned = unassigned if unassigned is not None else []

            def objective(self):
                return compute_tardiness(self.schedule)

            def insert(self, job: int, idx: int):
                self.schedule.insert(idx, job)

            def opt_insert(self, job: int):
                """
                Optimally insert the job in the current schedule.
                """
                idcs_costs = all_insert_cost(self.schedule, job)
                idx, _ = min(idcs_costs, key=lambda idx_cost: idx_cost[1])
                self.insert(job, idx)

            def remove(self, job: int):
                self.schedule.remove(job)

            def solution(self):
                return self.schedule

        self.Solution = Solution

        def all_insert_cost(schedule: List[int], job: int) -> List[Tuple[int, float]]:
            """
            Computes all partial makespans when inserting a job in the schedule.
            O(nm) using Taillard's acceleration. Returns a list of tuples of the
            insertion index and the resulting makespan.

            [1] Taillard, E. (1990). Some efficient heuristic methods for the
            flow shop sequencing problem. European Journal of Operational Research,
            47(1), 65-74.
            """
            k = len(schedule) + 1
            m = problem.processing_times.shape[0]
            p = problem.processing_times

            # Earliest completion of schedule[j] on machine i before insertion
            e = np.zeros((m + 1, k))
            for j in range(k - 1):
                for i in range(m):
                    e[i, j] = max(e[i, j - 1], e[i - 1, j]) + p[i, schedule[j]]

            # Duration between starting time and final makespan
            q = np.zeros((m + 1, k))
            for j in range(k - 2, -1, -1):
                for i in range(m - 1, -1, -1):
                    q[i, j] = max(q[i + 1, j], q[i, j + 1]) + p[i, schedule[j]]

            # Earliest relative completion time
            f = np.zeros((m + 1, k))
            for l in range(k):
                for i in range(m):
                    f[i, l] = max(f[i - 1, l], e[i, l - 1]) + p[i, job]

            # Partial makespan; drop the last (dummy) row of q
            M = np.max(f + q, axis=0)

            return [(idx, M[idx]) for idx in np.argsort(M, kind="stable")]

        def random_removal(state: Solution, rnd_state, n_remove=2) -> Solution:
            """
            Randomly remove a number jobs from the solution.
            """
            destroyed = deepcopy(state)

            for job in rnd_state.choice(problem.n_jobs, n_remove, replace=False):
                destroyed.unassigned.append(job)
                destroyed.schedule.remove(job)

            return destroyed

        def adjacent_removal(state: Solution, rnd_state, n_remove=2) -> Solution:
            """
            Randomly remove a number adjacent jobs from the solution.
            """
            destroyed = deepcopy(state)

            start = rnd_state.randint(problem.n_jobs - n_remove)
            jobs_to_remove = [state.schedule[start + idx] for idx in range(n_remove)]

            for job in jobs_to_remove:
                destroyed.unassigned.append(job)
                destroyed.schedule.remove(job)

            return destroyed

        def greedy_repair(state: Solution, rnd_state, **kwargs) -> Solution:
            """
            Greedily insert the unassigned jobs back into the schedule. The jobs are
            inserted in non-decreasing order of total processing times.
            """
            state.unassigned.sort(key=lambda j: sum(problem.processing_times[:, j]))

            while len(state.unassigned) != 0:
                job = state.unassigned.pop()  # largest total processing time first
                state.opt_insert(job)

            return state

        def NEH(processing_times: np.ndarray) -> Solution:
            """
            Schedules jobs in decreasing order of the total processing times.

            [1] Nawaz, M., Enscore Jr, E. E., & Ham, I. (1983). A heuristic algorithm
            for the m-machine, n-job flow-shop sequencing problem. Omega, 11(1), 91-95.
            """
            largest_first = np.argsort(processing_times.sum(axis=0), kind="stable").tolist()[::-1]
            solution = Solution([largest_first.pop(0)], [])

            for job in largest_first:
                solution.opt_insert(job)

            return solution

        # Check whether an initial solution is given
        if init is None:
            # Construct initial solution with heuristic
            self.init = NEH(problem.processing_times)
            logger.info(f"Initial schedule is {self.init.schedule}")
        else:
            # Warmstart initial solution
            logger.info(f"Warm start the algorithm with initial schedule {init}")
            self.init = Solution(init.schedule)

        # Set best solution so far based on init
        if best is None:
            self.best = copy.copy(self.init)
        else:
            self.best = Solution(best.schedule)

        # Compute initial objective value
        self.current = copy.deepcopy(self.init)
        objective = self.init.objective()
        print(f"Initial solution objective is {objective}.")

        # Set random seet of the ALNS
        alns = ALNS(rnd.RandomState(config["seed"]))

        # Add destroy operators
        alns.add_destroy_operator(random_removal)
        alns.add_destroy_operator(adjacent_removal)

        # Add repair operators
        alns.add_repair_operator(greedy_repair)

        # Define selection function
        select = AlphaUCB(
            scores=[5, 2, 1, 0.5],
            alpha=0.05,
            num_destroy=len(alns.destroy_operators),
            num_repair=len(alns.repair_operators),
        )

        self.alns = alns
        self.select = select

        # Define accept function
        accept = SimulatedAnnealing(**config["accept_kwargs"])

        self.accept = accept

        super(PFSPSolver, self).__init__(config, self.init, self.best, self.current)

    def restart(self, schedule):
        self.current = self.Solution(schedule)
        self.best = self.Solution(schedule)

        self.accept = SimulatedAnnealing(**self.config["accept_kwargs"])

    def run_solver_fixed_budget(self, epochs):
        stop = MaxIterations(epochs)
        self.current, self.best, self.select, iterations = self.alns.iterate_adjusted(
            self.current, self.best, self.select, self.accept, stop
        )
        return iterations

    def run_solver_max_iters_no_improv(self, max_iters_no_improv, max_budget):
        stop = NoImprovement(max_iters_no_improv, max_budget)
        self.current, self.best, self.select, iterations = self.alns.iterate_adjusted(
            self.current, self.best, self.select, self.accept, stop
        )
        return iterations
