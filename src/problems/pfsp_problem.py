import random

import numpy as np
from scipy.stats import geom, poisson

from src.problem import Problem


class PFSPTardinessProblem(Problem):
    def __init__(self, config):
        super().__init__(config)
        instance_location = config["instance_location"]
        with open(instance_location, "r") as fi:
            lines = fi.readlines()
            self.n_jobs, self.n_machines = [int(num) for num in lines[1].split()]
            proc_time_lines = lines[3 : 3 + self.n_machines]
            self.deterministic_processing_times = np.genfromtxt(proc_time_lines, dtype=int)
            self.deadlines = np.genfromtxt(lines[4 + self.n_machines :], dtype=int)

        # Set distribution
        self.distribution = config["distribution"]

        # Default is to set the processing times to the mean
        self.processing_times = self.get_mean()

    def set_deterministic_representation(self, mode="mean", p=0.5):
        if mode == "mean":
            self.processing_times = self.get_mean()
        elif mode == "quantile":
            # The strategy labelled 1 uses p = 0.9999, since quantiles are defined for p in (0, 1); see the paper
            self.processing_times = self.get_p_quantile(0.9999 if p == 1 else p)
        else:
            raise NotImplementedError("Unknown mode {}".format(mode))

    def sampling(self):
        random_sample = np.zeros(self.deterministic_processing_times.shape, dtype=int)
        if self.distribution == "uniform" or self.distribution == "uniform_from_geom":
            lower_bound, upper_bound = self.get_bounds()
        for i in range(self.deterministic_processing_times.shape[0]):
            for j in range(self.deterministic_processing_times.shape[1]):
                a = self.deterministic_processing_times[i][j]
                if self.distribution == "uniform" or self.distribution == "uniform_from_geom":
                    lb, ub = lower_bound[i, j], upper_bound[i, j]
                    random_sample[i, j] = np.random.randint(lb, ub + 1)
                elif self.distribution == "poisson":
                    random_sample[i, j] = a + np.random.poisson(self.var_factor)
                elif self.distribution == "geometric":
                    random_sample[i, j] = a + geom(p=self.var_factor).rvs(1)
                else:
                    raise NotImplementedError(f"Unkown distribution {self.distribution}")
        return random_sample

    def get_bounds(self):
        if self.distribution == "uniform":

            def get_bounds(a):
                lb = max(1, np.round(a - self.var_factor * np.sqrt(a)))
                ub = np.round(a + self.var_factor * np.sqrt(a))
                return int(lb), int(ub)

        elif self.distribution == "uniform_from_geom":
            """This is a uniform distribution that is inspired by the geometric in terms of variance"""
            _, variance, _, _ = geom(p=self.var_factor).stats(moments="mvsk")
            # Generate a discrete uniform distribution with the same variance
            uniform_range = int(np.sqrt(12 * variance))  # Solve for range size

            def get_bounds(a):
                lb = np.round(max(0, a - uniform_range // 2))
                ub = np.round(max(0, a + uniform_range // 2))
                return int(lb), int(ub)

        else:
            raise NotImplementedError("Unknown get_bounds for this distribution")

        # We can draw a random processing time vector from the distributions
        # Initialize an array for the lower bound
        lower_bounds = np.zeros((self.deterministic_processing_times.shape[0], self.deterministic_processing_times.shape[1]), dtype=int)
        # Initialize an array for the upper bound
        upper_bounds = np.zeros((self.deterministic_processing_times.shape[0], self.deterministic_processing_times.shape[1]), dtype=int)

        for i in range(self.deterministic_processing_times.shape[0]):
            for j in range(self.deterministic_processing_times.shape[1]):
                lb, ub = get_bounds(self.deterministic_processing_times[i, j])

                lower_bounds[i, j] = lb
                upper_bounds[i, j] = ub

        return lower_bounds, upper_bounds

    def get_mean(self):
        if self.distribution == "uniform" or self.distribution == "uniform_from_geom":
            lb, ub = self.get_bounds()
            mean = np.round((lb + ub) / 2)
            return mean
        elif self.distribution == "poisson":
            a = self.deterministic_processing_times
            mean = self.var_factor + a
            return mean
        elif self.distribution == "geometric":
            a = self.deterministic_processing_times
            mean = geom(p=self.var_factor, loc=a).mean()
            return mean
        else:
            raise NotImplementedError("get_mean not implemented for this distribution")

    def get_p_quantile(self, p):
        """
        :param p:
        :return: p-quantile
        """
        if self.distribution == "uniform" or self.distribution == "uniform_from_geom":
            lb, ub = self.get_bounds()
            # p-quantile inf{x : G(x) >= p} of the discrete uniform distribution on {lb, ..., ub}
            n = ub - lb + 1
            return (lb + np.ceil(p * n) - 1).astype(int)
        elif self.distribution == "poisson":
            a = self.deterministic_processing_times
            p_quantile = a + poisson.ppf(q=p, mu=self.var_factor)
            return p_quantile
        elif self.distribution == "geometric":
            a = self.deterministic_processing_times
            p_quantile = geom.ppf(q=p, loc=a, p=self.var_factor)
            return p_quantile
        else:
            raise NotImplementedError(f"get_p_quantile not implemented for this distribution {self.distribution}")

    def simulate(self, solution, sample):
        schedule = solution if isinstance(solution, list) or isinstance(solution, np.ndarray) else solution.schedule

        def compute_completion_times():
            completion = np.zeros(self.processing_times.shape, dtype=int)
            for idx, job in enumerate(schedule):
                for machine in range(self.n_machines):
                    prev_job = completion[machine, schedule[idx - 1]] if idx > 0 else 0
                    prev_machine = completion[machine - 1, job] if machine > 0 else 0
                    processing = sample[machine, job]
                    completion[machine, job] = max(prev_job, prev_machine) + processing
            return completion

        def compute_tardiness():
            completion_times = compute_completion_times()
            lateness = np.maximum(0, completion_times[-1] - self.deadlines)
            return np.max(lateness)

        return compute_tardiness()

    def random_solution(self):
        """
        Generate a random feasible PFSP solution.

        A feasible PFSP solution is a permutation of all jobs.
        """
        solution = list(range(self.n_jobs))
        random.shuffle(solution)

        return solution
