import random

import numpy as np
import vrplib
from scipy.stats import geom, poisson

from src.problem import Problem


class CVRPProblem(Problem):
    def __init__(self, config):
        super().__init__(config)

        # Use vrplib build-in method to read data instance
        data = vrplib.read_instance(config["instance_location"])
        self.deterministic_demand = data["demand"]
        self.num_customers = len(self.deterministic_demand)
        self.edge_weight = data["edge_weight"]
        self.capacity = data["capacity"]

        # Additional problem settings from config
        self.penalty_coefficient = config["penalty_coefficient"]

        # Distributional settings
        self.distribution = config["distribution"]
        self.var_factor = config["var_factor"]

        # Default is to set the processing times to the mean
        self.demand = self.get_mean()

    def set_deterministic_representation(self, mode="mean", p=0.5):
        if mode == "mean":
            self.demand = self.get_mean()
        elif mode == "quantile":
            # The strategy labelled 1 uses p = 0.9999, since quantiles are defined for p in (0, 1); see the paper
            self.demand = self.get_p_quantile(0.9999 if p == 1 else p)
        else:
            raise NotImplementedError("Unknown mode {}".format(mode))

    def sampling(self):
        # We can draw a random demand vectors from the distributions
        random_sample = np.zeros(self.num_customers, dtype=int)  # Initialize an array for the samples
        if self.distribution == "uniform" or self.distribution == "uniform_from_geom":
            lb, ub = self.get_bounds()
            for i in range(self.num_customers):
                random_sample[i] = np.random.randint(lb[i], ub[i] + 1)
        elif self.distribution == "poisson":
            for i in range(self.num_customers):
                a = self.deterministic_demand[i]
                random_sample[i] = a + np.random.poisson(self.var_factor)
        elif self.distribution == "geometric":
            a = self.deterministic_demand
            # One independent draw per customer, as X = a + Z holds for each parameter
            random_sample = a + geom(p=self.var_factor).rvs(len(a))
        else:
            print(f"Unknown distribution {self.distribution}")
        return random_sample

    def get_bounds(self):
        if self.distribution == "uniform":

            def get_bounds(a):
                lb = max(0, np.round(a - self.var_factor * np.sqrt(a)))
                ub = np.round(a + self.var_factor * np.sqrt(a))
                return int(lb), int(ub)

        elif self.distribution == "uniform_from_geom":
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
        lower_bounds = np.zeros(self.num_customers, dtype=int)
        upper_bounds = np.zeros(self.num_customers, dtype=int)
        for i in range(self.num_customers):
            lb, ub = get_bounds(self.deterministic_demand[i])
            lower_bounds[i] = lb
            upper_bounds[i] = ub

        return lower_bounds, upper_bounds

    def get_mean(self):
        if self.distribution == "uniform" or self.distribution == "uniform_from_geom":
            lb, ub = self.get_bounds()
            mean = (lb + ub) / 2
        elif self.distribution == "poisson":
            mean = self.deterministic_demand + self.var_factor
        elif self.distribution == "geometric":
            a = self.deterministic_demand
            mean = geom(p=self.var_factor, loc=a).mean()
        else:
            raise NotImplementedError(f"Unknown distribution {self.distribution}")
        return mean

    def get_p_quantile(self, p):
        if self.distribution == "uniform" or self.distribution == "uniform_from_geom":
            lb, ub = self.get_bounds()
            # p-quantile inf{x : G(x) >= p} of the discrete uniform distribution on {lb, ..., ub}
            n = ub - lb + 1
            return (lb + np.ceil(p * n) - 1).astype(int)
        elif self.distribution == "poisson":
            a = self.deterministic_demand
            p_quantile = poisson.ppf(p, mu=self.var_factor) + a
            return p_quantile
        elif self.distribution == "geometric":
            a = self.deterministic_demand
            p_quantile = geom.ppf(q=p, loc=a, p=self.var_factor)
            return p_quantile
        else:
            raise NotImplementedError(f"Unknown distribution {self.distribution}")

    def simulate(self, solution, sample):
        """
        Computes the total route costs and a penalty for the capacity violations.
        """

        def route_cost(route):
            distances = self.edge_weight
            tour = [0] + route + [0]

            return sum(distances[tour[idx]][tour[idx + 1]] for idx in range(len(tour) - 1))

        def excessive_demand(route):
            excessive_demand = max(sample[route].sum() - self.capacity, 0)
            return excessive_demand

        if isinstance(solution, list):
            routes = solution

        elif isinstance(solution, np.ndarray):
            routes = solution

        else:
            routes = solution.routes

        distance_costs = sum(route_cost(route) for route in routes)

        excessive_demands = sum(excessive_demand(route) for route in routes)

        penalty_costs = self.penalty_coefficient * excessive_demands

        objective = distance_costs + penalty_costs

        return objective

    def random_solution(self):
        "Triggering a new random solution"
        num_items = self.num_customers
        num_groups = random.randint(1, round(num_items / 2))  # Randomly choose the number of groups (routes)
        values = list(range(1, num_items))
        random.shuffle(values)

        # Start by giving every group one item
        solution = [[values[i]] for i in range(num_groups)]

        # Randomly assign all remaining items
        for value in values[num_groups:]:
            group = random.randrange(num_groups)
            solution[group].append(value)

        return solution
