import copy

import numpy as np
import numpy.random as rnd
from alns.accept import SimulatedAnnealing
from alns.select import RouletteWheel
from alns.stop import MaxIterations

from src.problems.cvrp_problem import CVRPProblem
from src.solver import Solver
from src.solvers.ALNS import ALNS
from src.stop.NoImprovement import NoImprovement
from src.utils import get_logger

logger = get_logger(__name__)


class CVRPSolver(Solver):
    def __init__(self, problem: CVRPProblem, config, init=None, best=None):
        class Solution:
            """
            Solution state for CVRP. It has two data members, routes and unassigned.
            Routes is a list of list of integers, where each inner list corresponds to
            a single route denoting the sequence of customers to be visited. A route
            does not contain the start and end depot. Unassigned is a list of integers,
            each integer representing an unassigned customer.
            """

            def __init__(self, routes, unassigned=None):
                self.routes = routes
                self.unassigned = unassigned if unassigned is not None else []

            def copy(self):
                return Solution(copy.deepcopy(self.routes), self.unassigned.copy())

            def objective(self):
                """
                Computes the total route costs.
                """
                distance_costs = sum(route_cost(route) for route in self.routes)
                excessive_demands = sum(excessive_demand(route) for route in self.routes)

                penalty_costs = problem.penalty_coefficient * excessive_demands

                objective = distance_costs + penalty_costs

                return objective

            def check_capacity_feasible(self):
                feasible = True
                for route in self.routes:
                    total = problem.demand[route].sum()
                    if total <= problem.capacity:
                        feasible = False
                        print(f"Route {route} is infeasible")
                return feasible

            @property
            def cost(self):
                """
                Alias for objective method. Used for plotting.
                """
                return self.objective()

            def find_route(self, customer):
                """
                Return the route that contains the passed-in customer.
                """
                for route in self.routes:
                    if customer in route:
                        return route

                raise ValueError(f"Solution does not contain customer {customer}.")

            def solution(self):
                return self.routes

        self.Solution = Solution

        def excessive_demand(route):
            excessive_demand = max(problem.demand[route].sum() - problem.capacity, 0)
            return excessive_demand

        def route_cost(route):
            distances = problem.edge_weight
            tour = [0] + route + [0]

            return sum(distances[tour[idx]][tour[idx + 1]] for idx in range(len(tour) - 1))

        degree_of_destruction = 0.05
        customers_to_remove = int((problem.num_customers - 1) * degree_of_destruction)

        def random_removal(state, rnd_state):
            """
            Removes a number of randomly selected customers from the passed-in solution.
            """
            destroyed = state.copy()
            removed_customers = rnd_state.choice(range(1, problem.num_customers), customers_to_remove, replace=False)
            # print(f'removed customers {removed_customers}')
            for customer in removed_customers:
                # print(f'Remove customer from {state.routes}')
                destroyed.unassigned.append(customer)
                route = destroyed.find_route(customer)
                route.remove(customer)

            return remove_empty_routes(destroyed)

        def remove_empty_routes(state):
            """
            Remove empty routes after applying the destroy operator.
            """
            state.routes = [route for route in state.routes if len(route) != 0]
            return state

        def greedy_repair(state, rnd_state):
            """
            Inserts the unassigned customers in the best route. If there are no
            feasible insertions, then a new route is created.
            """
            rnd_state.shuffle(state.unassigned)

            while len(state.unassigned) != 0:
                customer = state.unassigned.pop()
                route, idx = best_insert(customer, state)

                if route is not None:
                    route.insert(idx, customer)
                else:
                    state.routes.append([customer])

            return state

        def best_insert(customer, state):
            """
            Finds the best feasible route and insertion idx for the customer.
            Return (None, None) if no feasible route insertions are found.
            """
            best_cost, best_route, best_idx = None, None, None

            for route in state.routes:
                for idx in range(len(route) + 1):
                    if can_insert(customer, route):  # This has been removed due to the repair function
                        cost = insert_cost(customer, route, idx)

                        if best_cost is None or cost < best_cost:
                            best_cost, best_route, best_idx = cost, route, idx

            # print(f'Best route: {best_route}')
            return best_route, best_idx

        def can_insert(customer, route):
            """
            Checks if inserting customer does not exceed vehicle capacity.
            """
            total = problem.demand[route].sum() + problem.demand[customer]
            return total <= problem.capacity

        def insert_cost(customer, route, idx):
            """
            Computes the insertion cost for inserting customer in route at idx.
            """
            dist = problem.edge_weight
            pred = 0 if idx == 0 else route[idx - 1]
            succ = 0 if idx == len(route) else route[idx]

            # Increase in cost of adding customer, minus cost of removing old edge
            return dist[pred][customer] + dist[customer][succ] - dist[pred][succ]

        def neighbors(customer):
            """
            Return the nearest neighbors of the customer, excluding the depot.
            """
            locations = np.argsort(problem.edge_weight[customer], kind="stable")
            return locations[locations != 0]

        def nearest_neighbor():
            """
            Build a solution by iteratively constructing routes, where the nearest
            customer is added until the route has met the vehicle capacity limit.
            """
            routes = []
            unvisited = set(range(1, problem.num_customers))

            while unvisited:
                route = [0]  # Start at the depot
                route_demands = 0

                while unvisited:
                    # Add the nearest unvisited customer to the route till max capacity
                    current = route[-1]
                    nearest = [nb for nb in neighbors(current) if nb in unvisited][0]

                    if route_demands + problem.demand[nearest] > problem.capacity:
                        break

                    route.append(nearest)
                    unvisited.remove(nearest)
                    route_demands += problem.demand[nearest]

                customers = route[1:]  # Remove the depot
                routes.append(customers)

            return Solution(routes)

        # Check whether an initial solution is given
        if init is None:
            init = nearest_neighbor()
        else:
            init = Solution(init.routes)
        self.init = init

        # Set best solution so far based on init
        if best is None:
            best = init.copy()
        else:
            best = Solution(best.routes)
        self.best = best

        # Compute initial objective value
        self.current = copy.deepcopy(self.init)
        objective = self.init.objective()
        print(f"Initial solution objective is {objective}.")

        # Set random seet of the ALNS
        alns = ALNS(rnd.RandomState(config["seed"]))
        alns.add_destroy_operator(random_removal)
        alns.add_repair_operator(greedy_repair)
        select = RouletteWheel([25, 5, 1, 0], 0.8, 1, 1)

        self.alns = alns
        self.select = select

        # Define accept function
        accept = SimulatedAnnealing(**config["accept_kwargs"])

        self.accept = accept

        super(CVRPSolver, self).__init__(config, self.init, self.best, self.current)

    def restart(self, routes):
        solution = self.Solution(routes)

        self.current = solution
        self.best = solution.copy()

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
