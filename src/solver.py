class Solver:
    def __init__(self, config, init=None, best=None, current=None):
        self.config = config
        self.init_solution = init
        self.best_solution = best
        self.current_solution = current

    def run_solver_fixed_budget(self, iters):
        raise NotImplementedError

    def run_solver_max_iters_no_improv(self, iters):
        raise NotImplementedError
