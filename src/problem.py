import logging

logger = logging.getLogger(__name__)


class Problem:
    def __init__(self, config):
        self.config = config
        self.var_factor = config["var_factor"]

    def load_data(self, instance_location):
        raise NotImplementedError("Subclasses should implement this!")

    def simulate(self, solution, sample):
        raise NotImplementedError("Subclasses should implement this!")

    def sampling(self):
        raise NotImplementedError("Subclasses should implement this!")

    def get_bounds(self):
        raise NotImplementedError("Subclasses should implement this!")

    def get_p_quantile(self, p: float):
        raise NotImplementedError("Subclasses should implement this!")

    def get_mean(self):
        raise NotImplementedError("Subclasses should implement this!")

    def set_deterministic_representation(self, mode: str, p: float):
        raise NotImplementedError("Subclasses should implement this!")

    def random_solution(self):
        raise NotImplementedError("Subclasses should implement this!")
