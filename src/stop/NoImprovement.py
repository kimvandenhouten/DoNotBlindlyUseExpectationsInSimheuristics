from typing import Optional

from alns.State import State
from alns.stop.StoppingCriterion import StoppingCriterion
from numpy.random import RandomState


class NoImprovement(StoppingCriterion):
    """
    Criterion that stops if the best solution has not been improved
    after a number of iterations.

    Parameters
    ----------
    max_iterations
        The maximum number of non-improving iterations.
    max_budget
        The maximum number of iterations.
    """

    def __init__(self, max_iterations: int, max_budget: int):
        if max_iterations < 0:
            raise ValueError("max_iterations < 0 not understood.")

        self._max_iterations = max_iterations
        self._max_budget = max_budget
        self._target: Optional[float] = None
        self._counter = 0
        self._budget = 0

    @property
    def max_iterations(self) -> int:
        return self._max_iterations

    def __call__(self, rnd: RandomState, best: State, current: State) -> bool:
        if self._target is None or best.objective() < self._target:
            self._target = best.objective()
            self._counter = 0
        else:
            self._counter += 1
        self._budget += 1

        # The criterion is called before every iteration, so this allows exactly max_budget iterations, as MaxIterations does
        return self._counter >= self.max_iterations or self._budget > self._max_budget
