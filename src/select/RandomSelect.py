from src.select_strategies.SelectionScheme import StrategySelectionScheme


class RandomSelect(StrategySelectionScheme):
    """
    Randomly selects strategy with uniform probability. The operator
    pairs respect the operator coupling matrix.
    """

    def __call__(self, rnd):
        """
        Selects a (destroy, repair) operator pair with uniform probability.
        """
        idx = rnd.randint(self.num_strategies)

        return idx

    def update(self, s_idx, outcome):
        pass  # pragma: no cover
