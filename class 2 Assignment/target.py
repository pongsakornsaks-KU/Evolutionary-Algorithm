import numpy as np
from typing import Union, List, Tuple
import numbers

class Target:
    SUPPORTED_ARRAY = [tuple, list, np.ndarray]

    def __init__(self, objectives: Union[List, Tuple, np.ndarray, int, float] = None,
                 weights: Union[List, Tuple, np.ndarray] = None) -> None:
        self._objectives, self._weights, self._fitness = None, None, None
        self.set_objectives(objectives)
        self.set_weights(weights)
        self.calculate_fitness(self.weights)

    def copy(self) -> 'Target':
        return Target(self.objectives, self.weights)

    @property
    def objectives(self):
        return self._objectives

    def set_objectives(self, objs):
        if objs is None:
            raise ValueError(f"Invalid objectives. It should be a list, tuple, np.array, int or float.")
        else:
            if type(objs) not in self.SUPPORTED_ARRAY:
                if isinstance(objs, numbers.Number):
                    objs = [objs]
                else:
                    raise ValueError(f"Invalud objectives. It should be a list, tuple, np.ndarray, int or float.")
            objs = np.array(objs).flatten()
        self._objectives = objs

    @property
    def weights(self) -> np.ndarray:
        return self._weights

    def set_weights(self, weights):
        if weights is None:
            weights = np.ones(len(self.objectives))
        else:
            if type(weights) not in self.SUPPORTED_ARRAY:
                if isinstance(weights, numbers.Number):
                    weights = [weights, ] * len(self.objectives)
                else:
                    raise ValueError(f"Invalud weights. It should be a list, tuple, np.ndarray.")
            weights = np.array(weights).flatten()
        self._weights = weights

    @property
    def fitness(self):
        return self._fitness

    def calculate_fitness(self, weights: Union[List, Tuple, np.ndarray]) -> None:
        if not (type(weights) in self.SUPPORTED_ARRAY and len(weights) == len(self.objectives)):
            self.set_weights(None)
            weights = self.weights
        self._fitness = np.dot(weights, self.objectives)

    def __str__(self):
        return f"Objectives: {self.objectives}, Fitness: {self.fitness}"