import numpy as np

from core.domain import Grid


class Periodic:
    name = "Periodic"

    def apply(self, u: np.ndarray, grid: Grid, t: float) -> np.ndarray:
        u[0] = u[-2]
        u[-1] = u[1]
        return u


class Dirichlet:
    name = "Dirichlet"

    def __init__(self, left_value: float, right_value: float):
        self.left_value = left_value
        self.right_value = right_value

    def apply(self, u: np.ndarray, grid: Grid, t: float) -> np.ndarray:
        u[0] = self.left_value
        u[-1] = self.right_value
        return u


class Neumann:
    name = "Neumann"

    def apply(self, u: np.ndarray, grid: Grid, t: float) -> np.ndarray:
        u[0] = u[1]
        u[-1] = u[-2]
        return u


class DirichletNeumann:
    name = "Dirichlet-Neumann"

    def __init__(self, inlet_velocity: float):
        self.inlet_velocity = inlet_velocity

    def apply(self, u: np.ndarray, grid: Grid, t: float) -> np.ndarray:
        u[0] = self.inlet_velocity
        u[-1] = u[-2]
        return u
