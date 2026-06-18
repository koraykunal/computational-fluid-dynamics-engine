import numpy as np


class InviscidBurgers2D:
    name: str = "2D Inviscid Burgers"

    def __init__(self, epsilon: float = 0.0) -> None:
        self.epsilon = epsilon

    def flux_x(self, u: np.ndarray) -> np.ndarray:
        return 0.5 * u ** 2

    def flux_y(self, u: np.ndarray) -> np.ndarray:
        return 0.5 * u ** 2

    def flux_jacobian_x(self, u: np.ndarray) -> np.ndarray:
        return u

    def flux_jacobian_y(self, u: np.ndarray) -> np.ndarray:
        return u

    def diffusion_coeff(self) -> float:
        return self.epsilon

    def source(self, u: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)
