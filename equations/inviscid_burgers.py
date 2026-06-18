import numpy as np


class InviscidBurgers:
    name: str = "Inviscid Burgers"

    def __init__(self, epsilon: float = 0.0) -> None:
        self.epsilon = epsilon

    def flux(self, u: np.ndarray) -> np.ndarray:
        return 0.5 * u ** 2

    def flux_jacobian(self, u: np.ndarray) -> np.ndarray:
        return u

    def diffusion_coeff(self) -> float:
        return self.epsilon

    def source(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)
