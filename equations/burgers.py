import numpy as np


class BurgersEquation:
    name: str = "Burgers Equation"

    def __init__(self, nu: float = 0.01) -> None:
        if nu <= 0:
            raise ValueError("nu must be positive (inviscid case not supported)")
        self.nu = nu

    def flux(self, u: np.ndarray) -> np.ndarray:
        return 0.5 * u ** 2

    def flux_jacobian(self, u: np.ndarray) -> np.ndarray:
        return u

    def diffusion_coeff(self) -> float:
        return self.nu

    def source(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)
