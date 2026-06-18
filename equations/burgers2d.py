import numpy as np


class BurgersEquation2D:
    name: str = "2D Burgers Equation"

    def __init__(self, nu: float = 0.01) -> None:
        if nu <= 0:
            raise ValueError("nu must be positive (inviscid case not supported)")
        self.nu = nu

    def flux_x(self, u: np.ndarray) -> np.ndarray:
        return 0.5 * u ** 2

    def flux_y(self, u: np.ndarray) -> np.ndarray:
        return self.flux_x(u)

    def flux_jacobian_x(self, u: np.ndarray) -> np.ndarray:
        return u

    def flux_jacobian_y(self, u: np.ndarray) -> np.ndarray:
        return u

    def diffusion_coeff(self) -> float:
        return self.nu

    def source(self, u: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)
