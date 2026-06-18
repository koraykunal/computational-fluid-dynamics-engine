import numpy as np


class DiffusionEquation2D:
    name: str = "2D Diffusion Equation"

    def __init__(self, nu: float = 0.01) -> None:
        if nu <= 0:
            raise ValueError("nu must be positive")
        self.nu = nu

    def flux_x(self, u: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)

    def flux_y(self, u: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)

    def flux_jacobian_x(self, u: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)

    def flux_jacobian_y(self, u: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)

    def diffusion_coeff(self) -> float:
        return self.nu

    def source(self, u: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)
