import numpy as np


class DiffusionEquation:
    name: str = "Diffusion Equation"

    def __init__(self, nu: float = 0.01) -> None:
        if nu <= 0:
            raise ValueError("nu must be positive")
        self.nu = nu

    def flux(self, u: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)

    def flux_jacobian(self, u: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)

    def diffusion_coeff(self) -> float:
        return self.nu

    def source(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)

    def analytical_gaussian(self, x: np.ndarray, t: float, center: float, sigma0: float, amplitude: float = 1.0) -> np.ndarray:
        sigma2 = sigma0 ** 2 + 2 * self.nu * t
        return amplitude * (sigma0 / np.sqrt(sigma2)) * np.exp(-((x - center) ** 2) / (2 * sigma2))
