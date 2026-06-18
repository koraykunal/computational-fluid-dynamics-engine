import numpy as np


class AdvectionDiffusion:
    name: str = "Advection-Diffusion"

    def __init__(self, cx: float = 1.0, nu: float = 0.01) -> None:
        if nu <= 0:
            raise ValueError("nu must be positive")
        self.cx = cx
        self.nu = nu

    def flux(self, u: np.ndarray) -> np.ndarray:
        return self.cx * u

    def flux_jacobian(self, u: np.ndarray) -> np.ndarray:
        return np.full_like(u, self.cx)

    def diffusion_coeff(self) -> float:
        return self.nu

    def source(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)

    def analytical_gaussian(self, x: np.ndarray, t: float, center: float, sigma0: float, amplitude: float = 1.0) -> np.ndarray:
        sigma2 = sigma0 ** 2 + 2 * self.nu * t
        x_shifted = x - self.cx * t
        return amplitude * (sigma0 / np.sqrt(sigma2)) * np.exp(-((x_shifted - center) ** 2) / (2 * sigma2))
