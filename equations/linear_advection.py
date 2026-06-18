import numpy as np


class LinearAdvection:
    name: str = "Linear Advection"

    def __init__(self, cx: float = 1.0, nu: float = 0.0) -> None:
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

    def analytical_solution(self, x: np.ndarray, t: float, u0_func) -> np.ndarray:
        return u0_func(x - self.cx * t)
