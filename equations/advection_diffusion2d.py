import numpy as np


class AdvectionDiffusion2D:
    name: str = "2D Advection-Diffusion"

    def __init__(self, cx: float = 1.0, cy: float = 0.0, nu: float = 0.01) -> None:
        if nu <= 0:
            raise ValueError("nu must be positive")
        self.cx = cx
        self.cy = cy
        self.nu = nu

    def flux_x(self, u: np.ndarray) -> np.ndarray:
        return self.cx * u

    def flux_y(self, u: np.ndarray) -> np.ndarray:
        return self.cy * u

    def flux_jacobian_x(self, u: np.ndarray) -> np.ndarray:
        return np.full_like(u, self.cx)

    def flux_jacobian_y(self, u: np.ndarray) -> np.ndarray:
        return np.full_like(u, self.cy)

    def diffusion_coeff(self) -> float:
        return self.nu

    def source(self, u: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return np.zeros_like(u)
