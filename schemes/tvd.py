from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid
    from core.protocols import Equation


def _minmod(r: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.minimum(r, 1.0))


def _superbee(r: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.maximum(np.minimum(2 * r, 1.0), np.minimum(r, 2.0)))


LIMITERS = {"Minmod": _minmod, "Superbee": _superbee}


class TVDScheme:
    def __init__(self, limiter: str = "Minmod"):
        self._limiter_fn = LIMITERS[limiter]
        self.name = f"TVD {limiter} FD"

    def step(self, u: np.ndarray, equation: Equation, grid: Grid, t: float) -> np.ndarray:
        dx, dt = grid.dx, grid.dt
        nu = equation.diffusion_coeff()
        interior = u[1:-1]

        f = equation.flux(u)
        a = equation.flux_jacobian(interior)

        forward = (f[2:] - f[1:-1]) / dx
        backward = (f[1:-1] - f[:-2]) / dx
        conv = np.where(a >= 0, backward, forward)

        du_r = u[2:] - u[1:-1]
        du_l = u[1:-1] - u[:-2]
        eps = 1e-12

        r = du_l / (du_r + np.sign(du_r) * eps)
        phi = self._limiter_fn(r)

        cfl = np.abs(a) * dt / dx
        anti_diff = phi * (1 - cfl) * du_r / (2 * dx)
        correction = np.where(a >= 0, anti_diff, -anti_diff)

        diff = (u[2:] - 2 * interior + u[:-2]) / dx ** 2
        S = equation.source(interior, grid.x)

        u_new = u.copy()
        u_new[1:-1] = interior - dt * conv - dt * correction + dt * nu * diff + dt * S
        return u_new
