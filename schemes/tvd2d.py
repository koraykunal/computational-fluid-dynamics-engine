from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid2D
    from core.protocols import Equation2D

from schemes.tvd import LIMITERS


class TVDScheme2D:
    def __init__(self, limiter: str = "Minmod"):
        self._limiter_fn = LIMITERS[limiter]
        self.name = f"TVD {limiter} 2D FD"

    def step(self, u: np.ndarray, equation: Equation2D, grid: Grid2D, t: float) -> np.ndarray:
        dx, dy, dt = grid.dx, grid.dy, grid.dt
        nu = equation.diffusion_coeff()
        interior = u[1:-1, 1:-1]
        eps = 1e-12

        fx = equation.flux_x(u)
        ax = equation.flux_jacobian_x(interior)
        forward_x = (fx[1:-1, 2:] - fx[1:-1, 1:-1]) / dx
        backward_x = (fx[1:-1, 1:-1] - fx[1:-1, :-2]) / dx
        conv_x = np.where(ax >= 0, backward_x, forward_x)

        du_xr = u[1:-1, 2:] - interior
        du_xl = interior - u[1:-1, :-2]
        r_x = du_xl / (du_xr + np.sign(du_xr) * eps)
        phi_x = self._limiter_fn(r_x)
        cfl_x = np.abs(ax) * dt / dx
        anti_x = phi_x * (1 - cfl_x) * du_xr / (2 * dx)
        corr_x = np.where(ax >= 0, anti_x, -anti_x)

        fy = equation.flux_y(u)
        ay = equation.flux_jacobian_y(interior)
        forward_y = (fy[2:, 1:-1] - fy[1:-1, 1:-1]) / dy
        backward_y = (fy[1:-1, 1:-1] - fy[:-2, 1:-1]) / dy
        conv_y = np.where(ay >= 0, backward_y, forward_y)

        du_yr = u[2:, 1:-1] - interior
        du_yl = interior - u[:-2, 1:-1]
        r_y = du_yl / (du_yr + np.sign(du_yr) * eps)
        phi_y = self._limiter_fn(r_y)
        cfl_y = np.abs(ay) * dt / dy
        anti_y = phi_y * (1 - cfl_y) * du_yr / (2 * dy)
        corr_y = np.where(ay >= 0, anti_y, -anti_y)

        diff_x = (u[1:-1, 2:] - 2 * interior + u[1:-1, :-2]) / dx ** 2
        diff_y = (u[2:, 1:-1] - 2 * interior + u[:-2, 1:-1]) / dy ** 2

        S = equation.source(interior, grid.X, grid.Y)

        u_new = u.copy()
        u_new[1:-1, 1:-1] = interior \
            - dt * (conv_x + conv_y) \
            - dt * (corr_x + corr_y) \
            + dt * nu * (diff_x + diff_y) \
            + dt * S
        return u_new
