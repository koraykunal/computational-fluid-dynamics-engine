from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid2D
    from core.protocols import Equation2D


class LaxWendroffScheme2D:
    name = "Lax-Wendroff 2D FD"

    def step(self, u: np.ndarray, equation: Equation2D, grid: Grid2D, t: float) -> np.ndarray:
        dx, dy, dt = grid.dx, grid.dy, grid.dt
        nu = equation.diffusion_coeff()
        interior = u[1:-1, 1:-1]

        fx = equation.flux_x(u)
        fy = equation.flux_y(u)

        u_half_xr = 0.5 * (u[1:-1, 2:] + interior) - 0.5 * (dt / dx) * (fx[1:-1, 2:] - fx[1:-1, 1:-1])
        u_half_xl = 0.5 * (interior + u[1:-1, :-2]) - 0.5 * (dt / dx) * (fx[1:-1, 1:-1] - fx[1:-1, :-2])

        u_half_yr = 0.5 * (u[2:, 1:-1] + interior) - 0.5 * (dt / dy) * (fy[2:, 1:-1] - fy[1:-1, 1:-1])
        u_half_yl = 0.5 * (interior + u[:-2, 1:-1]) - 0.5 * (dt / dy) * (fy[1:-1, 1:-1] - fy[:-2, 1:-1])

        fxh_r = equation.flux_x(u_half_xr)
        fxh_l = equation.flux_x(u_half_xl)
        fyh_r = equation.flux_y(u_half_yr)
        fyh_l = equation.flux_y(u_half_yl)

        conv_x = (fxh_r - fxh_l) / dx
        conv_y = (fyh_r - fyh_l) / dy

        diff_x = (u[1:-1, 2:] - 2 * interior + u[1:-1, :-2]) / dx ** 2
        diff_y = (u[2:, 1:-1] - 2 * interior + u[:-2, 1:-1]) / dy ** 2

        S = equation.source(interior, grid.X, grid.Y)

        u_new = u.copy()
        u_new[1:-1, 1:-1] = interior - dt * (conv_x + conv_y) + dt * nu * (diff_x + diff_y) + dt * S
        return u_new
