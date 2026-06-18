from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid2D
    from core.protocols import Equation2D


class MacCormackScheme2D:
    name = "MacCormack 2D FD"

    def step(self, u: np.ndarray, equation: Equation2D, grid: Grid2D, t: float) -> np.ndarray:
        dx, dy, dt = grid.dx, grid.dy, grid.dt
        nu = equation.diffusion_coeff()
        interior = u[1:-1, 1:-1]

        fx = equation.flux_x(u)
        fy = equation.flux_y(u)
        diff_x = (u[1:-1, 2:] - 2 * interior + u[1:-1, :-2]) / dx ** 2
        diff_y = (u[2:, 1:-1] - 2 * interior + u[:-2, 1:-1]) / dy ** 2

        u_pred = u.copy()
        u_pred[1:-1, 1:-1] = interior \
            - (dt / dx) * (fx[1:-1, 2:] - fx[1:-1, 1:-1]) \
            - (dt / dy) * (fy[2:, 1:-1] - fy[1:-1, 1:-1]) \
            + dt * nu * (diff_x + diff_y)

        pred_int = u_pred[1:-1, 1:-1]
        fx_p = equation.flux_x(u_pred)
        fy_p = equation.flux_y(u_pred)
        diff_xp = (u_pred[1:-1, 2:] - 2 * pred_int + u_pred[1:-1, :-2]) / dx ** 2
        diff_yp = (u_pred[2:, 1:-1] - 2 * pred_int + u_pred[:-2, 1:-1]) / dy ** 2

        S_n = equation.source(interior, grid.X, grid.Y)
        S_pred = equation.source(pred_int, grid.X, grid.Y)

        u_new = u.copy()
        u_new[1:-1, 1:-1] = 0.5 * (interior + pred_int) \
            - 0.5 * (dt / dx) * (fx_p[1:-1, 1:-1] - fx_p[1:-1, :-2]) \
            - 0.5 * (dt / dy) * (fy_p[1:-1, 1:-1] - fy_p[:-2, 1:-1]) \
            + 0.5 * dt * nu * (diff_xp + diff_yp) \
            + 0.5 * dt * (S_n + S_pred)
        return u_new
