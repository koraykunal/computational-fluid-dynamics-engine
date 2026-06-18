from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid2D
    from core.protocols import Equation2D


class LaxFriedrichsScheme2D:
    name = "Lax-Friedrichs 2D FD"

    def step(self, u: np.ndarray, equation: Equation2D, grid: Grid2D, t: float) -> np.ndarray:
        dx, dy, dt = grid.dx, grid.dy, grid.dt
        nu = equation.diffusion_coeff()
        interior = u[1:-1, 1:-1]

        fx = equation.flux_x(u)
        conv_x = (fx[1:-1, 2:] - fx[1:-1, :-2]) / (2 * dx)

        fy = equation.flux_y(u)
        conv_y = (fy[2:, 1:-1] - fy[:-2, 1:-1]) / (2 * dy)

        avg = 0.25 * (u[1:-1, 2:] + u[1:-1, :-2] + u[2:, 1:-1] + u[:-2, 1:-1])

        diff_x = (u[1:-1, 2:] - 2 * interior + u[1:-1, :-2]) / dx ** 2
        diff_y = (u[2:, 1:-1] - 2 * interior + u[:-2, 1:-1]) / dy ** 2

        S = equation.source(interior, grid.X, grid.Y)

        u_new = u.copy()
        u_new[1:-1, 1:-1] = avg - dt * (conv_x + conv_y) + dt * nu * (diff_x + diff_y) + dt * S
        return u_new
