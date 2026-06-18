from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid
    from core.protocols import Equation


class LaxWendroffScheme:
    name = "Lax-Wendroff FD"

    def step(self, u: np.ndarray, equation: Equation, grid: Grid, t: float) -> np.ndarray:
        dx, dt = grid.dx, grid.dt
        nu = equation.diffusion_coeff()
        interior = u[1:-1]

        f = equation.flux(u)

        u_half_right = 0.5 * (u[2:] + u[1:-1]) - 0.5 * (dt / dx) * (f[2:] - f[1:-1])
        u_half_left = 0.5 * (u[1:-1] + u[:-2]) - 0.5 * (dt / dx) * (f[1:-1] - f[:-2])

        f_half_right = equation.flux(u_half_right)
        f_half_left = equation.flux(u_half_left)

        diff = (u[2:] - 2 * interior + u[:-2]) / dx ** 2

        S = equation.source(interior, grid.x)

        u_new = u.copy()
        u_new[1:-1] = interior - (dt / dx) * (f_half_right - f_half_left) + dt * nu * diff + dt * S
        return u_new
