from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid
    from core.protocols import Equation


class MacCormackScheme:
    name = "MacCormack FD"

    def step(self, u: np.ndarray, equation: Equation, grid: Grid, t: float) -> np.ndarray:
        dx, dt = grid.dx, grid.dt
        nu = equation.diffusion_coeff()

        f = equation.flux(u)
        diff = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx ** 2

        u_pred = u.copy()
        u_pred[1:-1] = u[1:-1] - (dt / dx) * (f[2:] - f[1:-1]) + dt * nu * diff

        f_pred = equation.flux(u_pred)
        diff_pred = (u_pred[2:] - 2 * u_pred[1:-1] + u_pred[:-2]) / dx ** 2

        S_n = equation.source(u[1:-1], grid.x)
        S_pred = equation.source(u_pred[1:-1], grid.x)

        u_new = u.copy()
        u_new[1:-1] = 0.5 * (u[1:-1] + u_pred[1:-1]) \
            - 0.5 * (dt / dx) * (f_pred[1:-1] - f_pred[:-2]) \
            + 0.5 * dt * nu * diff_pred \
            + 0.5 * dt * (S_n + S_pred)
        return u_new
