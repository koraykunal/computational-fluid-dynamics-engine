from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid
    from core.protocols import Equation


class LaxFriedrichsScheme:
    name = "Lax-Friedrichs FD"

    def step(self, u: np.ndarray, equation: Equation, grid: Grid, t: float) -> np.ndarray:
        dx, dt = grid.dx, grid.dt
        nu = equation.diffusion_coeff()
        interior = u[1:-1]

        f = equation.flux(u)
        conv = (f[2:] - f[:-2]) / (2 * dx)

        avg = 0.5 * (u[2:] + u[:-2])

        diff = (u[2:] - 2 * interior + u[:-2]) / dx ** 2

        S = equation.source(interior, grid.x)

        u_new = u.copy()
        u_new[1:-1] = avg - dt * conv + dt * nu * diff + dt * S
        return u_new
