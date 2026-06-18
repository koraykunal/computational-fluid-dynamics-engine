from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid
    from core.protocols import Equation

try:
    import numba as nb
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

from equations.burgers import BurgersEquation

if HAS_NUMBA:
    @nb.njit
    def _central1d_kernel(u, dx, dt, nu):
        n = len(u)
        u_new = u.copy()
        dx2 = 2.0 * dx
        dx_sq = dx * dx
        for i in range(1, n - 1):
            uij = u[i]
            fx_ip = 0.5 * u[i + 1] * u[i + 1]
            fx_im = 0.5 * u[i - 1] * u[i - 1]
            conv = (fx_ip - fx_im) / dx2
            diff = (u[i + 1] - 2 * uij + u[i - 1]) / dx_sq
            u_new[i] = uij + dt * (-conv + nu * diff)
        return u_new


def _central1d_numpy(u, equation, grid):
    dx, dt = grid.dx, grid.dt
    nu = equation.diffusion_coeff()
    interior = u[1:-1]

    f = equation.flux(u)
    conv = (f[2:] - f[:-2]) / (2 * dx)

    diff = (u[2:] - 2 * interior + u[:-2]) / dx ** 2

    S = equation.source(interior, grid.x)

    u_new = u.copy()
    u_new[1:-1] = interior - dt * conv + dt * nu * diff + dt * S
    return u_new


class ExplicitCentralScheme:
    name = "Explicit Central FD"

    def __init__(self, use_numba: bool = True):
        self._use_numba = use_numba and HAS_NUMBA

    def step(self, u: np.ndarray, equation: Equation, grid: Grid, t: float) -> np.ndarray:
        if self._use_numba and isinstance(equation, BurgersEquation):
            return _central1d_kernel(u, grid.dx, grid.dt, equation.diffusion_coeff())
        return _central1d_numpy(u, equation, grid)
