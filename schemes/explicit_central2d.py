from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid2D
    from core.protocols import Equation2D

try:
    import numba as nb
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

from equations.burgers2d import BurgersEquation2D

if HAS_NUMBA:
    @nb.njit
    def _central2d_kernel(u, dx, dy, dt, nu):
        ny_g, nx_g = u.shape
        u_new = u.copy()
        dx2 = 2.0 * dx
        dy2 = 2.0 * dy
        dx_sq = dx * dx
        dy_sq = dy * dy
        for j in range(1, ny_g - 1):
            for i in range(1, nx_g - 1):
                uij = u[j, i]

                fx_ip = 0.5 * u[j, i + 1] * u[j, i + 1]
                fx_im = 0.5 * u[j, i - 1] * u[j, i - 1]
                conv_x = (fx_ip - fx_im) / dx2

                fy_jp = 0.5 * u[j + 1, i] * u[j + 1, i]
                fy_jm = 0.5 * u[j - 1, i] * u[j - 1, i]
                conv_y = (fy_jp - fy_jm) / dy2

                diff_x = (u[j, i + 1] - 2 * uij + u[j, i - 1]) / dx_sq
                diff_y = (u[j + 1, i] - 2 * uij + u[j - 1, i]) / dy_sq

                u_new[j, i] = uij + dt * (-conv_x - conv_y + nu * (diff_x + diff_y))
        return u_new


def _central2d_numpy(u, equation, grid):
    dx, dy, dt = grid.dx, grid.dy, grid.dt
    nu = equation.diffusion_coeff()
    interior = u[1:-1, 1:-1]

    fx = equation.flux_x(u)
    conv_x = (fx[1:-1, 2:] - fx[1:-1, :-2]) / (2 * dx)

    fy = equation.flux_y(u)
    conv_y = (fy[2:, 1:-1] - fy[:-2, 1:-1]) / (2 * dy)

    diff_x = (u[1:-1, 2:] - 2 * interior + u[1:-1, :-2]) / dx ** 2
    diff_y = (u[2:, 1:-1] - 2 * interior + u[:-2, 1:-1]) / dy ** 2

    rhs = -conv_x - conv_y + nu * (diff_x + diff_y)

    S = equation.source(interior, grid.X, grid.Y)
    rhs += S

    u_new = u.copy()
    u_new[1:-1, 1:-1] = interior + dt * rhs
    return u_new


class ExplicitCentralScheme2D:
    name = "Explicit Central 2D FD"

    def __init__(self, use_numba: bool = True):
        self._use_numba = use_numba and HAS_NUMBA

    def step(self, u: np.ndarray, equation: Equation2D, grid: Grid2D, t: float) -> np.ndarray:
        if self._use_numba and isinstance(equation, BurgersEquation2D):
            return _central2d_kernel(u, grid.dx, grid.dy, grid.dt, equation.diffusion_coeff())
        return _central2d_numpy(u, equation, grid)
