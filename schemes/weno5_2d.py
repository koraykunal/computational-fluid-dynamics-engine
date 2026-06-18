from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid2D
    from core.protocols import Equation2D

from schemes.weno5 import WENO5Scheme
from core.domain import Grid


class _DirectionalEquation:
    name = "proxy"

    def __init__(self, eq, direction="x"):
        self._eq = eq
        self._dir = direction

    def flux(self, u):
        return self._eq.flux_x(u) if self._dir == "x" else self._eq.flux_y(u)

    def flux_jacobian(self, u):
        return self._eq.flux_jacobian_x(u) if self._dir == "x" else self._eq.flux_jacobian_y(u)

    def diffusion_coeff(self):
        return 0.0

    def source(self, u, x):
        return np.zeros_like(u)


class WENO5Scheme2D:
    name = "WENO-5 2D FD"

    def __init__(self):
        self._weno1d = WENO5Scheme()
        self._grid_x = None
        self._grid_y = None
        self._eq_x = None
        self._eq_y = None
        self._cache_key = None

    def _ensure_grids(self, u_shape, equation, dx, dy, dt):
        cache_key = (u_shape, id(equation), dx, dy, dt)
        if self._cache_key == cache_key and self._grid_x is not None:
            return
        ny_g, nx_g = u_shape
        self._grid_x = Grid(x_start=0, x_end=dx * (nx_g - 1), t_end=dt, nx=nx_g - 2, nt=1)
        self._grid_y = Grid(x_start=0, x_end=dy * (ny_g - 1), t_end=dt, nx=ny_g - 2, nt=1)
        self._eq_x = _DirectionalEquation(equation, "x")
        self._eq_y = _DirectionalEquation(equation, "y")
        self._cache_key = cache_key

    def step(self, u: np.ndarray, equation: Equation2D, grid: Grid2D, t: float) -> np.ndarray:
        ny_g, nx_g = u.shape
        dx, dy, dt = grid.dx, grid.dy, grid.dt
        nu = equation.diffusion_coeff()
        interior = u[1:-1, 1:-1]

        self._ensure_grids(u.shape, equation, dx, dy, dt)

        rhs_x = np.zeros_like(interior)
        for j in range(1, ny_g - 1):
            row = u[j, :].copy()
            row_new = self._weno1d.step(row, self._eq_x, self._grid_x, t)
            rhs_x[j - 1, :] = (row_new[1:-1] - row[1:-1]) / dt

        rhs_y = np.zeros_like(interior)
        for i in range(1, nx_g - 1):
            col = u[:, i].copy()
            col_new = self._weno1d.step(col, self._eq_y, self._grid_y, t)
            rhs_y[:, i - 1] = (col_new[1:-1] - col[1:-1]) / dt

        diff_x = (u[1:-1, 2:] - 2 * interior + u[1:-1, :-2]) / dx ** 2
        diff_y = (u[2:, 1:-1] - 2 * interior + u[:-2, 1:-1]) / dy ** 2
        S = equation.source(interior, grid.X, grid.Y)

        u_new = u.copy()
        u_new[1:-1, 1:-1] = interior + dt * (rhs_x + rhs_y) + dt * nu * (diff_x + diff_y) + dt * S
        return u_new
