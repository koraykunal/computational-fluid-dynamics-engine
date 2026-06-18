from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid
    from core.protocols import Equation


def _solve_tridiagonal(a, b, c, d):
    n = len(d)
    c_star = np.zeros(n)
    d_star = np.zeros(n)

    c_star[0] = c[0] / b[0]
    d_star[0] = d[0] / b[0]

    for i in range(1, n):
        denom = b[i] - a[i] * c_star[i - 1]
        if abs(denom) < 1e-30:
            raise ValueError(f"Tridiagonal solver: sıfıra bölme (i={i}), matris tekil")
        c_star[i] = c[i] / denom if i < n - 1 else 0.0
        d_star[i] = (d[i] - a[i] * d_star[i - 1]) / denom

    x = np.zeros(n)
    x[-1] = d_star[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_star[i] - c_star[i] * x[i + 1]

    return x


class CrankNicolsonScheme:
    name = "Crank-Nicolson FD"

    def step(self, u: np.ndarray, equation: Equation, grid: Grid, t: float) -> np.ndarray:
        dx, dt = grid.dx, grid.dt
        nu = equation.diffusion_coeff()
        n_int = len(u) - 2

        f = equation.flux(u)
        conv = (f[2:] - f[:-2]) / (2 * dx)

        r = nu * dt / (2 * dx ** 2)

        lower = np.full(n_int, -r)
        main = np.full(n_int, 1 + 2 * r)
        upper = np.full(n_int, -r)

        interior = u[1:-1]
        rhs = interior + r * (u[2:] - 2 * interior + u[:-2]) - dt * conv

        S = equation.source(interior, grid.x)
        rhs += dt * S

        rhs[0] += r * u[0]
        rhs[-1] += r * u[-1]
        lower[0] = 0.0
        upper[-1] = 0.0

        u_new = u.copy()
        u_new[1:-1] = _solve_tridiagonal(lower, main, upper, rhs)
        return u_new
