from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid
    from core.protocols import Equation


def _weno5_flux(v0, v1, v2, v3, v4):
    eps = 1e-6

    p0 = (2 * v0 - 7 * v1 + 11 * v2) / 6.0
    p1 = (-v1 + 5 * v2 + 2 * v3) / 6.0
    p2 = (2 * v2 + 5 * v3 - v4) / 6.0

    b0 = (13.0 / 12.0) * (v0 - 2 * v1 + v2) ** 2 + 0.25 * (v0 - 4 * v1 + 3 * v2) ** 2
    b1 = (13.0 / 12.0) * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - v3) ** 2
    b2 = (13.0 / 12.0) * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (3 * v2 - 4 * v3 + v4) ** 2

    a0 = 0.1 / (eps + b0) ** 2
    a1 = 0.6 / (eps + b1) ** 2
    a2 = 0.3 / (eps + b2) ** 2
    s = a0 + a1 + a2

    return (a0 * p0 + a1 * p1 + a2 * p2) / s


class WENO5Scheme:
    name = "WENO-5 FD"

    def step(self, u: np.ndarray, equation: Equation, grid: Grid, t: float) -> np.ndarray:
        dx, dt = grid.dx, grid.dt
        nu = equation.diffusion_coeff()
        n = len(u)

        if n < 7:
            return u.copy()

        n_int = n - 2
        flux_hat = np.zeros(n_int + 1)

        u_ext = np.empty(n + 4)
        u_ext[2:-2] = u
        u_ext[0] = u[0]
        u_ext[1] = u[0]
        u_ext[-2] = u[-1]
        u_ext[-1] = u[-1]

        f_ext = equation.flux(u_ext)
        a_ext = equation.flux_jacobian(u_ext)
        alpha_ext = float(np.max(np.abs(a_ext)))
        fp_ext = 0.5 * (f_ext + alpha_ext * u_ext)
        fm_ext = 0.5 * (f_ext - alpha_ext * u_ext)

        for i in range(n_int + 1):
            j = i + 2

            fhp = _weno5_flux(fp_ext[j-2], fp_ext[j-1], fp_ext[j], fp_ext[j+1], fp_ext[j+2])
            fhm = _weno5_flux(fm_ext[j+3], fm_ext[j+2], fm_ext[j+1], fm_ext[j], fm_ext[j-1])

            flux_hat[i] = fhp + fhm

        interior = u[1:-1]
        diff = (u[2:] - 2 * interior + u[:-2]) / dx ** 2
        S = equation.source(interior, grid.x)

        u_new = u.copy()
        u_new[1:n - 1] = interior - (dt / dx) * (flux_hat[1:] - flux_hat[:-1]) + dt * nu * diff + dt * S
        return u_new
