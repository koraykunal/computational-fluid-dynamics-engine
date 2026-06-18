from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.domain import Grid2D
    from core.protocols import Equation2D

try:
    from numba import cuda
    from numba.core.errors import NumbaPerformanceWarning
    HAS_CUDA = True
except ImportError:
    HAS_CUDA = False

if not HAS_CUDA:
    raise ImportError("Numba CUDA is not available")

if HAS_CUDA:
    @cuda.jit
    def _upwind2d_cuda_kernel(u, u_new, dx, dy, dt, nu, ny_g, nx_g):
        j, i = cuda.grid(2)
        if j < 1 or j >= ny_g - 1 or i < 1 or i >= nx_g - 1:
            return

        uij = u[j, i]
        f_ij = 0.5 * uij * uij

        fx_ip = 0.5 * u[j, i + 1] * u[j, i + 1]
        fx_im = 0.5 * u[j, i - 1] * u[j, i - 1]
        fy_jp = 0.5 * u[j + 1, i] * u[j + 1, i]
        fy_jm = 0.5 * u[j - 1, i] * u[j - 1, i]

        if uij >= 0:
            conv_x = (f_ij - fx_im) / dx
            conv_y = (f_ij - fy_jm) / dy
        else:
            conv_x = (fx_ip - f_ij) / dx
            conv_y = (fy_jp - f_ij) / dy

        diff_x = (u[j, i + 1] - 2.0 * uij + u[j, i - 1]) / (dx * dx)
        diff_y = (u[j + 1, i] - 2.0 * uij + u[j - 1, i]) / (dy * dy)

        u_new[j, i] = uij + dt * (-conv_x - conv_y + nu * (diff_x + diff_y))


def _compute_block_grid(ny_g, nx_g):
    if ny_g * nx_g < 4096:
        threads_per_block = (8, 8)
    else:
        threads_per_block = (16, 16)
    blocks_per_grid_y = (ny_g + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_x = (nx_g + threads_per_block[1] - 1) // threads_per_block[1]
    return (blocks_per_grid_y, blocks_per_grid_x), threads_per_block


class UpwindScheme2DGPU:
    name = "Upwind 2D GPU"

    def step(self, u, equation: Equation2D, grid: Grid2D, t: float):
        ny_g, nx_g = u.shape
        u_new = u.copy()
        blocks, threads = _compute_block_grid(ny_g, nx_g)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NumbaPerformanceWarning)
            _upwind2d_cuda_kernel[blocks, threads](
                u, u_new, grid.dx, grid.dy, grid.dt,
                equation.diffusion_coeff(), ny_g, nx_g,
            )
        cuda.synchronize()
        return u_new
