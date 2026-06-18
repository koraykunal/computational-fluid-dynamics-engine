from dataclasses import dataclass
from typing import Callable

import numpy as np

from boundary.conditions import Dirichlet, Periodic
from core.domain import Grid
from equations.diffusion import DiffusionEquation
from equations.linear_advection import LinearAdvection


@dataclass(frozen=True)
class Benchmark1D:
    name: str
    grid: Grid
    equation: object
    bc: object
    u0: np.ndarray
    exact: Callable[[np.ndarray, float], np.ndarray] | None = None

    @property
    def interior_initial(self) -> np.ndarray:
        return self.u0[1:-1]


def linear_advection_sine(
    nx: int = 200,
    cfl: float = 0.4,
    t_end: float = 0.5,
    x_start: float = 0.0,
    x_end: float = 1.0,
    cx: float = 1.0,
    amplitude: float = 1.0,
) -> Benchmark1D:
    if cfl <= 0:
        raise ValueError("cfl must be positive")
    dx = (x_end - x_start) / nx
    nt = max(1, int(np.ceil(t_end / (cfl * dx / max(abs(cx), 1e-12)))))
    grid = Grid(x_start=x_start, x_end=x_end, t_end=t_end, nx=nx, nt=nt, periodic=True)
    equation = LinearAdvection(cx=cx, nu=0.0)
    u0 = np.zeros(grid.nx + 2)
    length = x_end - x_start
    u0[1:-1] = amplitude * np.sin(2 * np.pi * (grid.x - x_start) / length)

    def exact(x: np.ndarray, t: float) -> np.ndarray:
        return amplitude * np.sin(2 * np.pi * (x - cx * t - x_start) / length)

    return Benchmark1D(
        name="linear_advection_sine",
        grid=grid,
        equation=equation,
        bc=Periodic(),
        u0=u0,
        exact=exact,
    )


def diffusion_gaussian(
    nx: int = 200,
    diffusion_number: float = 0.2,
    t_end: float = 0.02,
    x_start: float = -1.0,
    x_end: float = 1.0,
    nu: float = 0.01,
    center: float = 0.0,
    sigma0: float = 0.08,
    amplitude: float = 1.0,
) -> Benchmark1D:
    if diffusion_number <= 0:
        raise ValueError("diffusion_number must be positive")
    dx = (x_end - x_start) / (nx - 1)
    nt = max(1, int(np.ceil(t_end / (diffusion_number * dx * dx / nu))))
    grid = Grid(x_start=x_start, x_end=x_end, t_end=t_end, nx=nx, nt=nt, periodic=False)
    equation = DiffusionEquation(nu=nu)
    u0 = np.zeros(grid.nx + 2)
    u0[1:-1] = equation.analytical_gaussian(grid.x, 0.0, center, sigma0, amplitude)

    def exact(x: np.ndarray, t: float) -> np.ndarray:
        return equation.analytical_gaussian(x, t, center, sigma0, amplitude)

    return Benchmark1D(
        name="diffusion_gaussian",
        grid=grid,
        equation=equation,
        bc=Dirichlet(0.0, 0.0),
        u0=u0,
        exact=exact,
    )
