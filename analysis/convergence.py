import time
from dataclasses import dataclass

import numpy as np

from core.domain import Grid
from core.solver import Solver
from analysis.error_norms import compute_all_norms


@dataclass
class ConvergenceResult:
    resolutions: list[int]
    dx_values: list[float]
    errors: dict[str, list[float]]
    orders: dict[str, list[float]]
    elapsed: list[float]


def convergence_study_1d(
    equation,
    scheme_factory,
    bc_factory,
    ic_func,
    exact_func,
    x_start: float,
    x_end: float,
    t_end: float,
    base_nx: int = 50,
    refinements: int = 5,
    cfl: float = 0.5,
    periodic: bool = True,
) -> ConvergenceResult:
    resolutions = [base_nx * (2 ** k) for k in range(refinements)]
    dx_values = []
    errors = {"L1": [], "L2": [], "Linf": []}
    elapsed = []

    for nx in resolutions:
        L = x_end - x_start
        dx = L / nx if periodic else L / (nx - 1)

        u_probe = np.zeros(nx + 2)
        x_probe = np.linspace(x_start, x_end, nx, endpoint=(not periodic))
        u_probe[1:-1] = ic_func(x_probe)
        a_probe = equation.flux_jacobian(u_probe)
        max_speed = max(float(np.max(np.abs(a_probe))), 1e-10)

        dt = cfl * dx / max_speed
        nt = max(1, int(t_end / dt))

        grid = Grid(x_start=x_start, x_end=x_end, t_end=t_end, nx=nx, nt=nt, periodic=periodic)
        scheme = scheme_factory()
        bc = bc_factory()

        u = np.zeros(grid.nx + 2)
        u[1:-1] = ic_func(grid.x)

        t0 = time.perf_counter()
        solver = Solver(grid, equation, scheme, bc)
        result = solver.run(u)
        t1 = time.perf_counter()

        u_final = result.u_final[1:-1]
        u_exact = exact_func(grid.x, t_end)

        norms = compute_all_norms(u_final, u_exact, grid.dx)
        dx_values.append(grid.dx)
        for key in errors:
            errors[key].append(norms[key])
        elapsed.append(t1 - t0)

    orders = {}
    for key, errs in errors.items():
        ord_list = []
        for i in range(1, len(errs)):
            if errs[i] > 0 and errs[i - 1] > 0:
                ord_list.append(np.log(errs[i - 1] / errs[i]) / np.log(dx_values[i - 1] / dx_values[i]))
            else:
                ord_list.append(0.0)
        orders[key] = ord_list

    return ConvergenceResult(
        resolutions=resolutions,
        dx_values=dx_values,
        errors=errors,
        orders=orders,
        elapsed=elapsed,
    )
