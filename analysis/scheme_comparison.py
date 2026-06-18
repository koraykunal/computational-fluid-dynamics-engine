import time
from dataclasses import dataclass

import numpy as np

from core.domain import Grid
from core.solver import Solver
from analysis.error_norms import compute_all_norms


@dataclass
class SchemeResult:
    name: str
    u_final: np.ndarray
    errors: dict[str, float] | None
    elapsed: float
    max_val: float


def compare_schemes_1d(
    equation,
    scheme_factories: dict[str, callable],
    bc_factory,
    ic_func,
    exact_func=None,
    x_start: float = 0.0,
    x_end: float = 2.0,
    t_end: float = 1.0,
    nx: int = 200,
    nt: int = 5000,
    periodic: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, list[SchemeResult]]:
    grid = Grid(x_start=x_start, x_end=x_end, t_end=t_end, nx=nx, nt=nt, periodic=periodic)
    bc = bc_factory()

    u_exact = None
    if exact_func is not None:
        u_exact = exact_func(grid.x, t_end)

    results = []
    for name, factory in scheme_factories.items():
        scheme = factory()
        u = np.zeros(grid.nx + 2)
        u[1:-1] = ic_func(grid.x)

        t0 = time.perf_counter()
        solver = Solver(grid, equation, scheme, bc)
        sim_result = solver.run(u)
        t1 = time.perf_counter()

        u_final = sim_result.u_final[1:-1]

        errors = None
        if u_exact is not None:
            errors = compute_all_norms(u_final, u_exact, grid.dx)

        results.append(SchemeResult(
            name=name,
            u_final=u_final,
            errors=errors,
            elapsed=t1 - t0,
            max_val=float(np.max(np.abs(u_final))),
        ))

    return grid.x, u_exact, results
