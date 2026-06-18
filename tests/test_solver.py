import numpy as np
import pytest

from boundary.conditions import Periodic
from core.domain import Grid
from core.solver import Solver
from equations.linear_advection import LinearAdvection
from schemes.upwind import UpwindScheme


def make_solver(nt=4, store_every=1):
    grid = Grid(x_start=0.0, x_end=1.0, t_end=0.2, nx=8, nt=nt, periodic=True)
    equation = LinearAdvection(cx=1.0, nu=0.0)
    scheme = UpwindScheme(use_numba=False)
    return Solver(grid, equation, scheme, Periodic(), store_every=store_every)


def make_state(grid):
    u = np.zeros(grid.nx + 2)
    u[1:-1] = np.sin(2 * np.pi * grid.x)
    return u


def test_solver_rejects_invalid_store_every():
    with pytest.raises(ValueError, match="store_every"):
        make_solver(store_every=0)


def test_solver_stores_final_step_when_store_every_does_not_divide_nt():
    solver = make_solver(nt=5, store_every=2)
    result = solver.run(make_state(solver.grid))

    assert result.metadata["completed"] is True
    assert result.metadata["steps"] == 5
    assert result.t_stored.tolist() == pytest.approx([0.0, 0.08, 0.16, 0.2])
    assert result.u_final[0] == pytest.approx(result.u_final[-2])
    assert result.u_final[-1] == pytest.approx(result.u_final[1])


def test_solver_callback_result_contains_initial_and_final_state():
    solver = make_solver(nt=4)
    seen = []

    def callback(step, u, t):
        seen.append((step, t, u.copy()))
        return step == 2

    result = solver.run(make_state(solver.grid), step_callback=callback)

    assert [item[0] for item in seen] == [1, 2]
    assert result.metadata["completed"] is False
    assert result.metadata["steps"] == 2
    assert result.t_stored.tolist() == pytest.approx([0.0, 0.1])
    assert result.u_history.shape[0] == 2
    assert result.u_final[0] == pytest.approx(result.u_final[-2])
    assert result.u_final[-1] == pytest.approx(result.u_final[1])
