import numpy as np
import pytest

from boundary.navier_stokes2d import LidDrivenCavityBoundary2D
from core.domain import Grid2D
from core.navier_stokes_solver import ProjectionNavierStokesSolver2D
from equations.navier_stokes2d import IncompressibleNavierStokes2D
from equations.registry import EQUATION_REGISTRY_1D, EQUATION_REGISTRY_2D
from gui.presets import PRESETS


def test_navier_stokes_is_registered_only_for_2d():
    assert "NavierStokes" not in EQUATION_REGISTRY_1D
    assert "NavierStokes" in EQUATION_REGISTRY_2D


def test_lid_driven_cavity_boundary_sets_no_slip_and_moving_lid():
    u = np.ones((8, 8))
    v = np.ones((8, 8))

    LidDrivenCavityBoundary2D(lid_velocity=2.0).apply_velocity(u, v)

    assert np.allclose(u[1, 1:-1], 0.0)
    assert np.allclose(v[1, 1:-1], 0.0)
    assert np.allclose(u[-2, 2:-2], 2.0)
    assert np.allclose(v[-2, 1:-1], 0.0)
    assert np.allclose(u[2:-2, 1], 0.0)
    assert np.allclose(u[2:-2, -2], 0.0)


def test_projection_solver_runs_finite_lid_driven_cavity_steps():
    grid = Grid2D(
        x_start=0.0, x_end=1.0,
        y_start=0.0, y_end=1.0,
        t_end=0.01, nx=20, ny=20, nt=2,
    )
    equation = IncompressibleNavierStokes2D(
        reynolds=100.0,
        lid_velocity=1.0,
        poisson_max_iter=30,
    )
    solver = ProjectionNavierStokesSolver2D(
        grid,
        equation,
        LidDrivenCavityBoundary2D(lid_velocity=1.0),
    )

    result = solver.run()

    assert result.completed is True
    assert result.steps == 2
    assert result.state.all_finite()
    assert result.diagnostics.max_speed == pytest.approx(1.0)
    assert np.isfinite(result.diagnostics.divergence_l2)
    assert result.diagnostics.divergence_l2 < 1.0
    assert result.diagnostics.poisson_iterations > 0
    assert result.diagnostics.cfl >= 0.0
    assert result.diagnostics.diffusive_cfl >= 0.0
    assert result.diagnostics.reliability in {"clean", "monitor", "unstable risk"}


def test_smagorinsky_model_reports_eddy_viscosity_when_enabled():
    grid = Grid2D(
        x_start=0.0, x_end=1.0,
        y_start=0.0, y_end=1.0,
        t_end=0.01, nx=20, ny=20, nt=2,
    )
    equation = IncompressibleNavierStokes2D(
        reynolds=1000.0,
        lid_velocity=1.0,
        poisson_max_iter=30,
        smagorinsky_cs=0.12,
    )
    solver = ProjectionNavierStokesSolver2D(
        grid,
        equation,
        LidDrivenCavityBoundary2D(lid_velocity=1.0),
    )

    result = solver.run()

    assert result.state.all_finite()
    assert result.diagnostics.eddy_viscosity_max > 0.0
    assert result.diagnostics.effective_reynolds > 0.0


def test_navier_stokes_cavity_preset_uses_reynolds_parameter():
    preset = PRESETS["2D Lid Driven Cavity (Navier-Stokes) Re=400"]

    assert preset["equation_name"] == "NavierStokes"
    assert preset["equation_params"]["reynolds"] == 400.0
    assert preset["bc_2d"]["top"] == "MovingWall"
    assert preset["bc_2d_params"]["top"]["velocity"] == 1.0


def test_experimental_les_preset_enables_smagorinsky_model():
    preset = PRESETS["2D Lid Driven Cavity (LES Experimental) Re=5000"]

    assert preset["equation_name"] == "NavierStokes"
    assert preset["equation_params"]["reynolds"] == 5000.0
    assert preset["equation_params"]["smagorinsky_cs"] == pytest.approx(0.12)
