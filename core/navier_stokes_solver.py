from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from boundary.navier_stokes2d import LidDrivenCavityBoundary2D
from core.domain import Grid2D
from core.flow_state import FlowDiagnostics2D, FlowState2D
from equations.navier_stokes2d import IncompressibleNavierStokes2D


FlowStepCallback = Callable[[int, FlowState2D, FlowDiagnostics2D, float], bool]


@dataclass
class NavierStokesResult2D:
    grid: Grid2D
    state: FlowState2D
    diagnostics: FlowDiagnostics2D
    steps: int
    completed: bool


class ProjectionNavierStokesSolver2D:
    name = "Projection 2D"

    def __init__(
        self,
        grid: Grid2D,
        equation: IncompressibleNavierStokes2D,
        boundary: LidDrivenCavityBoundary2D,
    ):
        self.grid = grid
        self.equation = equation
        self.boundary = boundary
        self.last_poisson_residual = 0.0
        self.last_poisson_iterations = 0
        self.last_eddy_viscosity_max = 0.0

    def make_initial_state(self) -> FlowState2D:
        shape = (self.grid.ny + 2, self.grid.nx + 2)
        state = FlowState2D(
            u=np.zeros(shape, dtype=float),
            v=np.zeros(shape, dtype=float),
            p=np.zeros(shape, dtype=float),
        )
        self.boundary.apply_velocity(state.u, state.v)
        self.boundary.apply_pressure(state.p)
        return state

    def run(
        self,
        state: FlowState2D | None = None,
        step_callback: FlowStepCallback | None = None,
    ) -> NavierStokesResult2D:
        state = self.make_initial_state() if state is None else state.copy()
        steps_done = 0
        stopped_early = False
        diagnostics = self.compute_diagnostics(state)

        for n in range(self.grid.nt):
            state = self.step(state)
            steps_done = n + 1
            diagnostics = self.compute_diagnostics(state)
            if step_callback is not None:
                if step_callback(steps_done, state, diagnostics, steps_done * self.grid.dt):
                    stopped_early = True
                    break

        return NavierStokesResult2D(
            grid=self.grid,
            state=state,
            diagnostics=diagnostics,
            steps=steps_done,
            completed=steps_done == self.grid.nt and not stopped_early,
        )

    def step(self, state: FlowState2D) -> FlowState2D:
        grid = self.grid
        eq = self.equation
        dx, dy, dt = grid.dx, grid.dy, grid.dt
        rho, nu = eq.rho, eq.nu

        u = state.u.copy()
        v = state.v.copy()
        p = state.p.copy()
        self.boundary.apply_velocity(u, v)
        self.boundary.apply_pressure(p)

        u_star = u.copy()
        v_star = v.copy()
        c = (slice(2, -2), slice(2, -2))
        j, i = c

        u_c = u[j, i]
        v_c = v[j, i]

        du_dx = np.where(u_c >= 0.0, (u_c - u[j, slice(1, -3)]) / dx, (u[j, slice(3, -1)] - u_c) / dx)
        du_dy = np.where(v_c >= 0.0, (u_c - u[slice(1, -3), i]) / dy, (u[slice(3, -1), i] - u_c) / dy)
        dv_dx = np.where(u_c >= 0.0, (v_c - v[j, slice(1, -3)]) / dx, (v[j, slice(3, -1)] - v_c) / dx)
        dv_dy = np.where(v_c >= 0.0, (v_c - v[slice(1, -3), i]) / dy, (v[slice(3, -1), i] - v_c) / dy)

        lap_u = (
            (u[j, slice(3, -1)] - 2.0 * u_c + u[j, slice(1, -3)]) / dx ** 2
            + (u[slice(3, -1), i] - 2.0 * u_c + u[slice(1, -3), i]) / dy ** 2
        )
        lap_v = (
            (v[j, slice(3, -1)] - 2.0 * v_c + v[j, slice(1, -3)]) / dx ** 2
            + (v[slice(3, -1), i] - 2.0 * v_c + v[slice(1, -3), i]) / dy ** 2
        )
        nu_eff = self._effective_viscosity(u, v, nu, dx, dy)
        nu_eff_c = nu_eff[j, i]

        u_star[j, i] = u_c + dt * (-(u_c * du_dx + v_c * du_dy) + nu_eff_c * lap_u)
        v_star[j, i] = v_c + dt * (-(u_c * dv_dx + v_c * dv_dy) + nu_eff_c * lap_v)
        self.boundary.apply_velocity(u_star, v_star)

        rhs = self._pressure_rhs(u_star, v_star, rho, dt, dx, dy)
        p = self._solve_pressure_poisson(p, rhs, dx, dy)

        u_next = u_star.copy()
        v_next = v_star.copy()
        u_next[j, i] = u_star[j, i] - dt / rho * (p[j, slice(3, -1)] - p[j, slice(1, -3)]) / (2.0 * dx)
        v_next[j, i] = v_star[j, i] - dt / rho * (p[slice(3, -1), i] - p[slice(1, -3), i]) / (2.0 * dy)

        self.boundary.apply_velocity(u_next, v_next)
        self.boundary.apply_pressure(p)
        return FlowState2D(u=u_next, v=v_next, p=p)

    @staticmethod
    def _pressure_rhs(u: np.ndarray, v: np.ndarray, rho: float, dt: float, dx: float, dy: float) -> np.ndarray:
        rhs = np.zeros_like(u)
        rhs[2:-2, 2:-2] = rho / dt * (
            (u[2:-2, 3:-1] - u[2:-2, 1:-3]) / (2.0 * dx)
            + (v[3:-1, 2:-2] - v[1:-3, 2:-2]) / (2.0 * dy)
        )
        return rhs

    def _solve_pressure_poisson(self, p: np.ndarray, rhs: np.ndarray, dx: float, dy: float) -> np.ndarray:
        dx2 = dx ** 2
        dy2 = dy ** 2
        denom = 2.0 * (dx2 + dy2)
        tol = self.equation.poisson_tol
        residual = np.inf
        omega = self.equation.sor_omega

        p_new = p.copy()
        iterations = 0
        for iterations in range(1, self.equation.poisson_max_iter + 1):
            self._sor_sweep(p_new, rhs, dx2, dy2, denom, omega)
            self.boundary.apply_pressure(p_new)

            residual = self._poisson_residual(p_new, rhs, dx, dy)
            if residual < tol:
                break

        self.last_poisson_residual = float(residual)
        self.last_poisson_iterations = iterations
        return p_new

    def _sor_sweep(
        self,
        p: np.ndarray,
        rhs: np.ndarray,
        dx2: float,
        dy2: float,
        denom: float,
        omega: float,
    ) -> None:
        core = p[2:-2, 2:-2]
        rows, cols = np.indices(core.shape)
        for parity in (0, 1):
            mask = (rows + cols) % 2 == parity
            candidate = (
                (p[2:-2, 3:-1] + p[2:-2, 1:-3]) * dy2
                + (p[3:-1, 2:-2] + p[1:-3, 2:-2]) * dx2
                - rhs[2:-2, 2:-2] * dx2 * dy2
            ) / denom
            core[mask] = (1.0 - omega) * core[mask] + omega * candidate[mask]

    @staticmethod
    def _poisson_residual(p: np.ndarray, rhs: np.ndarray, dx: float, dy: float) -> float:
        lap = (
            (p[2:-2, 3:-1] - 2.0 * p[2:-2, 2:-2] + p[2:-2, 1:-3]) / dx ** 2
            + (p[3:-1, 2:-2] - 2.0 * p[2:-2, 2:-2] + p[1:-3, 2:-2]) / dy ** 2
        )
        err = lap - rhs[2:-2, 2:-2]
        return float(np.sqrt(np.mean(err ** 2)))

    def compute_diagnostics(self, state: FlowState2D) -> FlowDiagnostics2D:
        dx, dy = self.grid.dx, self.grid.dy
        divergence = self.divergence(state.u, state.v, dx, dy)
        speed = state.speed[1:-1, 1:-1]
        vorticity = self.vorticity(state.u, state.v, dx, dy)
        kinetic_energy = 0.5 * float(np.sum(speed ** 2) * dx * dy)
        max_speed = float(np.max(speed))
        divergence_l2 = float(np.sqrt(np.mean(divergence ** 2)))
        max_vorticity = float(np.max(np.abs(vorticity)))
        enstrophy = 0.5 * float(np.sum(vorticity ** 2) * dx * dy)
        cfl = max_speed * self.grid.dt * (1.0 / dx + 1.0 / dy)
        max_nu_eff = self.equation.nu + self.last_eddy_viscosity_max
        diffusive_cfl = max_nu_eff * self.grid.dt * (1.0 / dx ** 2 + 1.0 / dy ** 2)
        effective_reynolds = (
            max_speed * self.equation.length / max(max_nu_eff, 1e-12)
        )
        return FlowDiagnostics2D(
            kinetic_energy=kinetic_energy,
            max_speed=max_speed,
            divergence_l2=divergence_l2,
            poisson_residual=float(self.last_poisson_residual),
            cfl=float(cfl),
            diffusive_cfl=float(diffusive_cfl),
            effective_reynolds=float(effective_reynolds),
            enstrophy=enstrophy,
            max_vorticity=max_vorticity,
            eddy_viscosity_max=float(self.last_eddy_viscosity_max),
            poisson_iterations=self.last_poisson_iterations,
            flow_regime=self._classify_regime(effective_reynolds),
            reliability=self._reliability_label(cfl, diffusive_cfl, divergence_l2),
        )

    @staticmethod
    def divergence(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
        return (
            (u[2:-2, 3:-1] - u[2:-2, 1:-3]) / (2.0 * dx)
            + (v[3:-1, 2:-2] - v[1:-3, 2:-2]) / (2.0 * dy)
        )

    @staticmethod
    def vorticity(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
        return (
            (v[1:-1, 2:] - v[1:-1, :-2]) / (2.0 * dx)
            - (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * dy)
        )

    def _effective_viscosity(
        self,
        u: np.ndarray,
        v: np.ndarray,
        molecular_nu: float,
        dx: float,
        dy: float,
    ) -> np.ndarray:
        cs = self.equation.smagorinsky_cs
        if cs == 0.0:
            self.last_eddy_viscosity_max = 0.0
            return np.full_like(u, molecular_nu)

        du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2.0 * dx)
        dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2.0 * dy)
        du_dy = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * dy)
        dv_dx = (v[1:-1, 2:] - v[1:-1, :-2]) / (2.0 * dx)
        strain_mag = np.sqrt(2.0 * du_dx ** 2 + 2.0 * dv_dy ** 2 + (du_dy + dv_dx) ** 2)
        delta = np.sqrt(dx * dy)
        nu_t = (cs * delta) ** 2 * strain_mag

        nu_eff = np.full_like(u, molecular_nu)
        nu_eff[1:-1, 1:-1] += nu_t
        self.last_eddy_viscosity_max = float(np.max(nu_t))
        return nu_eff

    @staticmethod
    def _classify_regime(effective_reynolds: float) -> str:
        if effective_reynolds < 1000.0:
            return "laminar"
        if effective_reynolds < 5000.0:
            return "transitional"
        return "under-resolved high-Re"

    @staticmethod
    def _reliability_label(cfl: float, diffusive_cfl: float, divergence_l2: float) -> str:
        if cfl >= 1.0 or diffusive_cfl >= 0.5 or divergence_l2 >= 1e-1:
            return "unstable risk"
        if cfl >= 0.5 or diffusive_cfl >= 0.25 or divergence_l2 >= 1e-2:
            return "monitor"
        return "clean"
