from dataclasses import dataclass, field

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal, QMutex, QWaitCondition

from core.domain import Grid, Grid2D
from core.navier_stokes_solver import ProjectionNavierStokesSolver2D
from core.solver import Solver
from equations.registry import create_equation_1d, create_equation_2d
from equations.navier_stokes2d import IncompressibleNavierStokes2D
from schemes.registry import create_scheme_1d, create_scheme_2d, gpu_scheme_supported
from boundary.conditions import Periodic, Dirichlet, Neumann, DirichletNeumann
from boundary.navier_stokes2d import LidDrivenCavityBoundary2D
from boundary.conditions2d import (
    EdgePeriodic, EdgeDirichlet, EdgeNeumann, EdgeMovingWall, CompositeBoundary2D,
)
from gui.initial_conditions import create_initial_condition, create_initial_condition_2d
from core.backend import get_backend, gpu_available


@dataclass
class SimulationConfig:
    ndim: int
    grid_params: dict
    equation_name: str
    equation_params: dict
    scheme_name: str
    bc_name: str
    bc_params: dict
    ic_name: str
    ic_params: dict
    bc_2d: dict = field(default_factory=dict)
    bc_2d_params: dict = field(default_factory=dict)
    viz_mode: str = "contour"
    backend: str = "cpu"


class SimulationWorker(QThread):
    step_completed = pyqtSignal(int, np.ndarray, float)
    flow_step_completed = pyqtSignal(int, object, float)
    simulation_finished = pyqtSignal()
    error_occurred = pyqtSignal(str)
    warning_occurred = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._config = None
        self._paused = False
        self._stopped = False
        self._speed = 1
        self._failed = False
        self._mutex = QMutex()
        self._pause_condition = QWaitCondition()

    def configure(self, config: SimulationConfig):
        self._config = config

    def set_speed(self, speed: int):
        self._mutex.lock()
        self._speed = speed
        self._mutex.unlock()

    def pause(self):
        self._mutex.lock()
        self._paused = True
        self._mutex.unlock()

    def resume(self):
        self._mutex.lock()
        self._paused = False
        self._pause_condition.wakeAll()
        self._mutex.unlock()

    def stop(self):
        self._mutex.lock()
        self._stopped = True
        self._paused = False
        self._pause_condition.wakeAll()
        self._mutex.unlock()

    def run(self):
        try:
            self._mutex.lock()
            self._paused = False
            self._failed = False
            config = self._config
            self._mutex.unlock()
            if config is None:
                raise ValueError("Simulation is not configured")
            if config.ndim == 2 and config.equation_name == "NavierStokes":
                self._run_navier_stokes_2d(config)
            elif config.ndim == 2:
                self._run_simulation_2d(config)
            else:
                self._run_simulation_1d(config)
        except Exception as e:
            self._failed = True
            self.error_occurred.emit(str(e))

    def _is_stopped(self) -> bool:
        self._mutex.lock()
        stopped = self._stopped
        self._mutex.unlock()
        return stopped

    def _make_step_callback(self, grid_nt, total_frames=300, backend=None):
        target_fps = 30
        frame_interval_ms = 1000 // target_fps
        emit_every = max(1, grid_nt // total_frames)

        def on_step(step: int, u_current, t: float) -> bool:
            self._mutex.lock()
            while self._paused and not self._stopped:
                self._pause_condition.wait(self._mutex)
            stopped = self._stopped
            speed = self._speed
            self._mutex.unlock()

            if stopped:
                return True

            steps_per_frame = max(1, emit_every // speed)
            if step % steps_per_frame == 0:
                if self._is_stopped():
                    return True

                u_out = backend.to_host(u_current) if backend else u_current.copy()

                if not np.all(np.isfinite(u_out)):
                    self._failed = True
                    self.error_occurred.emit("Divergence: NaN/Inf tespit edildi, simülasyon durduruluyor")
                    return True

                self.step_completed.emit(step, u_out, t)

                elapsed = 0
                while elapsed < frame_interval_ms:
                    if self._is_stopped():
                        return True
                    self.msleep(5)
                    elapsed += 5

            return False

        return on_step

    def _make_flow_step_callback(self, grid_nt, total_frames=200):
        target_fps = 30
        frame_interval_ms = 1000 // target_fps
        emit_every = max(1, grid_nt // total_frames)

        def on_step(step: int, state, diagnostics, t: float) -> bool:
            self._mutex.lock()
            while self._paused and not self._stopped:
                self._pause_condition.wait(self._mutex)
            stopped = self._stopped
            speed = self._speed
            self._mutex.unlock()

            if stopped:
                return True

            steps_per_frame = max(1, emit_every // speed)
            if step % steps_per_frame == 0:
                if self._is_stopped():
                    return True
                if not state.all_finite():
                    self._failed = True
                    self.error_occurred.emit("Divergence: NaN/Inf tespit edildi, simulasyon durduruluyor")
                    return True

                self.flow_step_completed.emit(step, (state.copy(), diagnostics), t)

                elapsed = 0
                while elapsed < frame_interval_ms:
                    if self._is_stopped():
                        return True
                    self.msleep(5)
                    elapsed += 5

            return False

        return on_step

    def _run_simulation_1d(self, config: SimulationConfig):
        gp = config.grid_params
        grid = Grid(
            x_start=gp["x_start"], x_end=gp["x_end"],
            t_end=gp["t_end"], nx=gp["nx"], nt=gp["nt"],
            periodic=(config.bc_name == "Periodic"),
        )

        equation = create_equation_1d(config.equation_name, config.equation_params)
        scheme = create_scheme_1d(config.scheme_name)

        bc = self._create_bc_1d(config.bc_name, config.bc_params)

        u = np.zeros(grid.nx + 2)
        u[1:-1] = create_initial_condition(
            config.ic_name, grid.x, config.ic_params
        )

        self.step_completed.emit(0, u.copy(), 0.0)

        solver = Solver(grid, equation, scheme, bc)
        solver.run(u, step_callback=self._make_step_callback(grid.nt))

        if not self._is_stopped() and not self._failed:
            self.simulation_finished.emit()

    def _run_simulation_2d(self, config: SimulationConfig):
        gp = config.grid_params
        bc_2d_config = config.bc_2d

        grid = Grid2D(
            x_start=gp["x_start"], x_end=gp["x_end"],
            y_start=gp.get("y_start", 0.0), y_end=gp.get("y_end", 1.0),
            t_end=gp["t_end"], nx=gp["nx"], ny=gp.get("ny", 50), nt=gp["nt"],
            periodic_x=(bc_2d_config.get("left") == "Periodic"),
            periodic_y=(bc_2d_config.get("bottom") == "Periodic"),
        )

        equation = create_equation_2d(config.equation_name, config.equation_params)

        gpu_supported = gpu_scheme_supported(config.scheme_name, config.equation_name)
        use_gpu = config.backend == "gpu" and gpu_supported and gpu_available()
        if config.backend == "gpu" and not use_gpu:
            if not gpu_supported:
                self.warning_occurred.emit("GPU yalnızca 2D Burgers için Upwind ve Central şemalarında destekleniyor; CPU ile devam ediliyor")
            else:
                self.warning_occurred.emit("GPU kullanılamıyor, CPU ile devam ediliyor")

        scheme = create_scheme_2d(config.scheme_name, gpu=use_gpu)
        backend = get_backend("gpu") if use_gpu else get_backend("cpu")

        bc = self._create_bc_2d(bc_2d_config, config.bc_2d_params)

        u = np.zeros((grid.ny + 2, grid.nx + 2))
        u[1:-1, 1:-1] = create_initial_condition_2d(
            config.ic_name, grid.X, grid.Y, config.ic_params
        )

        self.step_completed.emit(0, u.copy(), 0.0)

        if use_gpu:
            u = backend.to_device(u)

        solver = Solver(grid, equation, scheme, bc)
        callback = self._make_step_callback(
            grid.nt, total_frames=200,
            backend=backend if use_gpu else None,
        )
        solver.run(u, step_callback=callback)

        if not self._is_stopped() and not self._failed:
            self.simulation_finished.emit()

    def _run_navier_stokes_2d(self, config: SimulationConfig):
        gp = config.grid_params
        eq_params = dict(config.equation_params)
        if "poisson_max_iter" in eq_params:
            eq_params["poisson_max_iter"] = int(eq_params["poisson_max_iter"])

        grid = Grid2D(
            x_start=gp["x_start"], x_end=gp["x_end"],
            y_start=gp.get("y_start", 0.0), y_end=gp.get("y_end", 1.0),
            t_end=gp["t_end"], nx=gp["nx"], ny=gp.get("ny", 50), nt=gp["nt"],
            periodic_x=False, periodic_y=False,
        )
        equation = IncompressibleNavierStokes2D(**eq_params)
        boundary = LidDrivenCavityBoundary2D(
            lid_velocity=config.bc_2d_params.get(
                "top", {}
            ).get("velocity", equation.lid_velocity)
        )
        solver = ProjectionNavierStokesSolver2D(grid, equation, boundary)
        state = solver.make_initial_state()
        diagnostics = solver.compute_diagnostics(state)
        self.flow_step_completed.emit(0, (state.copy(), diagnostics), 0.0)

        solver.run(
            state,
            step_callback=self._make_flow_step_callback(grid.nt),
        )

        if not self._is_stopped() and not self._failed:
            self.simulation_finished.emit()

    @staticmethod
    def _create_bc_1d(name, params):
        if name == "Periodic":
            return Periodic()
        elif name == "Dirichlet":
            return Dirichlet(params.get("left", 0.0), params.get("right", 0.0))
        elif name == "Neumann":
            return Neumann()
        elif name == "DirichletNeumann":
            return DirichletNeumann(params.get("inlet_velocity", 1.0))
        raise ValueError(f"Unknown boundary condition: {name!r}")

    @staticmethod
    def _create_bc_2d(bc_2d, bc_2d_params):
        def make_edge(name, params_for_edge):
            if name == "Periodic":
                return EdgePeriodic()
            elif name == "Dirichlet":
                return EdgeDirichlet(params_for_edge.get("value", 0.0))
            elif name == "Neumann":
                return EdgeNeumann()
            elif name == "MovingWall":
                return EdgeMovingWall(params_for_edge.get("velocity", 1.0))
            raise ValueError(f"Unknown edge BC: {name!r}")

        params = bc_2d_params or {}
        return CompositeBoundary2D(
            left=make_edge(bc_2d["left"], params.get("left", {})),
            right=make_edge(bc_2d["right"], params.get("right", {})),
            bottom=make_edge(bc_2d["bottom"], params.get("bottom", {})),
            top=make_edge(bc_2d["top"], params.get("top", {})),
        )
