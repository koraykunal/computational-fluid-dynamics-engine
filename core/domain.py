from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Grid:
    x_start: float
    x_end: float
    t_end: float
    nx: int
    nt: int
    periodic: bool = False

    def __post_init__(self):
        if self.x_end <= self.x_start:
            raise ValueError("x_end must be greater than x_start")
        if self.nx < 2:
            raise ValueError("nx must be at least 2")
        if self.nt < 1:
            raise ValueError("nt must be at least 1")
        if self.t_end <= 0:
            raise ValueError("t_end must be positive")
        dx = (self.x_end - self.x_start) / self.nx if self.periodic else (self.x_end - self.x_start) / (self.nx - 1)
        dt = self.t_end / self.nt
        x = np.linspace(self.x_start, self.x_end, self.nx, endpoint=not self.periodic)
        for k, v in {"_dx": dx, "_dt": dt, "_x": x}.items():
            object.__setattr__(self, k, v)

    @property
    def dx(self) -> float:
        return self._dx

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def x(self) -> np.ndarray:
        return self._x

    @property
    def t(self) -> np.ndarray:
        return np.linspace(0.0, self.t_end, self.nt + 1)

    @property
    def dt_over_dx(self) -> float:
        return self._dt / self._dx

    @property
    def diffusion_number(self) -> float:
        return self._dt / self._dx ** 2


@dataclass(frozen=True)
class Grid2D:
    x_start: float
    x_end: float
    y_start: float
    y_end: float
    t_end: float
    nx: int
    ny: int
    nt: int
    periodic_x: bool = False
    periodic_y: bool = False

    def __post_init__(self):
        if self.x_end <= self.x_start:
            raise ValueError("x_end must be greater than x_start")
        if self.y_end <= self.y_start:
            raise ValueError("y_end must be greater than y_start")
        if self.nx < 2:
            raise ValueError("nx must be at least 2")
        if self.ny < 2:
            raise ValueError("ny must be at least 2")
        if self.nt < 1:
            raise ValueError("nt must be at least 1")
        if self.t_end <= 0:
            raise ValueError("t_end must be positive")
        dx = (self.x_end - self.x_start) / self.nx if self.periodic_x else (self.x_end - self.x_start) / (self.nx - 1)
        dy = (self.y_end - self.y_start) / self.ny if self.periodic_y else (self.y_end - self.y_start) / (self.ny - 1)
        dt = self.t_end / self.nt

        x = np.linspace(self.x_start, self.x_end, self.nx, endpoint=not self.periodic_x)
        y = np.linspace(self.y_start, self.y_end, self.ny, endpoint=not self.periodic_y)
        xx, yy = np.meshgrid(x, y)

        cache = {
            "_dx": dx, "_dy": dy, "_dt": dt,
            "_x": x, "_y": y, "_X": xx, "_Y": yy,
        }
        for k, v in cache.items():
            object.__setattr__(self, k, v)

    @property
    def dx(self) -> float:
        return self._dx

    @property
    def dy(self) -> float:
        return self._dy

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def x(self) -> np.ndarray:
        return self._x

    @property
    def y(self) -> np.ndarray:
        return self._y

    @property
    def X(self) -> np.ndarray:
        return self._X

    @property
    def Y(self) -> np.ndarray:
        return self._Y

    @property
    def t(self) -> np.ndarray:
        return np.linspace(0.0, self.t_end, self.nt + 1)

    @property
    def dt_over_dx(self) -> float:
        return self._dt / self._dx

    @property
    def dt_over_dy(self) -> float:
        return self._dt / self._dy

    @property
    def diffusion_number_x(self) -> float:
        return self._dt / self._dx ** 2

    @property
    def diffusion_number_y(self) -> float:
        return self._dt / self._dy ** 2


@dataclass
class SimulationResult:
    grid: Grid | Grid2D
    u_history: np.ndarray
    t_stored: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def u_initial(self) -> np.ndarray:
        return self.u_history[0]

    @property
    def u_final(self) -> np.ndarray:
        return self.u_history[-1]

    def u_at(self, t_index: int) -> np.ndarray:
        return self.u_history[t_index]

    @property
    def max_amplitude(self) -> float:
        return float(np.max(np.abs(self.u_history)))

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "Simulation Result",
            "=" * 50,
        ]
        for k, v in self.metadata.items():
            lines.append(f"{k}: {v}")
        if isinstance(self.grid, Grid2D):
            grid_lines = [
                f"  {'Grid':<20s}: nx={self.grid.nx}, ny={self.grid.ny}, nt={self.grid.nt}",
                f"  {'dx':<20s}: {self.grid.dx:.6f}",
                f"  {'dy':<20s}: {self.grid.dy:.6f}",
                f"  {'dt':<20s}: {self.grid.dt:.6f}",
                f"  {'dt/dx':<20s}: {self.grid.dt_over_dx:.4f}",
                f"  {'dt/dy':<20s}: {self.grid.dt_over_dy:.4f}",
            ]
        else:
            grid_lines = [
                f"  {'Grid':<20s}: nx={self.grid.nx}, nt={self.grid.nt}",
                f"  {'dx':<20s}: {self.grid.dx:.6f}",
                f"  {'dt':<20s}: {self.grid.dt:.6f}",
                f"  {'dt/dx':<20s}: {self.grid.dt_over_dx:.4f}",
            ]
        lines += [
            *grid_lines,
            f"  {'Stored steps':<20s}: {len(self.u_history)}",
            f"  {'Max |u|':<20s}: {self.max_amplitude:.4f}",
            "=" * 50,
        ]
        return "\n".join(lines)
