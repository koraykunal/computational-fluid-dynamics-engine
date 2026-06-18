from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FlowState2D:
    u: np.ndarray
    v: np.ndarray
    p: np.ndarray

    def copy(self) -> "FlowState2D":
        return FlowState2D(self.u.copy(), self.v.copy(), self.p.copy())

    @property
    def speed(self) -> np.ndarray:
        return np.sqrt(self.u ** 2 + self.v ** 2)

    def all_finite(self) -> bool:
        return (
            np.all(np.isfinite(self.u))
            and np.all(np.isfinite(self.v))
            and np.all(np.isfinite(self.p))
        )


@dataclass(frozen=True)
class FlowDiagnostics2D:
    kinetic_energy: float
    max_speed: float
    divergence_l2: float
    poisson_residual: float
    cfl: float = 0.0
    diffusive_cfl: float = 0.0
    effective_reynolds: float = 0.0
    enstrophy: float = 0.0
    max_vorticity: float = 0.0
    eddy_viscosity_max: float = 0.0
    poisson_iterations: int = 0
    flow_regime: str = "unknown"
    reliability: str = "unknown"
