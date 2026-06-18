from __future__ import annotations

import numpy as np


class LidDrivenCavityBoundary2D:
    name = "LidDrivenCavity"

    def __init__(self, lid_velocity: float = 1.0):
        self.lid_velocity = lid_velocity

    def apply_velocity(self, u: np.ndarray, v: np.ndarray) -> None:
        u[1, 1:-1] = 0.0
        v[1, 1:-1] = 0.0
        u[-2, 1:-1] = self.lid_velocity
        v[-2, 1:-1] = 0.0
        u[1:-1, 1] = 0.0
        v[1:-1, 1] = 0.0
        u[1:-1, -2] = 0.0
        v[1:-1, -2] = 0.0

        u[0, 1:-1] = u[1, 1:-1]
        v[0, 1:-1] = v[1, 1:-1]
        u[-1, 1:-1] = u[-2, 1:-1]
        v[-1, 1:-1] = v[-2, 1:-1]
        u[1:-1, 0] = u[1:-1, 1]
        v[1:-1, 0] = v[1:-1, 1]
        u[1:-1, -1] = u[1:-1, -2]
        v[1:-1, -1] = v[1:-1, -2]

        self._apply_velocity_corners(u, v)

    def apply_pressure(self, p: np.ndarray) -> None:
        p[1:-1, 1] = p[1:-1, 2]
        p[1:-1, -2] = p[1:-1, -3]
        p[1, 1:-1] = p[2, 1:-1]
        p[-2, 1:-1] = p[-3, 1:-1]

        p[0, 1:-1] = p[1, 1:-1]
        p[-1, 1:-1] = p[-2, 1:-1]
        p[1:-1, 0] = p[1:-1, 1]
        p[1:-1, -1] = p[1:-1, -2]

        p[1, 1] = 0.0
        self._apply_pressure_corners(p)

    @staticmethod
    def _apply_velocity_corners(u: np.ndarray, v: np.ndarray) -> None:
        for field in (u, v):
            field[0, 0] = field[1, 1]
            field[0, -1] = field[1, -2]
            field[-1, 0] = field[-2, 1]
            field[-1, -1] = field[-2, -2]

    @staticmethod
    def _apply_pressure_corners(p: np.ndarray) -> None:
        p[0, 0] = p[1, 1]
        p[0, -1] = p[1, -2]
        p[-1, 0] = p[-2, 1]
        p[-1, -1] = p[-2, -2]

