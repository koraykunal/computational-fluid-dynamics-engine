from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid2D


class EdgePeriodic:
    name = "Periodic"

    def apply_to_left(self, u: np.ndarray) -> None:
        u[1:-1, 0] = u[1:-1, -2]

    def apply_to_right(self, u: np.ndarray) -> None:
        u[1:-1, -1] = u[1:-1, 1]

    def apply_to_bottom(self, u: np.ndarray) -> None:
        u[0, 1:-1] = u[-2, 1:-1]

    def apply_to_top(self, u: np.ndarray) -> None:
        u[-1, 1:-1] = u[1, 1:-1]


class EdgeDirichlet:
    name = "Dirichlet"

    def __init__(self, value: float = 0.0):
        self.value = value

    def apply_to_left(self, u: np.ndarray) -> None:
        u[1:-1, 0] = self.value

    def apply_to_right(self, u: np.ndarray) -> None:
        u[1:-1, -1] = self.value

    def apply_to_bottom(self, u: np.ndarray) -> None:
        u[0, 1:-1] = self.value

    def apply_to_top(self, u: np.ndarray) -> None:
        u[-1, 1:-1] = self.value


class EdgeNeumann:
    name = "Neumann"

    def apply_to_left(self, u: np.ndarray) -> None:
        u[1:-1, 0] = u[1:-1, 1]

    def apply_to_right(self, u: np.ndarray) -> None:
        u[1:-1, -1] = u[1:-1, -2]

    def apply_to_bottom(self, u: np.ndarray) -> None:
        u[0, 1:-1] = u[1, 1:-1]

    def apply_to_top(self, u: np.ndarray) -> None:
        u[-1, 1:-1] = u[-2, 1:-1]


class EdgeMovingWall:
    name = "MovingWall"

    def __init__(self, velocity: float = 1.0):
        self.velocity = velocity

    def apply_to_left(self, u: np.ndarray) -> None:
        u[1:-1, 0] = self.velocity

    def apply_to_right(self, u: np.ndarray) -> None:
        u[1:-1, -1] = self.velocity

    def apply_to_bottom(self, u: np.ndarray) -> None:
        u[0, 1:-1] = self.velocity

    def apply_to_top(self, u: np.ndarray) -> None:
        u[-1, 1:-1] = self.velocity


class CompositeBoundary2D:
    name = "BoundaryCondition2D"

    def __init__(self, left, right, bottom, top):
        self.left = left
        self.right = right
        self.bottom = bottom
        self.top = top
        self._periodic_x = isinstance(left, EdgePeriodic)
        self._periodic_y = isinstance(bottom, EdgePeriodic)
        self._validate_periodic()

    def _validate_periodic(self):
        if self._periodic_x != isinstance(self.right, EdgePeriodic):
            raise ValueError("Periodic BC must be set on both left and right edges")
        if self._periodic_y != isinstance(self.top, EdgePeriodic):
            raise ValueError("Periodic BC must be set on both bottom and top edges")

    def apply(self, u: np.ndarray, grid: Grid2D, t: float) -> np.ndarray:
        self.left.apply_to_left(u)
        self.right.apply_to_right(u)
        self.bottom.apply_to_bottom(u)
        self.top.apply_to_top(u)
        self._apply_corners(u)
        return u

    def _apply_corners(self, u: np.ndarray) -> None:
        if self._periodic_x and self._periodic_y:
            u[0, 0] = u[-2, -2]
            u[0, -1] = u[-2, 1]
            u[-1, 0] = u[1, -2]
            u[-1, -1] = u[1, 1]
        elif self._periodic_x:
            u[0, 0] = u[0, -2]
            u[0, -1] = u[0, 1]
            u[-1, 0] = u[-1, -2]
            u[-1, -1] = u[-1, 1]
        elif self._periodic_y:
            u[0, 0] = u[-2, 0]
            u[0, -1] = u[-2, -1]
            u[-1, 0] = u[1, 0]
            u[-1, -1] = u[1, -1]
        else:
            u[0, 0] = u[1, 1]
            u[0, -1] = u[1, -2]
            u[-1, 0] = u[-2, 1]
            u[-1, -1] = u[-2, -2]
