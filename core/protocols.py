from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from core.domain import Grid, Grid2D


@runtime_checkable
class Equation(Protocol):
    name: str

    def flux(self, u: np.ndarray) -> np.ndarray: ...
    def flux_jacobian(self, u: np.ndarray) -> np.ndarray: ...
    def diffusion_coeff(self) -> float: ...
    def source(self, u: np.ndarray, x: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class Equation2D(Protocol):
    name: str

    def flux_x(self, u: np.ndarray) -> np.ndarray: ...
    def flux_y(self, u: np.ndarray) -> np.ndarray: ...
    def flux_jacobian_x(self, u: np.ndarray) -> np.ndarray: ...
    def flux_jacobian_y(self, u: np.ndarray) -> np.ndarray: ...
    def diffusion_coeff(self) -> float: ...
    def source(self, u: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class BoundaryCondition(Protocol):
    def apply(self, u: np.ndarray, grid: Grid, t: float) -> np.ndarray: ...


@runtime_checkable
class BoundaryCondition2D(Protocol):
    def apply(self, u: np.ndarray, grid: Grid2D, t: float) -> np.ndarray: ...


@runtime_checkable
class FDScheme(Protocol):
    name: str

    def step(self, u: np.ndarray, equation: Equation,
             grid: Grid, t: float) -> np.ndarray: ...


@runtime_checkable
class FDScheme2D(Protocol):
    name: str

    def step(self, u: np.ndarray, equation: Equation2D,
             grid: Grid2D, t: float) -> np.ndarray: ...
