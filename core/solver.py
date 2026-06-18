from __future__ import annotations

from typing import Callable, Union, TYPE_CHECKING

import numpy as np

from core.domain import SimulationResult, Grid, Grid2D

if TYPE_CHECKING:
    from core.protocols import (
        Equation, Equation2D, FDScheme, FDScheme2D,
        BoundaryCondition, BoundaryCondition2D,
    )


class Solver:
    def __init__(self, grid: Union[Grid, Grid2D],
                 equation: Union[Equation, Equation2D],
                 scheme: Union[FDScheme, FDScheme2D],
                 bc: Union[BoundaryCondition, BoundaryCondition2D],
                 store_every: int = 1):
        if store_every < 1:
            raise ValueError("store_every must be at least 1")
        self.grid = grid
        self.equation = equation
        self.scheme = scheme
        self.bc = bc
        self.store_every = store_every

    def run(self, u0: np.ndarray,
            step_callback: Callable[[int, np.ndarray, float], bool] | None = None
            ) -> SimulationResult:
        grid = self.grid
        nt = grid.nt

        u = u0.copy()

        store_history = step_callback is None
        history = [u.copy()]
        t_values = [0.0]
        steps_done = 0
        stopped_early = False

        for n in range(nt):
            t_current = n * grid.dt
            t_next = (n + 1) * grid.dt

            u = self.bc.apply(u, grid, t=t_current)
            u = self.scheme.step(u=u, equation=self.equation, grid=grid, t=t_current)
            u = self.bc.apply(u, grid, t=t_next)
            steps_done = n + 1

            if step_callback is not None:
                if step_callback(n + 1, u, t_next):
                    stopped_early = True
                    break
            elif (n + 1) % self.store_every == 0:
                history.append(u.copy())
                t_values.append(t_next)

        if not store_history and steps_done > 0:
            history.append(u.copy())
            t_values.append(steps_done * grid.dt)
        elif store_history and steps_done == nt and t_values[-1] != nt * grid.dt:
            history.append(u.copy())
            t_values.append(nt * grid.dt)

        metadata = {
            "equation": self.equation.name,
            "scheme": self.scheme.name,
            "steps": steps_done,
            "completed": steps_done == nt and not stopped_early,
        }

        return SimulationResult(
            grid=grid, u_history=np.array(history),
            t_stored=np.array(t_values), metadata=metadata,
        )
