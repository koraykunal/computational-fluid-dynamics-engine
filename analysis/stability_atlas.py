from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from analysis.error_norms import compute_all_norms
from core.solver import Solver


@dataclass(frozen=True)
class StabilitySample:
    cfl: float
    nt: int
    dt: float
    status: str
    completed: bool
    finite: bool
    max_amplitude: float
    growth_factor: float
    errors: dict[str, float] | None

    def as_dict(self) -> dict:
        return asdict(self)


def classify_sample(finite: bool, growth_factor: float, error_linf: float | None) -> str:
    if not finite:
        return "diverged"
    if growth_factor > 10.0:
        return "unstable"
    if error_linf is not None and error_linf > 1.0:
        return "inaccurate"
    return "stable"


def scan_cfl_1d(
    benchmark_factory: Callable[..., object],
    scheme_factory: Callable[[], object],
    cfl_values: list[float],
    nx: int = 200,
) -> list[StabilitySample]:
    samples = []
    for cfl in cfl_values:
        benchmark = benchmark_factory(nx=nx, cfl=cfl)
        result = Solver(
            benchmark.grid,
            benchmark.equation,
            scheme_factory(),
            benchmark.bc,
            store_every=benchmark.grid.nt,
        ).run(benchmark.u0)
        final = result.u_final[1:-1]
        initial = benchmark.u0[1:-1]
        finite = bool(np.all(np.isfinite(final)))
        max_amp = float(np.max(np.abs(final))) if finite else float("inf")
        initial_amp = max(float(np.max(np.abs(initial))), 1e-12)
        growth = max_amp / initial_amp
        errors = None
        error_linf = None
        if finite and benchmark.exact is not None:
            errors = compute_all_norms(final, benchmark.exact(benchmark.grid.x, benchmark.grid.t_end), benchmark.grid.dx)
            error_linf = errors["Linf"]
        samples.append(
            StabilitySample(
                cfl=float(cfl),
                nt=benchmark.grid.nt,
                dt=benchmark.grid.dt,
                status=classify_sample(finite, growth, error_linf),
                completed=bool(result.metadata.get("completed", False)),
                finite=finite,
                max_amplitude=max_amp,
                growth_factor=float(growth),
                errors=errors,
            )
        )
    return samples
