import time
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from analysis.conservation import compute_energy, compute_mass
from analysis.error_norms import compute_all_norms
from core.solver import Solver


@dataclass(frozen=True)
class SchemeFingerprint:
    name: str
    elapsed: float
    completed: bool
    steps: int
    mass_change: float
    energy_change: float
    max_amplitude: float
    total_variation_initial: float
    total_variation_final: float
    overshoot: float
    undershoot: float
    errors: dict[str, float] | None

    def as_dict(self) -> dict:
        return asdict(self)


def total_variation(u: np.ndarray) -> float:
    return float(np.sum(np.abs(np.diff(u))))


def compute_scheme_fingerprint_1d(
    name: str,
    grid,
    equation,
    scheme,
    bc,
    u0: np.ndarray,
    exact: Callable[[np.ndarray, float], np.ndarray] | None = None,
) -> SchemeFingerprint:
    initial = u0[1:-1].copy()
    initial_mass = compute_mass(initial, grid.dx)
    initial_energy = compute_energy(initial, grid.dx)
    initial_min = float(np.min(initial))
    initial_max = float(np.max(initial))

    start = time.perf_counter()
    result = Solver(grid, equation, scheme, bc, store_every=grid.nt).run(u0)
    elapsed = time.perf_counter() - start

    final = result.u_final[1:-1]
    final_mass = compute_mass(final, grid.dx)
    final_energy = compute_energy(final, grid.dx)

    errors = None
    if exact is not None:
        errors = compute_all_norms(final, exact(grid.x, grid.t_end), grid.dx)

    return SchemeFingerprint(
        name=name,
        elapsed=elapsed,
        completed=bool(result.metadata.get("completed", False)),
        steps=int(result.metadata.get("steps", 0)),
        mass_change=float(abs(final_mass - initial_mass) / max(abs(initial_mass), 1e-12)),
        energy_change=float(abs(final_energy - initial_energy) / max(abs(initial_energy), 1e-12)),
        max_amplitude=float(np.max(np.abs(final))),
        total_variation_initial=total_variation(initial),
        total_variation_final=total_variation(final),
        overshoot=float(max(0.0, np.max(final) - initial_max)),
        undershoot=float(max(0.0, initial_min - np.min(final))),
        errors=errors,
    )


def compare_scheme_fingerprints_1d(
    benchmark,
    scheme_factories: dict[str, Callable[[], object]],
) -> list[SchemeFingerprint]:
    fingerprints = []
    for name, factory in scheme_factories.items():
        fingerprints.append(
            compute_scheme_fingerprint_1d(
                name=name,
                grid=benchmark.grid,
                equation=benchmark.equation,
                scheme=factory(),
                bc=benchmark.bc,
                u0=benchmark.u0,
                exact=benchmark.exact,
            )
        )
    return fingerprints
