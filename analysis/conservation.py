import numpy as np


def compute_mass(u_interior: np.ndarray, dx: float, dy: float = None) -> float:
    if dy is not None:
        return float(np.sum(u_interior) * dx * dy)
    return float(np.sum(u_interior) * dx)


def compute_energy(u_interior: np.ndarray, dx: float, dy: float = None) -> float:
    if dy is not None:
        return float(0.5 * np.sum(u_interior ** 2) * dx * dy)
    return float(0.5 * np.sum(u_interior ** 2) * dx)


def compute_max_amplitude(u_interior: np.ndarray) -> float:
    return float(np.max(np.abs(u_interior)))


class ConservationTracker:
    def __init__(self):
        self.times: list[float] = []
        self.mass: list[float] = []
        self.energy: list[float] = []
        self.max_amplitude: list[float] = []

    def record(self, t: float, u_interior: np.ndarray, dx: float, dy: float = None):
        self.times.append(t)
        self.mass.append(compute_mass(u_interior, dx, dy))
        self.energy.append(compute_energy(u_interior, dx, dy))
        self.max_amplitude.append(compute_max_amplitude(u_interior))

    def mass_change(self) -> float:
        if len(self.mass) < 2:
            return 0.0
        return abs(self.mass[-1] - self.mass[0]) / max(abs(self.mass[0]), 1e-12)

    def energy_change(self) -> float:
        if len(self.energy) < 2:
            return 0.0
        return abs(self.energy[-1] - self.energy[0]) / max(abs(self.energy[0]), 1e-12)

    def as_arrays(self) -> dict[str, np.ndarray]:
        return {
            "t": np.array(self.times),
            "mass": np.array(self.mass),
            "energy": np.array(self.energy),
            "max_amplitude": np.array(self.max_amplitude),
        }
