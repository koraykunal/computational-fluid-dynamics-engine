from __future__ import annotations


class IncompressibleNavierStokes2D:
    name = "2D Incompressible Navier-Stokes"

    def __init__(
        self,
        reynolds: float = 100.0,
        lid_velocity: float = 1.0,
        length: float = 1.0,
        rho: float = 1.0,
        poisson_tol: float = 1e-5,
        poisson_max_iter: int = 300,
        sor_omega: float = 1.7,
        smagorinsky_cs: float = 0.0,
    ) -> None:
        if reynolds <= 0:
            raise ValueError("reynolds must be positive")
        if length <= 0:
            raise ValueError("length must be positive")
        if rho <= 0:
            raise ValueError("rho must be positive")
        if poisson_tol <= 0:
            raise ValueError("poisson_tol must be positive")
        if poisson_max_iter < 1:
            raise ValueError("poisson_max_iter must be at least 1")
        if not 1.0 <= sor_omega < 2.0:
            raise ValueError("sor_omega must be in [1.0, 2.0)")
        if smagorinsky_cs < 0:
            raise ValueError("smagorinsky_cs must be non-negative")

        self.reynolds = reynolds
        self.lid_velocity = lid_velocity
        self.length = length
        self.rho = rho
        self.poisson_tol = poisson_tol
        self.poisson_max_iter = int(poisson_max_iter)
        self.sor_omega = sor_omega
        self.smagorinsky_cs = smagorinsky_cs
        self.nu = abs(lid_velocity) * length / reynolds
