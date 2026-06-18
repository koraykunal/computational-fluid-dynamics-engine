import numpy as np
from matplotlib import pyplot as plt

from boundary.conditions import Periodic
from core.domain import Grid
from equations.burgers import BurgersEquation
from schemes.explicit_central import ExplicitCentralScheme

values = [0, 0, 0, 2, 1, 1, 1, 1]

resolution = 25
nx = len(values) * resolution
nt = 10000
nu = 0.01
grid = Grid(x_start=0.0, x_end=2.0, t_end=10.0, nx=nx, nt=nt, periodic=True)

eq = BurgersEquation(nu=nu)
bc = Periodic()
scheme = ExplicitCentralScheme()

u = np.zeros(nx + 2)
u[1:-1] = np.repeat(values, resolution)

plt.ion()
fig, ax = plt.subplots()
line, = ax.plot(grid.x, u[1:-1])
ax.set_ylim(-0.3, 1.3)
ax.set_xlabel("x")
ax.set_ylabel("u")

update_every = 5
for n in range(nt):
    t = (n + 1) * grid.dt

    bc.apply(u, grid, t=t)
    u = scheme.step(u=u, equation=eq, grid=grid, t=t)
    bc.apply(u, grid, t=t)

    if n % update_every == 0:
        line.set_ydata(u[1:-1])
        ax.set_title(f"Burgers (Explicit Central)  t = {t:.3f}")
        plt.pause(0.001)

plt.ioff()
plt.show()
