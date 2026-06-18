import numpy as np
from matplotlib import pyplot as plt

from boundary.conditions import Periodic
from core.domain import Grid
from core.solver import Solver
from equations.burgers import BurgersEquation
from schemes.upwind import UpwindScheme

nx = 200
nt = 2000
nu = 0.01
grid = Grid(x_start=0.0, x_end=2.0, t_end=2.0, nx=nx, nt=nt, periodic=True)

eq = BurgersEquation(nu=nu)
bc = Periodic()
scheme = UpwindScheme()

solver = Solver(grid, eq, scheme, bc, store_every=100)

u0 = np.zeros(grid.nx + 2)
u0[1:-1] = np.where((grid.x >= 0.5) & (grid.x <= 1.5), 1.0, 0.0)

result = solver.run(u0)

print(result.summary())

for i, t_val in enumerate(result.t_stored):
    plt.plot(grid.x, result.u_at(i)[1:-1], label=f"t={t_val:.2f}")

plt.xlabel("x")
plt.ylabel("u")
plt.title("Burgers - Step Initial Condition (Upwind)")
plt.legend()
plt.show()
