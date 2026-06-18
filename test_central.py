import numpy as np
from matplotlib import pyplot as plt

from boundary.conditions import Periodic
from core.domain import Grid
from core.solver import Solver
from equations.burgers import BurgersEquation
from schemes.explicit_central import ExplicitCentralScheme

values = [1, 1, 0, 0, 0, 0, 0, 0]

resolution = 25
nx = len(values) * resolution
nt = 2000
nu = 0.01
grid = Grid(x_start=0.0, x_end=2.0, t_end=2.0, nx=nx, nt=nt, periodic=False)

eq = BurgersEquation(nu=nu)
bc = Periodic()
scheme = ExplicitCentralScheme()

solver = Solver(grid, eq, scheme, bc, store_every=100)

u0 = np.zeros(nx + 2)
u0[1:-1] = np.repeat(values, resolution)

result = solver.run(u0)

print(result.summary())
print(f"u0 = {list(u0)}")

for i, t_val in enumerate(result.t_stored):
    plt.plot(grid.x, result.u_at(i)[1:-1], label=f"t={t_val:.2f}")

plt.xlabel("x")
plt.ylabel("u")
plt.title("Burgers - Explicit Central")
plt.legend()
plt.show()
