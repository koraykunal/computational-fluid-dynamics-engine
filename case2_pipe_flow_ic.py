import numpy as np
from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection

from boundary.conditions import Periodic
from core.domain import Grid
from core.solver import Solver
from equations.burgers import BurgersEquation
from schemes.upwind import UpwindScheme

nx = 200
nt = 5000
nu = 0.02
L = 2.0
grid = Grid(x_start=0.0, x_end=L, t_end=2.0, nx=nx, nt=nt, periodic=True)

eq = BurgersEquation(nu=nu)
bc = Periodic()
scheme = UpwindScheme()

x = grid.x

initial_conditions = {
    r'$\sin(2\pi x / L)$': np.sin(2 * np.pi * x / L),
    r'Gaussian:  $e^{-40(x - L/2)^2}$': np.exp(-40 * (x - L / 2) ** 2),
    r'Step:  $u = 1,\; 0.5 \leq x \leq 1.5$': np.where((x >= 0.5) & (x <= 1.5), 1.0, 0.0),
    r'Sawtooth:  $u = x / L$': x / L,
}

fig, axes = plt.subplots(len(initial_conditions), 3, figsize=(18, 4 * len(initial_conditions)))
fig.suptitle(r"Burgers Denklemi $-$ Farkli Baslangic Kosullari"
             f"\n(N={nx},  "
             r"$\nu$"
             f"={nu},  Upwind,  Periodic BC)",
             fontsize=14, fontweight='bold')

for row, (ic_name, ic_values) in enumerate(initial_conditions.items()):
    u0 = np.zeros(grid.nx + 2)
    u0[1:-1] = ic_values

    solver = Solver(grid, eq, scheme, bc, store_every=500)
    result = solver.run(u0)

    t_idx_mid = len(result.t_stored) // 2
    t_idx_end = len(result.t_stored) - 1

    for col, (t_idx, label) in enumerate([
        (0, 't = 0'),
        (t_idx_mid, f't = {result.t_stored[t_idx_mid]:.2f}'),
        (t_idx_end, f't = {result.t_stored[t_idx_end]:.2f}')
    ]):
        ax = axes[row, col]
        u_data = result.u_at(t_idx)[1:-1]

        pipe_radius = 0.3
        ax_twin = ax.twinx()

        u_norm = (u_data - u_data.min()) / (u_data.max() - u_data.min() + 1e-10)
        for i in range(len(x) - 1):
            color = plt.cm.coolwarm(u_norm[i])
            ax.fill_between([x[i], x[i + 1]],
                            [-pipe_radius * 0.95], [pipe_radius * 0.95],
                            color=color, alpha=0.7)

        ax.plot([0, L], [pipe_radius, pipe_radius], 'k-', linewidth=2)
        ax.plot([0, L], [-pipe_radius, -pipe_radius], 'k-', linewidth=2)
        ax.plot([0, 0], [-pipe_radius, pipe_radius], 'k-', linewidth=2)
        ax.plot([L, L], [-pipe_radius, pipe_radius], 'k-', linewidth=2)

        arrow_step = max(1, nx // 15)
        for i in range(0, nx, arrow_step):
            u_val = u_data[i]
            arrow_len = u_val * 0.12
            if abs(u_val) > 0.02:
                ax.annotate('', xy=(x[i] + arrow_len, 0),
                            xytext=(x[i], 0),
                            arrowprops=dict(arrowstyle='->', color='navy',
                                            lw=1.2, mutation_scale=10))

        ax.set_xlim(-0.05, L + 0.05)
        ax.set_ylim(-pipe_radius - 0.15, pipe_radius + 0.15)
        ax.set_yticks([])
        ax.set_aspect('equal')

        ax_twin.plot(x, u_data, 'k-', linewidth=1.5, alpha=0.6)
        u_range = max(abs(u_data.max()), abs(u_data.min()), 0.5)
        ax_twin.set_ylim(-u_range * 1.3, u_range * 1.3)
        ax_twin.set_ylabel(r'$u$', fontsize=9)

        if col == 0:
            ax.set_ylabel(ic_name, fontsize=10, fontweight='bold')
        ax.set_xlabel('x', fontsize=9)
        ax.set_title(label, fontsize=11)

plt.tight_layout()
plt.savefig('case2_pipe_flow_ic.png', dpi=150, bbox_inches='tight')
plt.show()
