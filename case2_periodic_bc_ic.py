import numpy as np
from matplotlib import pyplot as plt

from boundary.conditions import Periodic
from core.domain import Grid
from equations.burgers import BurgersEquation
from schemes.upwind import UpwindScheme

nx = 200
nt = 4000
nu = 0.005
L = 2.0
grid = Grid(x_start=0.0, x_end=L, t_end=4.0, nx=nx, nt=nt, periodic=True)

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

n_ic = len(initial_conditions)
n_snaps = 6
snapshot_indices = [0, nt // 6, nt // 3, nt // 2, 2 * nt // 3, 5 * nt // 6]

fig, axes = plt.subplots(n_ic, n_snaps, figsize=(22, 3.5 * n_ic))
fig.suptitle(r"Periyodik $BC$ $-$ Farkli Baslangic Kosullari"
             f"\n(N={nx},  "
             r"$\nu$"
             f"={nu},  Upwind)",
             fontsize=14, fontweight='bold')

colors = plt.cm.viridis(np.linspace(0.1, 0.9, n_snaps))

for row, (ic_name, ic_values) in enumerate(initial_conditions.items()):
    u = np.zeros(nx + 2)
    u[1:-1] = ic_values.copy()

    snapshots = []
    snap_times = []

    for n in range(nt):
        if n in snapshot_indices:
            snapshots.append(u[1:-1].copy())
            snap_times.append(n * grid.dt)

        t = (n + 1) * grid.dt
        bc.apply(u, grid, t=t)
        u = scheme.step(u=u, equation=eq, grid=grid, t=t)
        bc.apply(u, grid, t=t)

    for col in range(min(n_snaps, len(snapshots))):
        ax = axes[row, col]
        snap = snapshots[col]
        t_val = snap_times[col]

        ax.plot(x, snap, color=colors[col], linewidth=2.5)
        ax.fill_between(x, 0, snap, alpha=0.15, color=colors[col])

        ax.axvline(x=0, color='red', linestyle='-', linewidth=1.5, alpha=0.5)
        ax.axvline(x=L, color='red', linestyle='-', linewidth=1.5, alpha=0.5)

        u_left = snap[0]
        u_right = snap[-1]
        ax.plot(0, u_left, 'ro', markersize=5, zorder=5)
        ax.plot(x[-1], u_right, 'rs', markersize=5, zorder=5)

        ax.set_xlim(-0.05, L + 0.05)
        y_max = max(abs(snap.max()), abs(snap.min()), 0.3) * 1.4
        ax.set_ylim(-y_max, y_max)
        ax.set_xlabel('x', fontsize=8)
        ax.grid(True, alpha=0.3)

        if row == 0:
            ax.set_title(f't = {t_val:.2f}s', fontsize=10, fontweight='bold')

        if col == 0:
            ax.set_ylabel(ic_name + '\n\nu(x)', fontsize=9, fontweight='bold')
        else:
            ax.set_ylabel('u(x)', fontsize=8)

plt.tight_layout()
plt.savefig('case2_periodic_bc_ic.png', dpi=150, bbox_inches='tight')
plt.show()
