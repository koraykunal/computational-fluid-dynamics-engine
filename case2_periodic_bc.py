import numpy as np
from matplotlib import pyplot as plt

from boundary.conditions import Periodic
from core.domain import Grid
from equations.burgers import BurgersEquation
from schemes.explicit_central import ExplicitCentralScheme
from schemes.upwind import UpwindScheme

nx = 200
nt = 4000
nu = 0.005
L = 2.0
grid = Grid(x_start=0.0, x_end=L, t_end=4.0, nx=nx, nt=nt, periodic=True)

eq = BurgersEquation(nu=nu)
bc = Periodic()
scheme = ExplicitCentralScheme()

u = np.zeros(nx + 2)
u[1:-1] = grid.x / L

snapshots = []
snapshot_times = []
snapshot_indices = [0, nt // 6, nt // 3, nt // 2, 2 * nt // 3, 5 * nt // 6]

for n in range(nt):
    if n in snapshot_indices:
        snapshots.append(u[1:-1].copy())
        snapshot_times.append(n * grid.dt)

    t = (n + 1) * grid.dt
    bc.apply(u, grid, t=t)
    u = scheme.step(u=u, equation=eq, grid=grid, t=t)
    bc.apply(u, grid, t=t)

snapshots.append(u[1:-1].copy())
snapshot_times.append(nt * grid.dt)

fig1, axes = plt.subplots(3, 2, figsize=(14, 10))
fig1.suptitle(r"Periyodik $BC$ $-$ Zamansal Evrim"
              f"\n(N={nx},  "
              r"$\nu$"
              f"={nu},  L={L})",
              fontsize=14, fontweight='bold')

colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(snapshots)))

for idx, ax in enumerate(axes.flat):
    if idx >= len(snapshots):
        ax.set_visible(False)
        continue

    snap = snapshots[idx]
    t_val = snapshot_times[idx]

    ax.plot(grid.x, snap, color=colors[idx], linewidth=2.5)
    ax.fill_between(grid.x, 0, snap, alpha=0.15, color=colors[idx])

    ax.axvline(x=0, color='red', linestyle='-', linewidth=2, alpha=0.6)
    ax.axvline(x=L, color='red', linestyle='-', linewidth=2, alpha=0.6)

    u_left = snap[0]
    u_right = snap[-1]
    ax.plot(0, u_left, 'ro', markersize=8, zorder=5)
    ax.plot(grid.x[-1], u_right, 'rs', markersize=8, zorder=5)

    ax.annotate(f'u(0)={u_left:.3f}', xy=(0, u_left),
                xytext=(0.15, u_left + 0.15), fontsize=8, color='red',
                arrowprops=dict(arrowstyle='->', color='red', lw=1))
    ax.annotate(f'u(L)={u_right:.3f}', xy=(grid.x[-1], u_right),
                xytext=(grid.x[-1] - 0.5, u_right + 0.15), fontsize=8, color='red',
                arrowprops=dict(arrowstyle='->', color='red', lw=1))

    ax.set_xlim(-0.1, L + 0.1)
    y_max = max(abs(snap.max()), abs(snap.min()), 0.5) * 1.3
    ax.set_ylim(-y_max, y_max)
    ax.set_xlabel('x', fontsize=9)
    ax.set_ylabel('u(x)', fontsize=9)
    ax.set_title(f't = {t_val:.2f}s', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)

    ax.text(0, ax.get_ylim()[1] * 0.92, r' $x_L$', fontsize=8,
            color='red', ha='left', va='top', fontweight='bold')
    ax.text(L, ax.get_ylim()[1] * 0.92, r'$x_R$ ', fontsize=8,
            color='red', ha='right', va='top', fontweight='bold')

plt.tight_layout()
plt.savefig('case2_periodic_evolution.png', dpi=150, bbox_inches='tight')

snap_demo = snapshots[2]

fig2, ax_bot = plt.subplots(figsize=(14, 5))
fig2.suptitle(r'Periyodik $BC$ $-$ Periyodik Uzanti',
              fontsize=14, fontweight='bold')

for shift, alpha, label in [(-L, 0.25, r'$\Omega_{-1}$'),
                             (0, 1.0, r'$\Omega_0$ (orijinal)'),
                             (L, 0.25, r'$\Omega_{+1}$')]:
    x_shifted = grid.x + shift
    ax_bot.plot(x_shifted, snap_demo, linewidth=2.5, alpha=alpha,
                color='blue' if shift == 0 else 'gray',
                label=label)
    if shift == 0:
        ax_bot.fill_between(x_shifted, 0, snap_demo, alpha=0.1, color='blue')

for xb in [0, L]:
    ax_bot.axvline(x=xb, color='red', linestyle='--', linewidth=2, alpha=0.5)

ax_bot.annotate('', xy=(-L * 0.5, 0.45), xytext=(-0.05, 0.45),
                arrowprops=dict(arrowstyle='<->', color='green', lw=2))
ax_bot.text(-L * 0.25, 0.5, r'$\equiv$', fontsize=14, ha='center',
            color='green', fontweight='bold')

ax_bot.annotate('', xy=(L + 0.05, 0.45), xytext=(L * 1.5, 0.45),
                arrowprops=dict(arrowstyle='<->', color='green', lw=2))
ax_bot.text(L * 1.25, 0.5, r'$\equiv$', fontsize=14, ha='center',
            color='green', fontweight='bold')

ax_bot.set_xlim(-L - 0.1, 2 * L + 0.1)
ax_bot.set_xlabel('x', fontsize=11)
ax_bot.set_ylabel('u(x)', fontsize=11)
ax_bot.set_title(r'$u(x) = u(x + L) = u(x - L)$', fontsize=12)
ax_bot.legend(fontsize=10)
ax_bot.grid(True, alpha=0.3)

ax_bot.annotate('', xy=(0, -0.55), xytext=(L, -0.55),
                arrowprops=dict(arrowstyle='<->', color='navy', lw=2))
ax_bot.text(L / 2, -0.65, f'L = {L:.1f}', fontsize=10,
            ha='center', color='navy', fontweight='bold')

plt.tight_layout()
plt.savefig('case2_periodic_extension.png', dpi=150, bbox_inches='tight')

plt.show()
