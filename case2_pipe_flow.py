import numpy as np
from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection

from boundary.conditions import Periodic, DirichletNeumann
from core.domain import Grid
from core.solver import Solver
from equations.burgers import BurgersEquation
from schemes.upwind import UpwindScheme

nx = 200
nt = 5000
nu = 0.02
L = 2.0
grid = Grid(x_start=0.0, x_end=L, t_end=3.0, nx=nx, nt=nt, periodic=False)

eq = BurgersEquation(nu=nu)
U = 1.0
bc = DirichletNeumann(inlet_velocity=U)
scheme = UpwindScheme()
solver = Solver(grid, eq, scheme, bc, store_every=500)

u0 = np.zeros(grid.nx + 2)
u0[1:-1] = U / 2

result = solver.run(u0)

t_idx = len(result.t_stored) // 2
t_val = result.t_stored[t_idx]
u_snap = result.u_at(t_idx)[1:-1]

x_section = L / 2
section_idx = np.argmin(np.abs(grid.x - x_section))
u_at_section = u_snap[section_idx]

fig = plt.figure(figsize=(16, 10))
fig.suptitle(r"1D Burgers Denklemi $-$ Boru Akisi"
             f"\n(N={nx},  "
             r"$\nu$"
             f"={nu},  t={t_val:.2f}s)",
             fontsize=14, fontweight='bold')

gs = gridspec.GridSpec(2, 2, height_ratios=[1.2, 1], hspace=0.35, wspace=0.3)

ax1 = fig.add_subplot(gs[0, :])

pipe_y_center = 0.0
pipe_radius = 0.3

ax1.plot([0, L], [pipe_radius, pipe_radius], 'k-', linewidth=2.5)
ax1.plot([0, L], [-pipe_radius, -pipe_radius], 'k-', linewidth=2.5)
ax1.plot([0, 0], [-pipe_radius, pipe_radius], 'k-', linewidth=2.5)
ax1.plot([L, L], [-pipe_radius, pipe_radius], 'k-', linewidth=2.5)

x_fine = grid.x
u_normalized = (u_snap - u_snap.min()) / (u_snap.max() - u_snap.min() + 1e-10)

for i in range(len(x_fine) - 1):
    color = plt.cm.coolwarm(u_normalized[i])
    ax1.fill_between([x_fine[i], x_fine[i+1]],
                     [-pipe_radius * 0.95, -pipe_radius * 0.95],
                     [pipe_radius * 0.95, pipe_radius * 0.95],
                     color=color, alpha=0.7)

arrow_step = max(1, nx // 20)
for i in range(0, nx, arrow_step):
    u_val = u_snap[i]
    arrow_len = u_val * 0.15
    if abs(u_val) > 0.01:
        ax1.annotate('', xy=(x_fine[i] + arrow_len, pipe_y_center),
                     xytext=(x_fine[i], pipe_y_center),
                     arrowprops=dict(arrowstyle='->', color='navy',
                                     lw=1.5, mutation_scale=12))

ax1.axvline(x=x_section, color='red', linestyle='--', linewidth=2, alpha=0.8)
ax1.annotate(f'x = {x_section:.1f}\nu = {u_at_section:.3f}',
             xy=(x_section, pipe_radius + 0.05),
             xytext=(x_section + 0.15, pipe_radius + 0.15),
             fontsize=10, color='red', fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='red', lw=1.5))

ax1.annotate('', xy=(0.5, -pipe_radius - 0.08),
             xytext=(0.1, -pipe_radius - 0.08),
             arrowprops=dict(arrowstyle='->', color='gray', lw=1.2))
ax1.text(0.55, -pipe_radius - 0.08, 'x', fontsize=9, color='gray',
         va='center', style='italic')

ax1.text(-0.05, 0, 'x=0', fontsize=10, ha='right', va='center',
         fontweight='bold', color='green')
ax1.text(L + 0.05, 0, 'x=L', fontsize=10, ha='left', va='center',
         fontweight='bold', color='red')

ax1.set_xlim(-0.15, L + 0.15)
ax1.set_ylim(-pipe_radius - 0.25, pipe_radius + 0.35)
ax1.set_xlabel('x [m]', fontsize=11)
ax1.set_title(r'$u(x,t)$ Dagilimi $-$ Boru Sematigi', fontsize=12)
ax1.set_aspect('equal')
ax1.set_yticks([])

sm = plt.cm.ScalarMappable(cmap='coolwarm',
                           norm=plt.Normalize(u_snap.min(), u_snap.max()))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax1, orientation='vertical', fraction=0.02, pad=0.02)
cbar.set_label(r'$u$ [m/s]', fontsize=10)

ax2 = fig.add_subplot(gs[1, 0])

points = np.array([grid.x, u_snap]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)
norm = plt.Normalize(u_snap.min(), u_snap.max())
lc = LineCollection(segments, cmap='coolwarm', norm=norm, linewidth=2.5)
lc.set_array(u_snap)
ax2.add_collection(lc)

ax2.axvline(x=x_section, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
ax2.plot(x_section, u_at_section, 'ro', markersize=10, zorder=5)
ax2.annotate(f'u({x_section:.1f}) = {u_at_section:.3f}',
             xy=(x_section, u_at_section),
             xytext=(x_section + 0.2, u_at_section + 0.15),
             fontsize=10, color='red', fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='red'))

u_initial = result.u_at(0)[1:-1]
ax2.plot(grid.x, u_initial, 'k--', alpha=0.4, linewidth=1, label=r'$t=0$ (IC)')

ax2.set_xlim(grid.x[0], grid.x[-1])
ax2.set_ylim(u_snap.min() - 0.2, u_snap.max() + 0.2)
ax2.set_xlabel('x [m]', fontsize=11)
ax2.set_ylabel(r'$u(x)$ [m/s]', fontsize=11)
ax2.set_title(r'Hiz Profili $u(x)$', fontsize=12)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

ax3 = fig.add_subplot(gs[1, 1])

theta = np.linspace(0, 2 * np.pi, 100)
R = 1.0
ax3.plot(R * np.cos(theta), R * np.sin(theta), 'k-', linewidth=2.5)

r = np.linspace(-R, R, 50)
u_profile = u_at_section * (1 - (r / R) ** 2)

arrow_positions = np.linspace(-0.8, 0.8, 15)
for y_pos in arrow_positions:
    u_val = u_at_section * (1 - (y_pos / R) ** 2)
    if abs(u_val) > 0.01:
        color_val = plt.cm.coolwarm(norm(u_val))
        ax3.annotate('', xy=(u_val * 0.7, y_pos),
                     xytext=(0, y_pos),
                     arrowprops=dict(arrowstyle='->', color=color_val,
                                     lw=1.5, mutation_scale=10))

ax3.plot(u_profile * 0.7, r, 'navy', linewidth=2, label=r'$u(r)$')
ax3.fill_betweenx(r, 0, u_profile * 0.7, alpha=0.15, color='blue')

ax3.annotate(r'$u_{max}$' + f' = {u_at_section:.3f}',
             xy=(u_at_section * 0.7, 0),
             xytext=(u_at_section * 0.7 + 0.15, 0.3),
             fontsize=10, color='navy', fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='navy'))

ax3.set_xlim(-1.3, 1.3)
ax3.set_ylim(-1.3, 1.3)
ax3.set_xlabel(r'$u$ [m/s]', fontsize=11)
ax3.set_ylabel(r'$r/R$', fontsize=11)
ax3.set_title(f'Kesit Hiz Profili (x = {x_section:.1f})', fontsize=12)
ax3.set_aspect('equal')
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('case2_pipe_flow.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nSimulasyon Bilgileri:")
print(f"  Denklem: Burgers (nu={nu})")
print(f"  Sema: Upwind")
print(f"  Grid: nx={nx}, nt={nt}")
print(f"  dt/dx: {grid.dt_over_dx:.4f}")
print(f"  Kesit x={x_section:.1f} de hiz: u={u_at_section:.4f}")
