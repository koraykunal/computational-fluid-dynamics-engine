import numpy as np
from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection

from boundary.conditions import DirichletNeumann
from core.domain import Grid
from core.solver import Solver
from equations.burgers import BurgersEquation
from schemes.upwind import UpwindScheme

nx = 200
nt = 5000
nu = 0.02
L = 2.0
U = 1.0

grid = Grid(x_start=0.0, x_end=L, t_end=3.0, nx=nx, nt=nt, periodic=False)

eq = BurgersEquation(nu=nu)
bc = DirichletNeumann(inlet_velocity=U)
scheme = UpwindScheme()
solver = Solver(grid, eq, scheme, bc, store_every=500)

u0 = np.zeros(grid.nx + 2)
u0[1:-1] = U / 2

result = solver.run(u0)

fig = plt.figure(figsize=(16, 12))
fig.suptitle(r"1D Burgers $-$ Boru Akisi (Inlet-Outlet BC)"
             f"\n(N={nx},  "
             r"$\nu$"
             f"={nu},  "
             r"$u_{inlet}$"
             f"={U},  "
             r"$u_0$"
             f"={U/2},  "
             r"$\partial u / \partial x |_{outlet} = 0$"
             f")",
             fontsize=13, fontweight='bold')

gs = gridspec.GridSpec(3, 2, height_ratios=[1.2, 1, 1], hspace=0.4, wspace=0.3)

ax_pipe = fig.add_subplot(gs[0, :])

t_idx = len(result.t_stored) - 1
t_val = result.t_stored[t_idx]
u_final = result.u_at(t_idx)[1:-1]

pipe_radius = 0.3
ax_pipe.plot([0, L], [pipe_radius, pipe_radius], 'k-', linewidth=2.5)
ax_pipe.plot([0, L], [-pipe_radius, -pipe_radius], 'k-', linewidth=2.5)
ax_pipe.plot([0, 0], [-pipe_radius, pipe_radius], 'k-', linewidth=2.5)
ax_pipe.plot([L, L], [-pipe_radius, pipe_radius], 'k-', linewidth=2.5)

x_fine = grid.x
u_norm = (u_final - u_final.min()) / (u_final.max() - u_final.min() + 1e-10)

for i in range(len(x_fine) - 1):
    color = plt.cm.coolwarm(u_norm[i])
    ax_pipe.fill_between([x_fine[i], x_fine[i+1]],
                         [-pipe_radius * 0.95], [pipe_radius * 0.95],
                         color=color, alpha=0.7)

arrow_step = max(1, nx // 20)
for i in range(0, nx, arrow_step):
    u_val = u_final[i]
    arrow_len = u_val * 0.12
    if abs(u_val) > 0.01:
        ax_pipe.annotate('', xy=(x_fine[i] + arrow_len, 0),
                         xytext=(x_fine[i], 0),
                         arrowprops=dict(arrowstyle='->', color='navy',
                                         lw=1.5, mutation_scale=12))

x_section = L / 2
ax_pipe.axvline(x=x_section, color='red', linestyle='--', linewidth=2, alpha=0.8)
section_idx = np.argmin(np.abs(grid.x - x_section))
u_at_section = u_final[section_idx]
ax_pipe.annotate(f'x={x_section:.1f}, u={u_at_section:.3f}',
                 xy=(x_section, pipe_radius + 0.05),
                 xytext=(x_section + 0.15, pipe_radius + 0.15),
                 fontsize=10, color='red', fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5))

ax_pipe.text(-0.08, 0, r'$u_{in}=$' + f'{U}', fontsize=10, ha='right',
             va='center', fontweight='bold', color='green')
ax_pipe.text(L + 0.05, 0, r'$\frac{\partial u}{\partial x}=0$', fontsize=12,
             ha='left', va='center', fontweight='bold', color='red')

ax_pipe.set_xlim(-0.2, L + 0.2)
ax_pipe.set_ylim(-pipe_radius - 0.25, pipe_radius + 0.35)
ax_pipe.set_xlabel('x [m]', fontsize=11)
ax_pipe.set_title(f'Boru Sematigi (t = {t_val:.2f}s)', fontsize=12)
ax_pipe.set_aspect('equal')
ax_pipe.set_yticks([])

sm = plt.cm.ScalarMappable(cmap='coolwarm',
                           norm=plt.Normalize(u_final.min(), u_final.max()))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax_pipe, orientation='vertical', fraction=0.02, pad=0.02)
cbar.set_label(r'$u$ [m/s]', fontsize=10)

ax_evol = fig.add_subplot(gs[1, 0])

colors_t = plt.cm.plasma(np.linspace(0.1, 0.9, len(result.t_stored)))
for i, t_s in enumerate(result.t_stored):
    u_i = result.u_at(i)[1:-1]
    ax_evol.plot(grid.x, u_i, color=colors_t[i], linewidth=2,
                 label=f't={t_s:.2f}s')

ax_evol.axhline(y=U, color='green', linestyle=':', alpha=0.5, linewidth=1)
ax_evol.axhline(y=U/2, color='gray', linestyle=':', alpha=0.5, linewidth=1)
ax_evol.text(L * 0.85, U + 0.03, r'$u_{inlet}$', fontsize=9, color='green')
ax_evol.text(L * 0.85, U/2 + 0.03, r'$u_0 = U/2$', fontsize=9, color='gray')

ax_evol.set_xlim(grid.x[0], grid.x[-1])
ax_evol.set_xlabel('x [m]', fontsize=11)
ax_evol.set_ylabel(r'$u(x)$ [m/s]', fontsize=11)
ax_evol.set_title(r'$u(x,t)$ Zamansal Evrimi', fontsize=12)
ax_evol.legend(fontsize=8, loc='lower right')
ax_evol.grid(True, alpha=0.3)

ax_sec = fig.add_subplot(gs[1, 1])

theta = np.linspace(0, 2 * np.pi, 100)
R = 1.0
ax_sec.plot(R * np.cos(theta), R * np.sin(theta), 'k-', linewidth=2.5)

r = np.linspace(-R, R, 50)
u_profile = u_at_section * (1 - (r / R) ** 2)

norm_sec = plt.Normalize(0, u_at_section)
arrow_positions = np.linspace(-0.8, 0.8, 15)
for y_pos in arrow_positions:
    u_val = u_at_section * (1 - (y_pos / R) ** 2)
    if abs(u_val) > 0.01:
        color_val = plt.cm.coolwarm(norm_sec(u_val))
        ax_sec.annotate('', xy=(u_val * 0.7, y_pos),
                        xytext=(0, y_pos),
                        arrowprops=dict(arrowstyle='->', color=color_val,
                                        lw=1.5, mutation_scale=10))

ax_sec.plot(u_profile * 0.7, r, 'navy', linewidth=2, label=r'$u(r)$')
ax_sec.fill_betweenx(r, 0, u_profile * 0.7, alpha=0.15, color='blue')

ax_sec.annotate(r'$u_{max}$' + f' = {u_at_section:.3f}',
                xy=(u_at_section * 0.7, 0),
                xytext=(u_at_section * 0.7 + 0.15, 0.3),
                fontsize=10, color='navy', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='navy'))

ax_sec.set_xlim(-1.3, 1.3)
ax_sec.set_ylim(-1.3, 1.3)
ax_sec.set_xlabel(r'$u$ [m/s]', fontsize=11)
ax_sec.set_ylabel(r'$r/R$', fontsize=11)
ax_sec.set_title(f'Kesit Profili (x = {x_section:.1f})', fontsize=12)
ax_sec.set_aspect('equal')
ax_sec.legend(fontsize=9)
ax_sec.grid(True, alpha=0.3)

ax_inlet = fig.add_subplot(gs[2, 0])

inlet_vals = [result.u_at(i)[1] for i in range(len(result.t_stored))]
outlet_vals = [result.u_at(i)[-2] for i in range(len(result.t_stored))]
ax_inlet.plot(result.t_stored, inlet_vals, 'g-', linewidth=2, label=r'$u(x=0)$ inlet')
ax_inlet.plot(result.t_stored, outlet_vals, 'r--', linewidth=2, label=r'$u(x=L)$ outlet')
ax_inlet.axhline(y=U, color='green', linestyle=':', alpha=0.4)
ax_inlet.axhline(y=U/2, color='gray', linestyle=':', alpha=0.4)
ax_inlet.set_xlabel('t [s]', fontsize=11)
ax_inlet.set_ylabel(r'$u$ [m/s]', fontsize=11)
ax_inlet.set_title('Inlet / Outlet Degerleri', fontsize=12)
ax_inlet.legend(fontsize=9)
ax_inlet.grid(True, alpha=0.3)

ax_grad = fig.add_subplot(gs[2, 1])

for i, t_s in enumerate(result.t_stored):
    u_i = result.u_at(i)[1:-1]
    dudx = np.gradient(u_i, grid.dx)
    ax_grad.plot(grid.x, dudx, color=colors_t[i], linewidth=1.5,
                 label=f't={t_s:.2f}s')

ax_grad.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax_grad.axvline(x=L, color='red', linestyle='--', alpha=0.5)
ax_grad.set_xlim(grid.x[0], grid.x[-1])
ax_grad.set_xlabel('x [m]', fontsize=11)
ax_grad.set_ylabel(r'$\partial u / \partial x$', fontsize=11)
ax_grad.set_title(r'Hiz Gradyani $\partial u / \partial x$', fontsize=12)
ax_grad.legend(fontsize=8, loc='upper right')
ax_grad.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('case2_pipe_inlet_outlet.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nSimulasyon Bilgileri:")
print(f"  BC: Dirichlet(inlet={U}) + Neumann(outlet, du/dx=0)")
print(f"  IC: u0 = {U/2}")
print(f"  nu = {nu}")
print(f"  dt/dx = {grid.dt_over_dx:.4f}")
print(f"  Diffusion number = {nu * grid.dt / grid.dx**2:.4f}")
