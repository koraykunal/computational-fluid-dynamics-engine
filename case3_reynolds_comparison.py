import numpy as np
from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec

from boundary.conditions import Periodic
from core.domain import Grid
from core.solver import Solver
from equations.burgers import BurgersEquation
from schemes.upwind import UpwindScheme

nx = 200
L = 2.0
U = 1.0

reynolds_numbers = [10, 50, 200, 1000]
nu_values = [U * L / Re for Re in reynolds_numbers]

t_end = 2.0
n_snapshots = 11

results = {}
grids = {}

for Re, nu in zip(reynolds_numbers, nu_values):
    dx = L / nx
    dt_max = 0.4 * dx ** 2 / nu
    nt = max(5000, int(np.ceil(t_end / dt_max)) + 100)
    store_every = max(1, nt // (n_snapshots - 1))

    grid = Grid(x_start=0.0, x_end=L, t_end=t_end, nx=nx, nt=nt, periodic=True)

    eq = BurgersEquation(nu=nu)
    bc = Periodic()
    scheme = UpwindScheme()
    solver = Solver(grid, eq, scheme, bc, store_every=store_every)

    u0 = np.zeros(grid.nx + 2)
    u0[1:-1] = U * np.sin(2 * np.pi * grid.x / L)

    result = solver.run(u0)
    results[Re] = result
    grids[Re] = grid

    diff_num = nu * grid.dt / grid.dx ** 2
    cfl = U * grid.dt / grid.dx
    print(f"Re = {Re:>5d}  |  nu = {nu:.6f}  |  CFL = {cfl:.4f}  |  "
          f"Diff# = {diff_num:.6f}")

grid_ref = grids[reynolds_numbers[0]]
n_stored = len(results[reynolds_numbers[0]].t_stored)

fig1, axes1 = plt.subplots(2, 2, figsize=(15, 10))
fig1.suptitle(r"Burgers Denklemi $-$ Farkli Reynolds Sayilarinda Zamansal Evrim"
              f"\n(N={nx},  L={L},  U={U},  "
              r"$u_0 = \sin(2\pi x / L)$"
              f",  Upwind Sema)",
              fontsize=13, fontweight='bold')

colors_t = plt.cm.plasma(np.linspace(0.1, 0.9, n_stored))

for idx, (Re, ax) in enumerate(zip(reynolds_numbers, axes1.flat)):
    result = results[Re]
    grid = grids[Re]
    nu = nu_values[idx]

    for i, t_s in enumerate(result.t_stored):
        u_i = result.u_at(i)[1:-1]
        ax.plot(grid.x, u_i, color=colors_t[i], linewidth=2,
                label=f't={t_s:.2f}s')

    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)
    ax.set_xlim(grid.x[0], grid.x[-1])
    ax.set_xlabel('x [m]', fontsize=10)
    ax.set_ylabel(r'$u(x)$ [m/s]', fontsize=10)
    ax.set_title(r'$Re = $' + f'{Re}  '
                 r'($\nu$ = ' + f'{nu:.4f})', fontsize=11, fontweight='bold')
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('case3_reynolds_evolution.png', dpi=150, bbox_inches='tight')

fig2, axes2 = plt.subplots(2, 3, figsize=(18, 10))
fig2.suptitle(r"Burgers Denklemi $-$ Reynolds Sayisi Karsilastirmasi"
              f"\n(Her zaman adiminda farkli Re degerlerinin etkisi)",
              fontsize=13, fontweight='bold')

colors_re = plt.cm.tab10(np.linspace(0, 0.4, len(reynolds_numbers)))

for t_idx, ax in enumerate(axes2.flat):
    if t_idx >= n_stored:
        ax.set_visible(False)
        continue

    t_val = results[reynolds_numbers[0]].t_stored[t_idx]

    for j, Re in enumerate(reynolds_numbers):
        result = results[Re]
        grid = grids[Re]
        u_i = result.u_at(t_idx)[1:-1]
        ax.plot(grid.x, u_i, color=colors_re[j], linewidth=2,
                label=f'Re={Re}')

    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)
    ax.set_xlim(grid.x[0], grid.x[-1])
    ax.set_xlabel('x [m]', fontsize=10)
    ax.set_ylabel(r'$u(x)$ [m/s]', fontsize=10)
    ax.set_title(f't = {t_val:.2f}s', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('case3_reynolds_comparison.png', dpi=150, bbox_inches='tight')

fig3 = plt.figure(figsize=(15, 10))
fig3.suptitle(r"Burgers Denklemi $-$ Reynolds Sayisina Gore Enerji Analizi",
              fontsize=13, fontweight='bold')

gs3 = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.3)

ax3a = fig3.add_subplot(gs3[0, 0])
for j, Re in enumerate(reynolds_numbers):
    result = results[Re]
    max_vals = [np.max(np.abs(result.u_at(i)[1:-1])) for i in range(n_stored)]
    ax3a.plot(result.t_stored, max_vals, 'o-', color=colors_re[j],
              linewidth=2, markersize=5, label=f'Re={Re}')

ax3a.set_xlabel('t [s]', fontsize=11)
ax3a.set_ylabel(r'$\max |u|$ [m/s]', fontsize=11)
ax3a.set_title(r'Maksimum Genlik $\max|u(x,t)|$', fontsize=12)
ax3a.legend(fontsize=9)
ax3a.grid(True, alpha=0.3)

ax3b = fig3.add_subplot(gs3[0, 1])
for j, Re in enumerate(reynolds_numbers):
    result = results[Re]
    grid = grids[Re]
    energy = [0.5 * np.sum(result.u_at(i)[1:-1] ** 2) * grid.dx
              for i in range(n_stored)]
    ax3b.plot(result.t_stored, energy, 'o-', color=colors_re[j],
              linewidth=2, markersize=5, label=f'Re={Re}')

ax3b.set_xlabel('t [s]', fontsize=11)
ax3b.set_ylabel(r'$E_k = \frac{1}{2}\int u^2 dx$', fontsize=11)
ax3b.set_title('Kinetik Enerji', fontsize=12)
ax3b.legend(fontsize=9)
ax3b.grid(True, alpha=0.3)

ax3c = fig3.add_subplot(gs3[1, 0])
for j, Re in enumerate(reynolds_numbers):
    result = results[Re]
    grid = grids[Re]
    u_final = result.u_at(-1)[1:-1]
    dudx = np.gradient(u_final, grid.dx)
    ax3c.plot(grid.x, dudx, color=colors_re[j], linewidth=2,
              label=f'Re={Re}')

ax3c.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)
ax3c.set_xlabel('x [m]', fontsize=11)
ax3c.set_ylabel(r'$\partial u / \partial x$', fontsize=11)
ax3c.set_title(r'Son Durum Hiz Gradyani ($t_{end}$)', fontsize=12)
ax3c.legend(fontsize=9)
ax3c.grid(True, alpha=0.3)

ax3d = fig3.add_subplot(gs3[1, 1])
final_max = []
for Re in reynolds_numbers:
    result = results[Re]
    final_max.append(np.max(np.abs(result.u_at(-1)[1:-1])))

ax3d.semilogx(reynolds_numbers, final_max, 'ko-', linewidth=2, markersize=8)
for j, Re in enumerate(reynolds_numbers):
    ax3d.annotate(f'Re={Re}\n'r'$\nu$'f'={nu_values[j]:.4f}',
                  xy=(Re, final_max[j]),
                  xytext=(Re * 1.3, final_max[j] + 0.02),
                  fontsize=8, ha='left',
                  arrowprops=dict(arrowstyle='->', lw=1))

ax3d.set_xlabel('Re', fontsize=11)
ax3d.set_ylabel(r'$\max|u_{final}|$ [m/s]', fontsize=11)
ax3d.set_title(r'Reynolds Sayisi vs Son Genlik', fontsize=12)
ax3d.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('case3_reynolds_energy.png', dpi=150, bbox_inches='tight')

plt.show()

print("\n" + "=" * 65)
print("  Reynolds Sayisi Karsilastirmasi - Ozet")
print("=" * 65)
print(f"  {'Re':>6s}  {'nu':>10s}  {'max|u_final|':>13s}  {'E_k(final)':>11s}")
print("-" * 65)
for j, Re in enumerate(reynolds_numbers):
    result = results[Re]
    grid = grids[Re]
    u_final = result.u_at(-1)[1:-1]
    max_u = np.max(np.abs(u_final))
    ek = 0.5 * np.sum(u_final ** 2) * grid.dx
    print(f"  {Re:>6d}  {nu_values[j]:>10.6f}  {max_u:>13.6f}  {ek:>11.6f}")
print("=" * 65)
print(f"\n  Dusuk Re  -> difuzyon baskin, dalga hizla sonumlenir")
print(f"  Yuksek Re -> konveksiyon baskin, sok dalgasi olusur")
