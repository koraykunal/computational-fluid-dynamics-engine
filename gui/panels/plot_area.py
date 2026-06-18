from collections import deque

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QWidget, QVBoxLayout
from PyQt6.QtGui import QColor

HISTORY_MAX = 500
DARK_BG = QColor(17, 17, 17)
AXIS_COLOR = "#888888"
BORDER_PEN = pg.mkPen("#2a2a2a", width=1)
COOLWARM = pg.colormap.get("CET-D1")


def _style_plot(plot_item: pg.PlotItem):
    plot_item.getViewBox().setBackgroundColor(DARK_BG)
    plot_item.showGrid(x=True, y=True, alpha=0.15)
    for axis_name in ("bottom", "left", "top", "right"):
        ax = plot_item.getAxis(axis_name)
        ax.setPen(BORDER_PEN)
        ax.setTextPen(AXIS_COLOR)
        ax.setStyle(tickFont=pg.QtGui.QFont("Segoe UI", 8))


class PlotArea(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground(DARK_BG)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._glw)

        self._mode = "1d"
        self._x = np.array([])
        self._y = np.array([])

        self._setup_1d()
        self._reset_refs()

    def _reset_refs(self):
        self._ic_curve = None
        self._main_curve = None
        self._image_item = None
        self._image_data = None
        self._colorbar = None
        self._overlay_items = []
        self._energy_curve = None
        self._divergence_curve = None
        self._flow_status_label = None

        self._amplitude_curve = None
        self._xsection_curve = None
        self._ysection_curve = None
        self._energy_t = deque(maxlen=HISTORY_MAX)
        self._energy_vals = deque(maxlen=HISTORY_MAX)
        self._divergence_t = deque(maxlen=HISTORY_MAX)
        self._divergence_vals = deque(maxlen=HISTORY_MAX)
        self._amplitude_t = deque(maxlen=HISTORY_MAX)
        self._amplitude_vals = deque(maxlen=HISTORY_MAX)

    def set_mode(self, mode: str):
        if self._mode == mode and hasattr(self, "_p_main"):
            return
        self._mode = mode
        self._glw.setUpdatesEnabled(False)
        self._reset_refs()
        self._glw.clear()
        if mode == "flow2d":
            self._setup_flow_2d()
        elif mode == "2d":
            self._setup_2d()
        else:
            self._setup_1d()
        self._glw.setUpdatesEnabled(True)

    def _setup_1d(self):
        self._p_main = self._glw.addPlot(row=0, col=0)
        _style_plot(self._p_main)
        self._p_main.setLabel("bottom", "x [m]", color=AXIS_COLOR, size="10pt")
        self._p_main.setLabel("left", "u [m/s]", color=AXIS_COLOR, size="10pt")
        self._p_main.setTitle("u(x, t)", color="#cccccc", size="12pt")

    def _setup_2d(self):
        self._p_main = self._glw.addPlot(row=0, col=0, colspan=4)
        _style_plot(self._p_main)
        self._p_main.setLabel("bottom", "x [m]", color=AXIS_COLOR, size="10pt")
        self._p_main.setLabel("left", "y [m]", color=AXIS_COLOR, size="10pt")
        self._p_main.setTitle("u(x, y, t)", color="#cccccc", size="12pt")
        self._p_main.setAspectLocked(False)

        self._p_energy = self._glw.addPlot(row=1, col=0)
        self._p_amplitude = self._glw.addPlot(row=1, col=1)
        self._p_xsection = self._glw.addPlot(row=1, col=2)
        self._p_ysection = self._glw.addPlot(row=1, col=3)

        for p, (bx, by, title) in zip(
            [self._p_energy, self._p_amplitude, self._p_xsection, self._p_ysection],
            [("t [s]", "E_k", "Kinetik Enerji"), ("t [s]", "max|u|", "Maks. Genlik"),
             ("x [m]", "u", "x-Kesit (y=Ly/2)"), ("y [m]", "u", "y-Kesit (x=Lx/2)")],
        ):
            _style_plot(p)
            p.setLabel("bottom", bx, color=AXIS_COLOR, size="8pt")
            p.setLabel("left", by, color=AXIS_COLOR, size="8pt")
            p.setTitle(title, color="#cccccc", size="9pt")

        self._glw.ci.layout.setRowStretchFactor(0, 3)
        self._glw.ci.layout.setRowStretchFactor(1, 1)
        self._flow_status_label = self._glw.addLabel(
            row=2, col=0, colspan=4, justify="left", color="#b8b8b8", size="9pt"
        )

    def _setup_flow_2d(self):
        self._p_main = self._glw.addPlot(row=0, col=0, colspan=4)
        _style_plot(self._p_main)
        self._p_main.setLabel("bottom", "x [m]", color=AXIS_COLOR, size="10pt")
        self._p_main.setLabel("left", "y [m]", color=AXIS_COLOR, size="10pt")
        self._p_main.setTitle("|V|(x, y, t)", color="#cccccc", size="12pt")
        self._p_main.setAspectLocked(False)

        self._p_energy = self._glw.addPlot(row=1, col=0)
        self._p_amplitude = self._glw.addPlot(row=1, col=1)
        self._p_xsection = self._glw.addPlot(row=1, col=2)
        self._p_ysection = self._glw.addPlot(row=1, col=3)

        for p, (bx, by, title) in zip(
            [self._p_energy, self._p_amplitude, self._p_xsection, self._p_ysection],
            [("t [s]", "E_k", "Kinetik Enerji"), ("t [s]", "||div V||", "Divergence"),
             ("y [m]", "u", "u Merkez Hatti"), ("x [m]", "v", "v Merkez Hatti")],
        ):
            _style_plot(p)
            p.setLabel("bottom", bx, color=AXIS_COLOR, size="8pt")
            p.setLabel("left", by, color=AXIS_COLOR, size="8pt")
            p.setTitle(title, color="#cccccc", size="9pt")

        self._glw.ci.layout.setRowStretchFactor(0, 3)
        self._glw.ci.layout.setRowStretchFactor(1, 1)

    def set_grid(self, x: np.ndarray):
        self._x = x
        self._p_main.setXRange(float(x[0]), float(x[-1]))

    def set_grid_2d(self, x: np.ndarray, y: np.ndarray):
        self._x = x
        self._y = y

    def set_initial_condition(self, u_interior: np.ndarray):
        if self._x.size == 0:
            return
        if self._ic_curve is not None:
            self._p_main.removeItem(self._ic_curve)
        self._ic_curve = self._p_main.plot(
            self._x, u_interior,
            pen=pg.mkPen("#555555", width=1.5, style=pg.QtCore.Qt.PenStyle.DashLine),
            name="IC",
        )
        y_margin = max(0.2, float(np.max(np.abs(u_interior))) * 1.3)
        self._p_main.setYRange(-y_margin, y_margin)
        self._p_main.addLegend(offset=(10, 10), labelTextColor="#888888")

    def update_plot(self, step: int, u: np.ndarray, t: float):
        if self._x.size == 0 or not hasattr(self, '_p_main'):
            return
        u_interior = u[1:-1]
        if self._main_curve is None:
            self._main_curve = self._p_main.plot(
                self._x, u_interior, pen=pg.mkPen("#ffffff", width=2.0),
            )
        else:
            self._main_curve.setData(self._x, u_interior)
        self._p_main.setTitle(f"u(x, t={t:.3f}s)", color="#cccccc", size="12pt")

    def update_plot_2d(self, step: int, u: np.ndarray, t: float,
                       dx: float, dy: float, viz_mode: str = "contour"):
        if self._x.size == 0 or not hasattr(self, '_p_main'):
            return

        interior = u[1:-1, 1:-1]
        self._update_main_2d(interior, viz_mode, dx, dy)
        self._p_main.setTitle(f"u(x, y, t={t:.3f}s)", color="#cccccc", size="12pt")

        energy = 0.5 * np.sum(interior ** 2) * dx * dy
        self._energy_t.append(t)
        self._energy_vals.append(energy)
        if self._energy_curve is None:
            self._energy_curve = self._p_energy.plot(
                pen=pg.mkPen("#aaaaaa", width=1.5))
        self._energy_curve.setData(np.array(self._energy_t), np.array(self._energy_vals))

        self._amplitude_t.append(t)
        self._amplitude_vals.append(float(np.max(np.abs(interior))))
        if self._amplitude_curve is None:
            self._amplitude_curve = self._p_amplitude.plot(
                pen=pg.mkPen("#dddddd", width=1.5))
        self._amplitude_curve.setData(np.array(self._amplitude_t), np.array(self._amplitude_vals))

        ny_i, nx_i = interior.shape
        if self._xsection_curve is None:
            self._xsection_curve = self._p_xsection.plot(
                pen=pg.mkPen("#999999", width=1.5))
        self._xsection_curve.setData(self._x, interior[ny_i // 2, :])

        if self._ysection_curve is None:
            self._ysection_curve = self._p_ysection.plot(
                pen=pg.mkPen("#ffffff", width=1.5))
        self._ysection_curve.setData(self._y, interior[:, nx_i // 2])

    def update_flow_2d(self, step: int, payload, t: float,
                       dx: float, dy: float, viz_mode: str = "contour"):
        if self._x.size == 0 or not hasattr(self, '_p_main'):
            return

        state, diagnostics = payload
        u = state.u[1:-1, 1:-1]
        v = state.v[1:-1, 1:-1]
        p = state.p[1:-1, 1:-1]
        speed = np.sqrt(u ** 2 + v ** 2)

        if viz_mode == "combined":
            field = self._vorticity(u, v, dx, dy)
            title = f"vortisite(x, y, t={t:.3f}s)"
        elif viz_mode == "pressure":
            field = p
            title = f"p(x, y, t={t:.3f}s)"
        else:
            field = speed
            title = f"|V|(x, y, t={t:.3f}s)"

        self._clear_overlays()
        self._draw_heatmap(field)
        if viz_mode in ("vector", "combined"):
            self._draw_velocity_quiver(u, v, dx, dy)
        elif viz_mode == "streamline":
            self._draw_velocity_streamlines(u, v, dx, dy)
        self._p_main.setTitle(title, color="#cccccc", size="12pt")

        self._energy_t.append(t)
        self._energy_vals.append(diagnostics.kinetic_energy)
        if self._energy_curve is None:
            self._energy_curve = self._p_energy.plot(
                pen=pg.mkPen("#aaaaaa", width=1.5))
        self._energy_curve.setData(np.array(self._energy_t), np.array(self._energy_vals))

        self._divergence_t.append(t)
        self._divergence_vals.append(diagnostics.divergence_l2)
        if self._divergence_curve is None:
            self._divergence_curve = self._p_amplitude.plot(
                pen=pg.mkPen("#ffcc66", width=1.5))
        self._divergence_curve.setData(np.array(self._divergence_t), np.array(self._divergence_vals))

        ny_i, nx_i = u.shape
        if self._xsection_curve is None:
            self._xsection_curve = self._p_xsection.plot(
                pen=pg.mkPen("#999999", width=1.5))
        self._xsection_curve.setData(self._y, u[:, nx_i // 2])

        if self._ysection_curve is None:
            self._ysection_curve = self._p_ysection.plot(
                pen=pg.mkPen("#ffffff", width=1.5))
        self._ysection_curve.setData(self._x, v[ny_i // 2, :])

        if self._flow_status_label is not None:
            self._flow_status_label.setText(
                " | ".join([
                    f"regime={diagnostics.flow_regime}",
                    f"quality={diagnostics.reliability}",
                    f"Re_eff={diagnostics.effective_reynolds:.0f}",
                    f"CFL={diagnostics.cfl:.3f}",
                    f"Diff={diagnostics.diffusive_cfl:.3f}",
                    f"div={diagnostics.divergence_l2:.2e}",
                    f"Poisson={diagnostics.poisson_residual:.2e}/{diagnostics.poisson_iterations}",
                    f"nu_t,max={diagnostics.eddy_viscosity_max:.2e}",
                ])
            )

    def _update_main_2d(self, interior: np.ndarray, viz_mode: str,
                        dx: float, dy: float):
        self._clear_overlays()

        if viz_mode == "contour":
            self._draw_heatmap(interior)
        elif viz_mode == "vector":
            self._draw_heatmap(interior)
            self._draw_quiver(interior, dx, dy)
        elif viz_mode == "streamline":
            self._draw_heatmap(interior)
            self._draw_streamlines(interior, dx, dy)
        elif viz_mode == "combined":
            self._draw_heatmap(interior)
            self._draw_quiver(interior, dx, dy)
        else:
            self._draw_heatmap(interior)

    def _clear_overlays(self):
        for item in self._overlay_items:
            self._p_main.removeItem(item)
        self._overlay_items.clear()

    def _draw_heatmap(self, interior: np.ndarray):
        if self._image_item is None:
            self._image_item = pg.ImageItem()
            self._image_item.setOpts(axisOrder="row-major")
            self._p_main.addItem(self._image_item)
            self._image_item.setLookupTable(COOLWARM.getLookupTable(nPts=256, alpha=True))

            x0, y0 = float(self._x[0]), float(self._y[0])
            sx = float(self._x[-1] - self._x[0]) / max(interior.shape[1] - 1, 1)
            sy = float(self._y[-1] - self._y[0]) / max(interior.shape[0] - 1, 1)
            self._image_item.setTransform(
                pg.QtGui.QTransform().translate(x0, y0).scale(sx, sy)
            )

            self._colorbar = pg.ColorBarItem(
                values=(float(interior.min()), float(interior.max())),
                colorMap=COOLWARM, interactive=False, width=15,
            )
            self._colorbar.setImageItem(self._image_item, insert_in=self._p_main)

        img = np.array(interior, dtype=np.float32, copy=True, order="C")
        self._image_item.setImage(img)

        vmin, vmax = float(interior.min()), float(interior.max())
        if vmin == vmax:
            vmax = vmin + 1e-10
        self._image_item.setLevels([vmin, vmax])
        if self._colorbar is not None:
            self._colorbar.setLevels((vmin, vmax))

    @staticmethod
    def _gradient_field(interior: np.ndarray, dx: float, dy: float):
        gy, gx = np.gradient(interior, dy, dx)
        return gx, gy

    def _draw_quiver(self, interior: np.ndarray, dx: float, dy: float):
        gx, gy = self._gradient_field(interior, dx, dy)

        skip = max(1, interior.shape[0] // 15)
        ux = gx[::skip, ::skip]
        uy = gy[::skip, ::skip]

        xs = self._x[::skip]
        ys = self._y[::skip]
        Xq, Yq = np.meshgrid(xs, ys)

        speed = np.sqrt(ux ** 2 + uy ** 2)
        max_speed = max(float(speed.max()), 1e-10)
        scale = min(dx * skip, dy * skip) * 0.8 / max_speed

        x_start = Xq.ravel()
        y_start = Yq.ravel()
        x_end = x_start + ux.ravel() * scale
        y_end = y_start + uy.ravel() * scale

        n = len(x_start)
        connect = np.zeros(n * 2, dtype=np.int32)
        connect[::2] = 1
        connect[-1] = 0

        px = np.empty(n * 2)
        py = np.empty(n * 2)
        px[::2] = x_start
        px[1::2] = x_end
        py[::2] = y_start
        py[1::2] = y_end

        arrows = pg.PlotDataItem(px, py, connect=connect,
                                 pen=pg.mkPen("#42a5f5", width=1.5))
        self._p_main.addItem(arrows)
        self._overlay_items.append(arrows)

    def _draw_velocity_quiver(self, ux_field: np.ndarray, uy_field: np.ndarray,
                              dx: float, dy: float):
        skip = max(1, ux_field.shape[0] // 15)
        ux = ux_field[::skip, ::skip]
        uy = uy_field[::skip, ::skip]

        xs = self._x[::skip]
        ys = self._y[::skip]
        Xq, Yq = np.meshgrid(xs, ys)

        speed = np.sqrt(ux ** 2 + uy ** 2)
        max_speed = max(float(speed.max()), 1e-10)
        scale = min(dx * skip, dy * skip) * 0.8 / max_speed

        x_start = Xq.ravel()
        y_start = Yq.ravel()
        x_end = x_start + ux.ravel() * scale
        y_end = y_start + uy.ravel() * scale

        n = len(x_start)
        connect = np.zeros(n * 2, dtype=np.int32)
        connect[::2] = 1
        connect[-1] = 0

        px = np.empty(n * 2)
        py = np.empty(n * 2)
        px[::2] = x_start
        px[1::2] = x_end
        py[::2] = y_start
        py[1::2] = y_end

        arrows = pg.PlotDataItem(px, py, connect=connect,
                                 pen=pg.mkPen("#42a5f5", width=1.5))
        self._p_main.addItem(arrows)
        self._overlay_items.append(arrows)

    def _draw_streamlines(self, interior: np.ndarray, dx: float, dy: float):
        gx, gy = self._gradient_field(interior, dx, dy)
        self._draw_streamlines_from_field(gx, gy, dx, dy)

    def _draw_velocity_streamlines(self, ux: np.ndarray, uy: np.ndarray,
                                   dx: float, dy: float):
        self._draw_streamlines_from_field(ux, uy, dx, dy)

    def _draw_streamlines_from_field(self, gx: np.ndarray, gy: np.ndarray,
                                     dx: float, dy: float):
        ny_i, nx_i = gx.shape
        x0 = float(self._x[0])
        y0 = float(self._y[0])
        x1 = float(self._x[-1])
        y1 = float(self._y[-1])
        ds = min(dx, dy) * 0.4
        max_steps = 100
        n_seeds = 8

        sx = np.linspace(x0, x1, n_seeds + 2)[1:-1]
        sy = np.linspace(y0, y1, n_seeds + 2)[1:-1]
        Sx, Sy = np.meshgrid(sx, sy)
        seeds = np.column_stack([Sx.ravel(), Sy.ravel()])
        n = len(seeds)

        all_px = []
        all_py = []
        all_connect = []

        for direction in (1.0, -1.0):
            trails = np.full((max_steps + 1, n, 2), np.nan)
            trails[0] = seeds
            alive = np.ones(n, dtype=bool)
            pos = seeds.copy()

            for step in range(max_steps):
                fx = (pos[:, 0] - x0) / dx
                fy = (pos[:, 1] - y0) / dy
                ix = np.clip(fx.astype(int), 0, nx_i - 2)
                iy = np.clip(fy.astype(int), 0, ny_i - 2)
                wx = fx - ix
                wy = fy - iy

                w00 = (1 - wx) * (1 - wy)
                w10 = wx * (1 - wy)
                w01 = (1 - wx) * wy
                w11 = wx * wy

                vx = gx[iy, ix] * w00 + gx[iy, ix + 1] * w10 + gx[iy + 1, ix] * w01 + gx[iy + 1, ix + 1] * w11
                vy = gy[iy, ix] * w00 + gy[iy, ix + 1] * w10 + gy[iy + 1, ix] * w01 + gy[iy + 1, ix + 1] * w11

                speed = np.sqrt(vx * vx + vy * vy)
                slow = speed < 1e-10
                speed[slow] = 1.0

                pos[:, 0] += direction * vx / speed * ds
                pos[:, 1] += direction * vy / speed * ds

                oob = (pos[:, 0] < x0) | (pos[:, 0] > x1) | (pos[:, 1] < y0) | (pos[:, 1] > y1)
                alive &= ~slow & ~oob
                if not alive.any():
                    break

                trails[step + 1, alive] = pos[alive]

            for i in range(n):
                col = trails[:, i, :]
                valid = ~np.isnan(col[:, 0])
                pts = col[valid]
                if len(pts) > 3:
                    if direction < 0:
                        pts = pts[::-1]
                    c = np.ones(len(pts), dtype=np.int32)
                    c[-1] = 0
                    all_px.append(pts[:, 0])
                    all_py.append(pts[:, 1])
                    all_connect.append(c)

        if all_px:
            px = np.concatenate(all_px)
            py = np.concatenate(all_py)
            connect = np.concatenate(all_connect)
            item = pg.PlotDataItem(px, py, connect=connect,
                                   pen=pg.mkPen("#42a5f5", width=1.0))
            self._p_main.addItem(item)
            self._overlay_items.append(item)

    @staticmethod
    def _vorticity(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
        dvdx = np.gradient(v, dx, axis=1)
        dudy = np.gradient(u, dy, axis=0)
        return dvdx - dudy

    def reset(self):
        self._glw.setUpdatesEnabled(False)
        self._reset_refs()
        self._glw.clear()
        if self._mode == "flow2d":
            self._setup_flow_2d()
        elif self._mode == "2d":
            self._setup_2d()
        else:
            self._setup_1d()
        self._glw.setUpdatesEnabled(True)

    def save_figure(self, path: str, **kwargs):
        from pyqtgraph.exporters import ImageExporter
        exporter = ImageExporter(self._glw.scene())
        exporter.parameters()["width"] = kwargs.get("width", 1920)
        exporter.export(path)
