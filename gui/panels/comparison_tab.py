import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QPushButton,
    QSplitter, QLabel, QButtonGroup, QComboBox,
)

from gui.panels.control_panel import ControlPanel
from gui.panels.plot_area import PlotArea
from gui.simulation_worker import SimulationWorker, SimulationConfig
from gui.initial_conditions import create_initial_condition
from gui.theme import APP_STYLESHEET, BTN_TOGGLE_SM, COLORS
from schemes.registry import SCHEME_REGISTRY_1D, SCHEME_REGISTRY_2D
from core.backend import gpu_available


def build_simulation_setup(config_dict: dict) -> tuple:
    ndim = config_dict.get("ndim", 1)
    gp = config_dict["grid_params"]

    if ndim == 2:
        nx, ny = gp["nx"], gp["ny"]
        Lx = gp["x_end"] - gp["x_start"]
        Ly = gp["y_end"] - gp["y_start"]
        bc_2d = config_dict["bc_2d"]
        is_flow = config_dict.get("equation_name") == "NavierStokes"
        is_periodic_x = False if is_flow else bc_2d["left"] == "Periodic"
        is_periodic_y = False if is_flow else bc_2d["bottom"] == "Periodic"
        cached_dx = Lx / nx if is_periodic_x else Lx / (nx - 1)
        cached_dy = Ly / ny if is_periodic_y else Ly / (ny - 1)
        viz_mode = config_dict.get("viz_mode", "contour")

        x = np.linspace(gp["x_start"], gp["x_end"], nx, endpoint=(not is_periodic_x))
        y = np.linspace(gp["y_start"], gp["y_end"], ny, endpoint=(not is_periodic_y))

        sim_config = SimulationConfig(
            ndim=2,
            grid_params=gp,
            equation_name=config_dict.get("equation_name", "Burgers"),
            equation_params=config_dict["equation_params"],
            scheme_name=config_dict.get("scheme_name", "Upwind"),
            bc_name="", bc_params={},
            ic_name=config_dict["ic_name"],
            ic_params=config_dict["ic_params"],
            bc_2d=bc_2d,
            bc_2d_params=config_dict.get("bc_2d_params", {}),
            viz_mode=viz_mode,
            backend=config_dict.get("backend", "cpu"),
        )

        return ndim, sim_config, cached_dx, cached_dy, viz_mode, x, y
    else:
        nx = gp["nx"]
        L = gp["x_end"] - gp["x_start"]
        bc_name = config_dict["bc_name"]
        is_periodic = bc_name == "Periodic"
        cached_dx = L / nx if is_periodic else L / (nx - 1)

        x = np.linspace(gp["x_start"], gp["x_end"], nx, endpoint=(not is_periodic))

        sim_config = SimulationConfig(
            ndim=1,
            grid_params=gp,
            equation_name=config_dict.get("equation_name", "Burgers"),
            equation_params=config_dict["equation_params"],
            scheme_name=config_dict.get("scheme_name", "Upwind"),
            bc_name=bc_name,
            bc_params=config_dict["bc_params"],
            ic_name=config_dict["ic_name"],
            ic_params=config_dict["ic_params"],
        )

        return ndim, sim_config, cached_dx, None, None, x, None


class ComparisonPanel(QWidget):
    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.control_panel = ControlPanel()
        self.plot_area = PlotArea()
        self.worker = None
        self._worker_gen = 0
        self._cached_dx = None
        self._cached_dy = None
        self._cached_ndim = 1
        self._cached_viz_mode = "contour"

        title = QLabel(label)
        title.setStyleSheet(
            "color: #cccccc; font-weight: bold; font-size: 14px; padding: 4px;"
        )
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(title)
        right_layout.addWidget(self.plot_area, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        self._build_simulation_options(left_layout)
        left_layout.addWidget(self.control_panel)

        layout.addWidget(left)
        layout.addWidget(right, 1)

        self._status_label = title
        self._on_dimension_changed()

    @property
    def ndim(self) -> int:
        return 2 if self._dim_2d_btn.isChecked() else 1

    def _build_simulation_options(self, parent_layout):
        options = QWidget()
        options.setStyleSheet(f"QWidget {{ background: {COLORS['bg_raised']}; }}")
        options_layout = QVBoxLayout(options)
        options_layout.setContentsMargins(10, 8, 10, 6)
        options_layout.setSpacing(5)

        first_row = QHBoxLayout()
        first_row.setContentsMargins(0, 0, 0, 0)
        first_row.setSpacing(4)

        self._dim_group = QButtonGroup(self)
        self._dim_1d_btn = self._toggle_btn("1D", True)
        self._dim_2d_btn = self._toggle_btn("2D")
        self._dim_group.addButton(self._dim_1d_btn)
        self._dim_group.addButton(self._dim_2d_btn)
        self._dim_1d_btn.toggled.connect(self._on_dimension_changed)
        self._dim_2d_btn.toggled.connect(self._on_dimension_changed)

        self._scheme_combo = QComboBox()
        self._scheme_combo.setStyleSheet(self._combo_style())
        first_row.addWidget(self._dim_1d_btn)
        first_row.addWidget(self._dim_2d_btn)
        first_row.addWidget(self._scheme_combo, 1)

        second_row = QHBoxLayout()
        second_row.setContentsMargins(0, 0, 0, 0)
        second_row.setSpacing(4)

        self._backend_combo = QComboBox()
        self._backend_combo.setStyleSheet(self._combo_style())
        self._backend_combo.addItem("CPU", "cpu")
        self._backend_combo.addItem("GPU", "gpu")
        if not gpu_available():
            gpu_idx = self._backend_combo.findData("gpu")
            self._backend_combo.model().item(gpu_idx).setEnabled(False)
            self._backend_combo.setToolTip("CUDA bulunamadi")

        self._viz_combo = QComboBox()
        self._viz_combo.setStyleSheet(self._combo_style())
        for key, label in [
            ("contour", "Kontur"),
            ("vector", "Vektor"),
            ("streamline", "Akis"),
            ("combined", "Kombine"),
            ("pressure", "Basinc"),
        ]:
            self._viz_combo.addItem(label, key)

        second_row.addWidget(self._backend_combo)
        second_row.addWidget(self._viz_combo)

        options_layout.addLayout(first_row)
        options_layout.addLayout(second_row)
        parent_layout.addWidget(options)

    @staticmethod
    def _combo_style() -> str:
        return (
            f"QComboBox {{ background: {COLORS['bg_input']}; color: {COLORS['text']}; "
            f"border: 1px solid {COLORS['border']}; border-radius: 3px; padding: 3px 6px; }}"
            f"QComboBox QAbstractItemView {{ background: {COLORS['bg_raised']}; color: {COLORS['text']}; "
            f"selection-background-color: {COLORS['active_bg']}; }}"
        )

    @staticmethod
    def _toggle_btn(text: str, checked: bool = False) -> QPushButton:
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.setStyleSheet(BTN_TOGGLE_SM)
        return btn

    def _populate_scheme_combo(self):
        current = self._scheme_combo.currentData()
        self._scheme_combo.blockSignals(True)
        self._scheme_combo.clear()
        registry = SCHEME_REGISTRY_2D if self.ndim == 2 else SCHEME_REGISTRY_1D
        for key, entry in registry.items():
            self._scheme_combo.addItem(entry["label"], key)
        idx = self._scheme_combo.findData(current)
        if idx >= 0:
            self._scheme_combo.setCurrentIndex(idx)
        self._scheme_combo.blockSignals(False)

    def _on_dimension_changed(self):
        self.control_panel.set_dimension(self.ndim)
        self._populate_scheme_combo()
        is_2d = self.ndim == 2
        self._backend_combo.setVisible(is_2d)
        self._viz_combo.setVisible(is_2d)

    def _get_full_config(self) -> dict:
        config = self.control_panel.get_config()
        config["ndim"] = self.ndim
        config["scheme_name"] = self._scheme_combo.currentData() or "Upwind"
        config["backend"] = self._backend_combo.currentData() or "cpu"
        if self.ndim == 2:
            config["viz_mode"] = self._viz_combo.currentData() or "contour"
        return config

    def _dispose_worker(self):
        if self.worker is None:
            return
        old = self.worker
        self.worker = None
        self._cached_dx = None
        self._worker_gen += 1

        old.blockSignals(True)
        old.stop()
        old.wait(15000)

        self.plot_area.reset()
        old.deleteLater()

    def start(self):
        self._dispose_worker()
        self._worker_gen += 1
        gen = self._worker_gen
        self.worker = SimulationWorker()
        self.worker.step_completed.connect(
            lambda step, u, t, g=gen: self._on_step(step, u, t, g))
        self.worker.flow_step_completed.connect(
            lambda step, payload, t, g=gen: self._on_flow_step(step, payload, t, g))
        self.worker.error_occurred.connect(
            lambda msg, g=gen: self._on_error(msg, g))
        self.worker.warning_occurred.connect(
            lambda msg, g=gen: self._on_warning(msg, g))

        config_dict = self._get_full_config()
        ndim, sim_config, cached_dx, cached_dy, viz_mode, x, y = build_simulation_setup(config_dict)

        self._cached_ndim = ndim
        self._cached_dx = cached_dx
        self._cached_dy = cached_dy

        if ndim == 2 and config_dict.get("equation_name") == "NavierStokes":
            self._cached_viz_mode = viz_mode
            self.plot_area.set_mode("flow2d")
            self.plot_area.reset()
            self.plot_area.set_grid_2d(x, y)
        elif ndim == 2:
            self._cached_viz_mode = viz_mode
            self.plot_area.set_mode("2d")
            self.plot_area.reset()
            self.plot_area.set_grid_2d(x, y)
        else:
            self.plot_area.set_mode("1d")
            self.plot_area.reset()
            self.plot_area.set_grid(x)
            ic = create_initial_condition(config_dict["ic_name"], x, config_dict["ic_params"])
            self.plot_area.set_initial_condition(ic)

        self.worker.configure(sim_config)
        self.worker.start()

    def stop(self):
        self._dispose_worker()

    def _on_step(self, step, u, t, gen):
        if gen != self._worker_gen or self._cached_dx is None:
            return
        u_safe = np.ascontiguousarray(u)
        if self._cached_ndim == 2:
            self.plot_area.update_plot_2d(step, u_safe, t, self._cached_dx, self._cached_dy, self._cached_viz_mode)
        else:
            self.plot_area.update_plot(step, u_safe, t)

    def _on_flow_step(self, step, payload, t, gen):
        if gen != self._worker_gen or self._cached_dx is None:
            return
        self.plot_area.update_flow_2d(
            step, payload, t, self._cached_dx, self._cached_dy, self._cached_viz_mode)

    def _on_error(self, message, gen):
        if gen != self._worker_gen:
            return
        self._status_label.setText(f"Hata: {message}")
        self._status_label.setStyleSheet(
            "color: #f44336; font-weight: bold; font-size: 14px; padding: 4px;"
        )

    def _on_warning(self, message, gen):
        if gen != self._worker_gen:
            return
        self._status_label.setText(message)
        self._status_label.setStyleSheet(
            "color: #ff9800; font-weight: bold; font-size: 14px; padding: 4px;"
        )


class ComparisonWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CFD Engine \u2014 Karşılaştırma Modu")
        self.resize(1800, 900)
        self.setStyleSheet(APP_STYLESHEET)

        central = QWidget()
        main_layout = QVBoxLayout(central)

        toolbar = QWidget()
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(8, 4, 8, 4)

        self._start_btn = QPushButton("\u25b6 Senkronize Başlat")
        self._start_btn.setStyleSheet(
            "background: #ffffff; color: #111111; border-radius: 4px;"
            "padding: 6px 16px; font-weight: bold;"
        )
        self._start_btn.clicked.connect(self._start_both)

        self._reset_btn = QPushButton("\u23f9 Sıfırla")
        self._reset_btn.setStyleSheet(
            "background: #222222; color: #cccccc; border-radius: 4px; padding: 6px 16px;"
        )
        self._reset_btn.clicked.connect(self._reset_both)

        toolbar_layout.addWidget(self._start_btn)
        toolbar_layout.addWidget(self._reset_btn)
        toolbar_layout.addStretch()
        main_layout.addWidget(toolbar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self._panel_a = ComparisonPanel("Panel A")
        self._panel_b = ComparisonPanel("Panel B")
        splitter.addWidget(self._panel_a)
        splitter.addWidget(self._panel_b)
        main_layout.addWidget(splitter, 1)

        self.setCentralWidget(central)

    def _start_both(self):
        self._panel_a.start()
        self._panel_b.start()

    def _reset_both(self):
        self._panel_a.stop()
        self._panel_b.stop()
        self._panel_a.plot_area.reset()
        self._panel_b.plot_area.reset()

    def closeEvent(self, event):
        self._panel_a.stop()
        self._panel_b.stop()
        super().closeEvent(event)
