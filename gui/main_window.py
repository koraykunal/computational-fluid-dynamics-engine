import numpy as np
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QToolBar, QLabel,
    QPushButton, QButtonGroup, QStatusBar, QFileDialog,
    QWidgetAction, QComboBox, QTabWidget,
)

from gui.panels.control_panel import ControlPanel
from gui.panels.plot_area import PlotArea
from gui.panels.analysis_tab import AnalysisTab
from gui.panels.comparison_tab import ComparisonWindow
from gui.simulation_worker import SimulationWorker, SimulationConfig
from gui.initial_conditions import create_initial_condition
from gui.presets import PRESETS
from gui.theme import APP_STYLESHEET, BTN_TOGGLE_SM, COLORS
from schemes.registry import SCHEME_REGISTRY_1D, SCHEME_REGISTRY_2D
from core.backend import gpu_available


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CFD Engine")
        self.resize(1400, 900)
        self.setStyleSheet(APP_STYLESHEET)

        self._worker = None
        self._worker_gen = 0
        self._cached_dx = None
        self._cached_dy = None
        self._cached_nt = None
        self._cached_ndim = 1
        self._cached_viz_mode = "contour"
        self._running = False
        self._paused = False
        self._comparison = None

        self._build_menu()
        self._build_toolbar()
        self._build_central()
        self._build_status_bar()
        self._dim_1d_btn.toggled.connect(self._on_dimension_changed)
        self._on_dimension_changed()

    def _build_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("Dosya")
        save_action = QAction("PNG Dışa Aktar", self)
        save_action.triggered.connect(self._export_png)
        file_menu.addAction(save_action)
        file_menu.addSeparator()
        exit_action = QAction("Çıkış", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        sim_menu = menubar.addMenu("Simülasyon")
        start_action = QAction("Başlat", self)
        start_action.triggered.connect(self._start_simulation)
        sim_menu.addAction(start_action)
        reset_action = QAction("Sıfırla", self)
        reset_action.triggered.connect(self._reset_simulation)
        sim_menu.addAction(reset_action)

        comp_menu = menubar.addMenu("Karşılaştırma")
        comp_action = QAction("Karşılaştırma Modunu Aç", self)
        comp_action.triggered.connect(self._open_comparison)
        comp_menu.addAction(comp_action)

        preset_menu = menubar.addMenu("Senaryolar")
        for name in PRESETS:
            action = QAction(name, self)
            action.triggered.connect(lambda checked, n=name: self._load_preset(n))
            preset_menu.addAction(action)

    def _build_toolbar(self):
        toolbar = QToolBar()
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        tb_btn = (
            "QPushButton { background: #222222; color: #cccccc; border: 1px solid #2a2a2a;"
            "border-radius: 3px; padding: 4px 12px; }"
            "QPushButton:hover { border-color: #555555; }"
            "QPushButton:disabled { color: #444444; }"
        )

        self._start_btn = QPushButton("\u25b6 Başlat")
        self._start_btn.setStyleSheet(tb_btn)
        self._start_btn.clicked.connect(self._start_simulation)

        self._pause_btn = QPushButton("\u23f8 Duraklat")
        self._pause_btn.setStyleSheet(tb_btn)
        self._pause_btn.clicked.connect(self._toggle_pause)
        self._pause_btn.setEnabled(False)

        self._reset_btn = QPushButton("\u23f9 Sıfırla")
        self._reset_btn.setStyleSheet(tb_btn)
        self._reset_btn.clicked.connect(self._reset_simulation)

        toolbar.addWidget(self._start_btn)
        toolbar.addWidget(self._pause_btn)
        toolbar.addWidget(self._reset_btn)
        toolbar.addWidget(self._sep())

        self._dim_group = QButtonGroup(self)
        self._dim_1d_btn = self._toggle_btn("1D", True)
        self._dim_2d_btn = self._toggle_btn("2D")
        self._dim_group.addButton(self._dim_1d_btn)
        self._dim_group.addButton(self._dim_2d_btn)
        toolbar.addWidget(self._dim_1d_btn)
        toolbar.addWidget(self._dim_2d_btn)
        toolbar.addWidget(self._sep())

        self._scheme_registry_1d = SCHEME_REGISTRY_1D
        self._scheme_registry_2d = SCHEME_REGISTRY_2D
        self._scheme_combo = QComboBox()
        self._scheme_combo.setStyleSheet(
            f"QComboBox {{ background: {COLORS['bg_input']}; color: {COLORS['text']}; "
            f"border: 1px solid {COLORS['border']}; border-radius: 3px; padding: 3px 8px; min-width: 120px; }}"
            f"QComboBox QAbstractItemView {{ background: {COLORS['bg_raised']}; color: {COLORS['text']}; "
            f"selection-background-color: {COLORS['active_bg']}; }}"
        )
        self._populate_scheme_combo()
        toolbar.addWidget(self._scheme_combo)
        toolbar.addWidget(self._sep())

        self._backend_group = QButtonGroup(self)
        self._cpu_btn = self._toggle_btn("CPU", True)
        self._gpu_btn = self._toggle_btn("GPU")
        if not gpu_available():
            self._gpu_btn.setEnabled(False)
            self._gpu_btn.setToolTip("CUDA bulunamadı")
        self._backend_group.addButton(self._cpu_btn)
        self._backend_group.addButton(self._gpu_btn)
        self._backend_actions = [
            self._add_widget_action(toolbar, self._cpu_btn),
            self._add_widget_action(toolbar, self._gpu_btn),
            self._add_widget_action(toolbar, self._sep()),
        ]

        self._speed_group = QButtonGroup(self)
        self._speed_buttons = {}
        for speed in [1, 2, 5, 10]:
            btn = self._toggle_btn(f"{speed}x", speed == 1)
            self._speed_group.addButton(btn)
            self._speed_buttons[speed] = btn
            btn.clicked.connect(lambda checked, s=speed: self._set_speed(s))
            toolbar.addWidget(btn)
        toolbar.addWidget(self._sep())

        self._viz_group = QButtonGroup(self)
        self._viz_buttons = {}
        self._viz_actions = []
        for key, label in [("contour", "Kontür"), ("vector", "Vektör"),
                           ("streamline", "Akış"), ("combined", "Kombine"),
                           ("pressure", "Basinc")]:
            btn = self._toggle_btn(label, key == "contour")
            self._viz_group.addButton(btn)
            self._viz_buttons[key] = btn
            self._viz_actions.append(self._add_widget_action(toolbar, btn))

        spacer = QWidget()
        spacer.setFixedWidth(12)
        toolbar.addWidget(spacer)

        self._status_info = QLabel("Hazır")
        self._status_info.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")
        toolbar.addWidget(self._status_info)

    def _add_widget_action(self, toolbar: QToolBar, widget: QWidget) -> QWidgetAction:
        action = QWidgetAction(toolbar)
        action.setDefaultWidget(widget)
        toolbar.addAction(action)
        return action

    def _toggle_btn(self, text: str, checked: bool = False) -> QPushButton:
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.setStyleSheet(BTN_TOGGLE_SM)
        return btn

    def _sep(self) -> QLabel:
        s = QLabel("\u2502")
        s.setStyleSheet("color: #333333; padding: 0 4px;")
        return s

    def _populate_scheme_combo(self):
        self._scheme_combo.blockSignals(True)
        self._scheme_combo.clear()
        registry = self._scheme_registry_2d if self.ndim == 2 else self._scheme_registry_1d
        for key, entry in registry.items():
            self._scheme_combo.addItem(entry["label"], key)
        self._scheme_combo.blockSignals(False)

    def _on_dimension_changed(self):
        is_2d = self._dim_2d_btn.isChecked()
        for action in self._backend_actions:
            action.setVisible(is_2d)
        for action in self._viz_actions:
            action.setVisible(is_2d)
        self._control_panel.set_dimension(2 if is_2d else 1)
        self._populate_scheme_combo()

    @property
    def ndim(self) -> int:
        return 2 if self._dim_2d_btn.isChecked() else 1

    def _build_central(self):
        self._tabs = QTabWidget()
        self._tabs.setStyleSheet(
            f"QTabWidget::pane {{ border: none; background: {COLORS['bg']}; }}"
            f"QTabBar::tab {{ background: {COLORS['bg_raised']}; color: {COLORS['text_secondary']}; "
            f"border: 1px solid {COLORS['border']}; padding: 6px 16px; margin-right: 2px; }}"
            f"QTabBar::tab:selected {{ background: {COLORS['bg']}; color: {COLORS['text']}; "
            f"border-bottom: 2px solid #ffffff; }}"
        )

        sim_widget = QWidget()
        sim_layout = QHBoxLayout(sim_widget)
        sim_layout.setContentsMargins(0, 0, 0, 0)
        sim_layout.setSpacing(0)
        self._control_panel = ControlPanel()
        self._plot_area = PlotArea()
        sim_layout.addWidget(self._control_panel)
        sim_layout.addWidget(self._plot_area, 1)

        self._analysis_tab = AnalysisTab()

        self._tabs.addTab(sim_widget, "Simülasyon")
        self._tabs.addTab(self._analysis_tab, "Analiz")

        self.setCentralWidget(self._tabs)

    def _build_status_bar(self):
        self._statusbar = QStatusBar()
        self.setStatusBar(self._statusbar)
        self._statusbar_label = QLabel("Hazır")
        self._statusbar.addWidget(self._statusbar_label)

    def _dispose_worker(self):
        if self._worker is None:
            return
        old = self._worker
        self._worker = None
        self._running = False
        self._cached_dx = None

        old.blockSignals(True)
        old.stop()
        old.wait(15000)

        self._plot_area.reset()
        old.deleteLater()

    def _create_worker(self):
        self._dispose_worker()
        self._worker_gen += 1
        gen = self._worker_gen
        self._worker = SimulationWorker()
        self._worker.step_completed.connect(
            lambda step, u, t, g=gen: self._on_step_completed(step, u, t, g))
        self._worker.flow_step_completed.connect(
            lambda step, payload, t, g=gen: self._on_flow_step_completed(step, payload, t, g))
        self._worker.simulation_finished.connect(
            lambda g=gen: self._on_simulation_finished(g))
        self._worker.error_occurred.connect(
            lambda msg, g=gen: self._on_error(msg, g))
        self._worker.warning_occurred.connect(
            lambda msg, g=gen: self._on_warning(msg, g))

    def _get_full_config(self) -> dict:
        config = self._control_panel.get_config()
        config["ndim"] = self.ndim
        config["scheme_name"] = self._scheme_combo.currentData() or "Upwind"
        config["backend"] = "gpu" if self._gpu_btn.isChecked() else "cpu"
        if self.ndim == 2:
            config["viz_mode"] = self._get_viz_mode()
        return config

    def _get_viz_mode(self) -> str:
        for key, btn in self._viz_buttons.items():
            if btn.isChecked():
                return key
        return "contour"

    def _start_simulation(self):
        self._start_btn.setEnabled(False)
        self._pause_btn.setEnabled(False)
        self._create_worker()

        config_dict = self._get_full_config()
        ndim = config_dict["ndim"]
        self._cached_ndim = ndim

        if ndim == 2:
            self._start_simulation_2d(config_dict)
        else:
            self._start_simulation_1d(config_dict)

    def _start_simulation_1d(self, config_dict):
        gp = config_dict["grid_params"]
        nx = gp["nx"]
        L = gp["x_end"] - gp["x_start"]
        is_periodic = config_dict["bc_name"] == "Periodic"
        self._cached_dx = L / nx if is_periodic else L / (nx - 1)
        self._cached_nt = gp["nt"]

        x = np.linspace(gp["x_start"], gp["x_end"], nx, endpoint=(not is_periodic))
        self._plot_area.set_mode("1d")
        self._plot_area.set_grid(x)

        ic = create_initial_condition(config_dict["ic_name"], x, config_dict["ic_params"])
        self._plot_area.set_initial_condition(ic)

        config = SimulationConfig(
            ndim=1, grid_params=gp,
            equation_name=config_dict.get("equation_name", "Burgers"),
            equation_params=config_dict["equation_params"],
            scheme_name=config_dict["scheme_name"],
            bc_name=config_dict["bc_name"], bc_params=config_dict["bc_params"],
            ic_name=config_dict["ic_name"], ic_params=config_dict["ic_params"],
        )
        self._worker.configure(config)
        self._worker.start()
        self._set_running_state(config_dict)

    def _start_simulation_2d(self, config_dict):
        if config_dict.get("equation_name") == "NavierStokes":
            self._start_navier_stokes_2d(config_dict)
            return

        gp = config_dict["grid_params"]
        nx, ny = gp["nx"], gp["ny"]
        Lx = gp["x_end"] - gp["x_start"]
        Ly = gp["y_end"] - gp["y_start"]
        bc_2d = config_dict["bc_2d"]

        is_periodic_x = bc_2d["left"] == "Periodic"
        is_periodic_y = bc_2d["bottom"] == "Periodic"
        self._cached_dx = Lx / nx if is_periodic_x else Lx / (nx - 1)
        self._cached_dy = Ly / ny if is_periodic_y else Ly / (ny - 1)
        self._cached_nt = gp["nt"]
        self._cached_viz_mode = config_dict.get("viz_mode", "contour")

        x = np.linspace(gp["x_start"], gp["x_end"], nx, endpoint=(not is_periodic_x))
        y = np.linspace(gp["y_start"], gp["y_end"], ny, endpoint=(not is_periodic_y))
        self._plot_area.set_mode("2d")
        self._plot_area.set_grid_2d(x, y)

        config = SimulationConfig(
            ndim=2, grid_params=gp,
            equation_name=config_dict.get("equation_name", "Burgers"),
            equation_params=config_dict["equation_params"],
            scheme_name=config_dict["scheme_name"],
            bc_name="", bc_params={},
            ic_name=config_dict["ic_name"], ic_params=config_dict["ic_params"],
            bc_2d=bc_2d, bc_2d_params=config_dict.get("bc_2d_params", {}),
            viz_mode=self._cached_viz_mode, backend=config_dict.get("backend", "cpu"),
        )
        self._worker.configure(config)
        self._worker.start()
        self._set_running_state(config_dict)

    def _start_navier_stokes_2d(self, config_dict):
        gp = config_dict["grid_params"]
        nx, ny = gp["nx"], gp["ny"]
        Lx = gp["x_end"] - gp["x_start"]
        Ly = gp["y_end"] - gp["y_start"]
        self._cached_dx = Lx / (nx - 1)
        self._cached_dy = Ly / (ny - 1)
        self._cached_nt = gp["nt"]
        self._cached_viz_mode = config_dict.get("viz_mode", "contour")

        x = np.linspace(gp["x_start"], gp["x_end"], nx)
        y = np.linspace(gp["y_start"], gp["y_end"], ny)
        self._plot_area.set_mode("flow2d")
        self._plot_area.set_grid_2d(x, y)

        config = SimulationConfig(
            ndim=2, grid_params=gp,
            equation_name="NavierStokes",
            equation_params=config_dict["equation_params"],
            scheme_name=config_dict.get("scheme_name", "Projection"),
            bc_name="", bc_params={},
            ic_name=config_dict["ic_name"], ic_params=config_dict["ic_params"],
            bc_2d=config_dict.get("bc_2d", {}),
            bc_2d_params=config_dict.get("bc_2d_params", {}),
            viz_mode=self._cached_viz_mode,
            backend="cpu",
        )
        self._worker.configure(config)
        self._worker.start()
        self._set_running_state(config_dict)

    def _set_running_state(self, config_dict):
        self._running = True
        self._paused = False
        self._pause_btn.setEnabled(True)
        self._pause_btn.setText("\u23f8 Duraklat")

        gp = config_dict["grid_params"]
        eq_name = config_dict.get("equation_name", "Burgers")
        backend = config_dict.get("backend", "cpu")
        scheme = "Projection" if eq_name == "NavierStokes" else config_dict["scheme_name"]
        info = f"{eq_name} | {scheme} | nx={gp['nx']}"
        if self._cached_ndim == 2:
            info += f" | ny={gp['ny']}"
        info += f" | dt={gp['t_end']/gp['nt']:.6f}s"
        if backend == "gpu":
            info += " | GPU"
        self._statusbar_label.setText(info)

    def _toggle_pause(self):
        if self._worker is None:
            return
        if not self._paused:
            self._worker.pause()
            self._pause_btn.setText("\u25b6 Devam")
            self._status_info.setText("Duraklatıldı")
            self._paused = True
        else:
            self._worker.resume()
            self._pause_btn.setText("\u23f8 Duraklat")
            self._paused = False

    def _reset_simulation(self):
        self._dispose_worker()
        self._running = False
        self._paused = False
        self._cached_dx = None
        self._cached_dy = None
        self._cached_nt = None
        self._cached_ndim = self.ndim
        self._plot_area.set_mode("2d" if self.ndim == 2 else "1d")
        self._start_btn.setEnabled(True)
        self._pause_btn.setEnabled(False)
        self._pause_btn.setText("\u23f8 Duraklat")
        self._status_info.setText("Hazır")
        self._status_info.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")
        self._statusbar_label.setText("Hazır")

    def _set_speed(self, speed):
        if self._worker is not None:
            self._worker.set_speed(speed)

    def _on_step_completed(self, step, u, t, gen):
        if gen != self._worker_gen or not self._running or self._worker is None:
            return
        u_safe = np.ascontiguousarray(u)
        if self._cached_ndim == 2:
            self._plot_area.update_plot_2d(
                step, u_safe, t, self._cached_dx, self._cached_dy, self._cached_viz_mode)
        else:
            self._plot_area.update_plot(step, u_safe, t)
        self._status_info.setText(f"t = {t:.3f}s | Adım: {step}/{self._cached_nt}")
        self._status_info.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")

    def _on_flow_step_completed(self, step, payload, t, gen):
        if gen != self._worker_gen or not self._running or self._worker is None:
            return
        self._plot_area.update_flow_2d(
            step, payload, t, self._cached_dx, self._cached_dy, self._cached_viz_mode)
        _, diagnostics = payload
        self._status_info.setText(
            f"t = {t:.3f}s | Adim: {step}/{self._cached_nt} | "
            f"{diagnostics.reliability} | CFL={diagnostics.cfl:.2f} | div={diagnostics.divergence_l2:.2e}"
        )
        self._status_info.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")

    def _on_simulation_finished(self, gen):
        if gen != self._worker_gen:
            return
        self._running = False
        self._start_btn.setEnabled(True)
        self._pause_btn.setEnabled(False)
        self._status_info.setText("Tamamlandı")

    def _on_error(self, message, gen):
        if gen != self._worker_gen:
            return
        self._running = False
        self._start_btn.setEnabled(True)
        self._pause_btn.setEnabled(False)
        self._status_info.setText(f"Hata: {message}")
        self._status_info.setStyleSheet("color: #f44336; font-size: 11px;")

    def _on_warning(self, message, gen):
        if gen != self._worker_gen:
            return
        self._status_info.setText(message)
        self._status_info.setStyleSheet("color: #ff9800; font-size: 11px;")

    def _export_png(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "PNG Dışa Aktar", "simulation.png", "PNG (*.png)")
        if path:
            self._plot_area.save_figure(path)

    def _open_comparison(self):
        if self._comparison is not None and self._comparison.isVisible():
            self._comparison.raise_()
            self._comparison.activateWindow()
            return
        self._comparison = ComparisonWindow()
        self._comparison.show()

    def _load_preset(self, name):
        preset = PRESETS[name]
        ndim = preset.get("ndim", 1)
        if ndim == 2:
            self._dim_2d_btn.setChecked(True)
        else:
            self._dim_1d_btn.setChecked(True)
        self._control_panel.load_config(preset)
        scheme = preset.get("scheme_name", "Upwind")
        idx = self._scheme_combo.findData(scheme)
        if idx >= 0:
            self._scheme_combo.setCurrentIndex(idx)
        backend = preset.get("backend", "cpu")
        if backend == "gpu" and self._gpu_btn.isEnabled():
            self._gpu_btn.setChecked(True)
        else:
            self._cpu_btn.setChecked(True)
        viz = preset.get("viz_mode", "contour")
        if viz in self._viz_buttons:
            self._viz_buttons[viz].setChecked(True)

    def closeEvent(self, event):
        self._dispose_worker()
        if self._comparison is not None and self._comparison.isVisible():
            self._comparison.close()
        event.accept()
