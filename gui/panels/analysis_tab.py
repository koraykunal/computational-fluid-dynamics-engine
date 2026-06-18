from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QComboBox, QPushButton, QSpinBox,
    QDoubleSpinBox, QFrame, QCheckBox, QScrollArea, QTableWidget,
    QTableWidgetItem, QHeaderView, QSplitter, QFileDialog,
)
import numpy as np
import pyqtgraph as pg

from analysis.convergence import ConvergenceResult, convergence_study_1d
from analysis.fingerprint import compare_scheme_fingerprints_1d
from analysis.report import ExperimentReport, export_report_json
from analysis.scheme_comparison import compare_schemes_1d
from analysis.stability_atlas import scan_cfl_1d
from benchmarks.scalar_1d import diffusion_gaussian, linear_advection_sine
from boundary.conditions import Periodic
from equations.registry import EQUATION_REGISTRY_1D, create_equation_1d
from gui.theme import COLORS, LABEL_STYLE, SECTION_HEADER
from schemes.registry import SCHEME_REGISTRY_1D, create_scheme_1d


DARK_BG = "#111111"
AXIS_COLOR = "#888888"
PLOT_COLORS = [
    "#42a5f5", "#ef5350", "#66bb6a", "#ffa726", "#ab47bc",
    "#26c6da", "#ec407a", "#8d6e63", "#78909c",
]


def _style_plot(p):
    p.getViewBox().setBackgroundColor(DARK_BG)
    p.showGrid(x=True, y=True, alpha=0.15)
    for axis in ("bottom", "left", "top", "right"):
        ax = p.getAxis(axis)
        ax.setPen(pg.mkPen("#2a2a2a", width=1))
        ax.setTextPen(AXIS_COLOR)


class ConvergenceWorker(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, equation, scheme_factory, bc_factory, ic_func, exact_func,
                 x_start, x_end, t_end, base_nx, refinements, cfl):
        super().__init__()
        self._args = (
            equation, scheme_factory, bc_factory, ic_func, exact_func,
            x_start, x_end, t_end, base_nx, refinements, cfl,
        )

    def run(self):
        try:
            self.finished.emit(convergence_study_1d(*self._args))
        except Exception as e:
            self.error.emit(str(e))


class ComparisonWorker(QThread):
    finished = pyqtSignal(object, object, object)
    error = pyqtSignal(str)

    def __init__(self, equation, scheme_factories, bc_factory, ic_func, exact_func, params):
        super().__init__()
        self._equation = equation
        self._scheme_factories = scheme_factories
        self._bc_factory = bc_factory
        self._ic_func = ic_func
        self._exact_func = exact_func
        self._params = params

    def run(self):
        try:
            x, u_exact, results = compare_schemes_1d(
                self._equation,
                self._scheme_factories,
                self._bc_factory,
                self._ic_func,
                self._exact_func,
                **self._params,
            )
            self.finished.emit(x, u_exact, results)
        except Exception as e:
            self.error.emit(str(e))


class FingerprintWorker(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, benchmark, scheme_factories):
        super().__init__()
        self._benchmark = benchmark
        self._scheme_factories = scheme_factories

    def run(self):
        try:
            self.finished.emit(compare_scheme_fingerprints_1d(self._benchmark, self._scheme_factories))
        except Exception as e:
            self.error.emit(str(e))


class StabilityWorker(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, benchmark_factory, scheme_factory, cfl_values, nx):
        super().__init__()
        self._benchmark_factory = benchmark_factory
        self._scheme_factory = scheme_factory
        self._cfl_values = cfl_values
        self._nx = nx

    def run(self):
        try:
            self.finished.emit(scan_cfl_1d(self._benchmark_factory, self._scheme_factory, self._cfl_values, self._nx))
        except Exception as e:
            self.error.emit(str(e))


class AnalysisTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._last_report = None

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_controls())
        splitter.addWidget(self._build_plots())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

    def _build_controls(self):
        panel = QWidget()
        panel.setFixedWidth(280)
        panel.setStyleSheet(f"QWidget {{ background: {COLORS['bg_raised']}; }}")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        container = QWidget()
        self._ctrl_layout = QVBoxLayout(container)
        self._ctrl_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._ctrl_layout.setSpacing(4)
        self._ctrl_layout.setContentsMargins(10, 8, 10, 8)

        self._build_mode_section()
        self._build_equation_section()
        self._build_grid_section()
        self._build_scheme_section()
        self._build_run_section()

        self._ctrl_layout.addStretch()
        scroll.setWidget(container)

        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return panel

    def _add_header(self, text):
        label = QLabel(text)
        label.setStyleSheet(SECTION_HEADER)
        self._ctrl_layout.addWidget(label)

    def _build_mode_section(self):
        self._add_header("ANALİZ MODU")
        self._mode_combo = QComboBox()
        self._mode_combo.addItems([
            "Yakınsama Analizi",
            "Şema Karşılaştırma",
            "Scheme Fingerprint",
            "Stability Atlas",
        ])
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self._ctrl_layout.addWidget(self._mode_combo)

    def _build_equation_section(self):
        self._add_header("DENKLEM")
        self._eq_combo = QComboBox()
        for key, entry in EQUATION_REGISTRY_1D.items():
            self._eq_combo.addItem(entry["label"], key)
        self._ctrl_layout.addWidget(self._eq_combo)

    def _build_grid_section(self):
        self._add_header("PARAMETRELER")
        self._base_nx = self._add_spin("Temel nx", 20, 500, 50, 10)
        self._refinements = self._add_spin("Refinement sayısı", 3, 7, 5, 1)
        self._t_end = self._add_double_spin("t_end", 0.01, 10.0, 0.5, 2, 0.1)
        self._cfl = self._add_double_spin("CFL / max CFL", 0.05, 1.5, 0.5, 2, 0.05)

    def _add_spin(self, label_text, min_val, max_val, default, step):
        label = QLabel(label_text)
        label.setStyleSheet(LABEL_STYLE)
        self._ctrl_layout.addWidget(label)
        spin = QSpinBox()
        spin.setRange(min_val, max_val)
        spin.setValue(default)
        spin.setSingleStep(step)
        self._ctrl_layout.addWidget(spin)
        return spin

    def _add_double_spin(self, label_text, min_val, max_val, default, decimals, step):
        label = QLabel(label_text)
        label.setStyleSheet(LABEL_STYLE)
        self._ctrl_layout.addWidget(label)
        spin = QDoubleSpinBox()
        spin.setRange(min_val, max_val)
        spin.setValue(default)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        self._ctrl_layout.addWidget(spin)
        return spin

    def _build_scheme_section(self):
        self._add_header("ŞEMALAR")
        self._conv_scheme_combo = QComboBox()
        for key, entry in SCHEME_REGISTRY_1D.items():
            self._conv_scheme_combo.addItem(entry["label"], key)
        self._ctrl_layout.addWidget(self._conv_scheme_combo)

        self._scheme_checks = {}
        self._scheme_checks_widget = QWidget()
        checks_layout = QVBoxLayout(self._scheme_checks_widget)
        checks_layout.setContentsMargins(0, 0, 0, 0)
        checks_layout.setSpacing(2)
        for key, entry in SCHEME_REGISTRY_1D.items():
            checkbox = QCheckBox(entry["label"])
            checkbox.setStyleSheet(f"color: {COLORS['text']}; font-size: 10px;")
            if key in ("Upwind", "Lax-Wendroff", "MacCormack", "TVD-Minmod"):
                checkbox.setChecked(True)
            checks_layout.addWidget(checkbox)
            self._scheme_checks[key] = checkbox
        self._ctrl_layout.addWidget(self._scheme_checks_widget)
        self._on_mode_changed()

    def _build_run_section(self):
        self._run_btn = QPushButton("Çalıştır")
        self._run_btn.setStyleSheet(
            "QPushButton { background: #ffffff; color: #111111; border-radius: 4px; "
            "padding: 8px 16px; font-weight: bold; font-size: 12px; }"
            "QPushButton:hover { background: #e0e0e0; }"
            "QPushButton:disabled { background: #444444; color: #888888; }"
        )
        self._run_btn.clicked.connect(self._run_analysis)
        self._ctrl_layout.addWidget(self._run_btn)

        self._export_btn = QPushButton("JSON Rapor")
        self._export_btn.setEnabled(False)
        self._export_btn.setStyleSheet(
            "QPushButton { background: #222222; color: #cccccc; border: 1px solid #2a2a2a; border-radius: 4px; "
            "padding: 7px 14px; font-weight: bold; font-size: 11px; }"
            "QPushButton:hover { border-color: #555555; }"
            "QPushButton:disabled { color: #555555; }"
        )
        self._export_btn.clicked.connect(self._export_report)
        self._ctrl_layout.addWidget(self._export_btn)

        self._status_label = QLabel("")
        self._status_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 10px;")
        self._ctrl_layout.addWidget(self._status_label)

    def _on_mode_changed(self):
        mode = self._mode_combo.currentIndex()
        self._conv_scheme_combo.setVisible(mode in (0, 3))
        self._scheme_checks_widget.setVisible(mode in (1, 2))
        self._refinements.setVisible(mode == 0)

    def _build_plots(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(4, 4, 4, 4)

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground(DARK_BG)
        layout.addWidget(self._glw, stretch=3)

        self._table = QTableWidget()
        self._table.setStyleSheet(
            f"QTableWidget {{ background: {COLORS['bg']}; color: {COLORS['text']}; gridline-color: {COLORS['border']}; }}"
            f"QHeaderView::section {{ background: {COLORS['bg_raised']}; color: {COLORS['text']}; "
            f"border: 1px solid {COLORS['border']}; padding: 4px; }}"
        )
        self._table.setMaximumHeight(220)
        layout.addWidget(self._table, stretch=1)
        return widget

    def _get_equation_and_funcs(self):
        eq_key = self._eq_combo.currentData()
        length = 2.0
        center = 1.0
        sigma = length / 10

        if eq_key == "LinearAdvection":
            equation = create_equation_1d(eq_key, {"cx": 1.0, "nu": 0.0})
            ic = lambda x: np.exp(-((x - center) ** 2) / (2 * sigma ** 2))
            exact = lambda x, t: np.exp(-((x - equation.cx * t - center) ** 2) / (2 * sigma ** 2))
        elif eq_key == "Diffusion":
            equation = create_equation_1d(eq_key, {"nu": 0.01})
            ic = lambda x: np.exp(-((x - center) ** 2) / (2 * sigma ** 2))
            exact = lambda x, t: equation.analytical_gaussian(x, t, center, sigma)
        elif eq_key == "AdvectionDiffusion":
            equation = create_equation_1d(eq_key, {"cx": 1.0, "nu": 0.01})
            ic = lambda x: np.exp(-((x - center) ** 2) / (2 * sigma ** 2))
            exact = lambda x, t: equation.analytical_gaussian(x, t, center, sigma)
        elif eq_key == "Burgers":
            equation = create_equation_1d(eq_key, {"nu": 0.01})
            ic = lambda x: np.exp(-((x - center) ** 2) / (2 * sigma ** 2))
            exact = None
        elif eq_key == "InviscidBurgers":
            equation = create_equation_1d(eq_key, {"epsilon": 0.001})
            ic = lambda x: np.exp(-((x - center) ** 2) / (2 * sigma ** 2))
            exact = None
        else:
            equation = create_equation_1d(eq_key, {})
            ic = lambda x: np.exp(-((x - center) ** 2) / (2 * sigma ** 2))
            exact = None

        return equation, ic, exact

    def _benchmark_factory_for_current_equation(self):
        eq_key = self._eq_combo.currentData()
        if eq_key == "Diffusion":
            return lambda nx=200, cfl=0.4: diffusion_gaussian(
                nx=nx,
                diffusion_number=min(cfl, 0.45),
                t_end=min(self._t_end.value(), 0.1),
            )
        return lambda nx=200, cfl=0.4: linear_advection_sine(
            nx=nx,
            cfl=cfl,
            t_end=self._t_end.value(),
        )

    def _selected_scheme_factories(self):
        selected = {key: checkbox for key, checkbox in self._scheme_checks.items() if checkbox.isChecked()}
        return {
            SCHEME_REGISTRY_1D[key]["label"]: (lambda k=key: create_scheme_1d(k))
            for key in selected
        }

    def _run_analysis(self):
        if self._worker is not None and self._worker.isRunning():
            return

        self._run_btn.setEnabled(False)
        self._export_btn.setEnabled(False)
        self._last_report = None
        self._status_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 10px;")
        self._status_label.setText("Çalışıyor...")

        mode = self._mode_combo.currentIndex()
        if mode == 0:
            self._run_convergence()
        elif mode == 1:
            self._run_comparison()
        elif mode == 2:
            self._run_fingerprint()
        else:
            self._run_stability_atlas()

    def _run_convergence(self):
        equation, ic, exact = self._get_equation_and_funcs()
        if exact is None:
            self._status_label.setText("Bu denklem için analitik çözüm yok")
            self._run_btn.setEnabled(True)
            return

        scheme_key = self._conv_scheme_combo.currentData()
        self._worker = ConvergenceWorker(
            equation=equation,
            scheme_factory=lambda: create_scheme_1d(scheme_key),
            bc_factory=Periodic,
            ic_func=ic,
            exact_func=exact,
            x_start=0.0,
            x_end=2.0,
            t_end=self._t_end.value(),
            base_nx=self._base_nx.value(),
            refinements=self._refinements.value(),
            cfl=self._cfl.value(),
        )
        self._worker.finished.connect(self._on_convergence_done)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_convergence_done(self, result: ConvergenceResult):
        self._run_btn.setEnabled(True)
        self._status_label.setText("Tamamlandı")

        self._glw.clear()
        plot = self._glw.addPlot(row=0, col=0)
        _style_plot(plot)
        plot.setLabel("bottom", "dx", color=AXIS_COLOR, size="10pt")
        plot.setLabel("left", "Hata", color=AXIS_COLOR, size="10pt")
        plot.setTitle("Yakınsama Analizi", color="#cccccc", size="12pt")
        plot.setLogMode(x=True, y=True)

        for i, (norm_name, errors) in enumerate(result.errors.items()):
            color = PLOT_COLORS[i % len(PLOT_COLORS)]
            plot.plot(
                result.dx_values,
                errors,
                pen=pg.mkPen(color, width=2),
                symbol="o",
                symbolSize=6,
                symbolBrush=color,
                name=norm_name,
            )

        dx_arr = np.array(result.dx_values)
        ref1 = result.errors["L2"][0] * (dx_arr / dx_arr[0])
        ref2 = result.errors["L2"][0] * (dx_arr / dx_arr[0]) ** 2
        plot.plot(dx_arr, ref1, pen=pg.mkPen("#555555", width=1, style=pg.QtCore.Qt.PenStyle.DashLine), name="O(dx)")
        plot.plot(dx_arr, ref2, pen=pg.mkPen("#555555", width=1, style=pg.QtCore.Qt.PenStyle.DotLine), name="O(dx²)")
        plot.addLegend(offset=(10, 10), labelTextColor="#888888")

        headers = ["nx", "dx", "L1", "L2", "L∞", "L2 Mertebe", "Süre (ms)"]
        self._set_table(headers, len(result.resolutions))
        for row, nx in enumerate(result.resolutions):
            self._table.setItem(row, 0, QTableWidgetItem(str(nx)))
            self._table.setItem(row, 1, QTableWidgetItem(f"{result.dx_values[row]:.6f}"))
            self._table.setItem(row, 2, QTableWidgetItem(f"{result.errors['L1'][row]:.2e}"))
            self._table.setItem(row, 3, QTableWidgetItem(f"{result.errors['L2'][row]:.2e}"))
            self._table.setItem(row, 4, QTableWidgetItem(f"{result.errors['Linf'][row]:.2e}"))
            self._table.setItem(row, 5, QTableWidgetItem(f"{result.orders['L2'][row - 1]:.2f}" if row > 0 else "-"))
            self._table.setItem(row, 6, QTableWidgetItem(f"{result.elapsed[row] * 1000:.1f}"))

    def _run_comparison(self):
        equation, ic, exact = self._get_equation_and_funcs()
        scheme_factories = self._selected_scheme_factories()
        if not scheme_factories:
            self._status_label.setText("En az bir şema seçin")
            self._run_btn.setEnabled(True)
            return

        nx = self._base_nx.value()
        t_end = self._t_end.value()
        dx = 2.0 / nx
        dt = self._cfl.value() * dx
        nt = max(1, int(t_end / dt))

        self._worker = ComparisonWorker(
            equation=equation,
            scheme_factories=scheme_factories,
            bc_factory=Periodic,
            ic_func=ic,
            exact_func=exact,
            params={
                "x_start": 0.0,
                "x_end": 2.0,
                "t_end": t_end,
                "nx": nx,
                "nt": nt,
                "periodic": True,
            },
        )
        self._worker.finished.connect(self._on_comparison_done)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_comparison_done(self, x, u_exact, results):
        self._run_btn.setEnabled(True)
        self._status_label.setText("Tamamlandı")

        self._glw.clear()
        plot = self._glw.addPlot(row=0, col=0)
        _style_plot(plot)
        plot.setLabel("bottom", "x", color=AXIS_COLOR, size="10pt")
        plot.setLabel("left", "u", color=AXIS_COLOR, size="10pt")
        plot.setTitle("Şema Karşılaştırma", color="#cccccc", size="12pt")

        if u_exact is not None:
            plot.plot(x, u_exact, pen=pg.mkPen("#ffffff", width=2, style=pg.QtCore.Qt.PenStyle.DashLine), name="Analitik")

        for i, result in enumerate(results):
            color = PLOT_COLORS[i % len(PLOT_COLORS)]
            plot.plot(x, result.u_final, pen=pg.mkPen(color, width=1.5), name=result.name)
        plot.addLegend(offset=(10, 10), labelTextColor="#888888")

        headers = ["Şema", "L1", "L2", "L∞", "Süre (ms)", "Max"]
        self._set_table(headers, len(results))
        for row, result in enumerate(results):
            self._table.setItem(row, 0, QTableWidgetItem(result.name))
            if result.errors:
                self._table.setItem(row, 1, QTableWidgetItem(f"{result.errors['L1']:.2e}"))
                self._table.setItem(row, 2, QTableWidgetItem(f"{result.errors['L2']:.2e}"))
                self._table.setItem(row, 3, QTableWidgetItem(f"{result.errors['Linf']:.2e}"))
            else:
                for col in (1, 2, 3):
                    self._table.setItem(row, col, QTableWidgetItem("-"))
            self._table.setItem(row, 4, QTableWidgetItem(f"{result.elapsed * 1000:.1f}"))
            self._table.setItem(row, 5, QTableWidgetItem(f"{result.max_val:.4f}"))

    def _run_fingerprint(self):
        scheme_factories = self._selected_scheme_factories()
        if not scheme_factories:
            self._status_label.setText("En az bir şema seçin")
            self._run_btn.setEnabled(True)
            return

        benchmark = self._benchmark_factory_for_current_equation()(nx=self._base_nx.value(), cfl=min(self._cfl.value(), 0.95))
        self._worker = FingerprintWorker(benchmark, scheme_factories)
        self._worker.finished.connect(lambda results, b=benchmark: self._on_fingerprint_done(results, b))
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_fingerprint_done(self, results, benchmark):
        self._run_btn.setEnabled(True)
        self._status_label.setText("Tamamlandı")

        self._glw.clear()
        plot = self._glw.addPlot(row=0, col=0)
        _style_plot(plot)
        plot.setLabel("bottom", "Şema", color=AXIS_COLOR, size="10pt")
        plot.setLabel("left", "L2 Hata", color=AXIS_COLOR, size="10pt")
        plot.setTitle("Scheme Fingerprint", color="#cccccc", size="12pt")

        xs = np.arange(len(results), dtype=float)
        heights = np.array([item.errors["L2"] if item.errors else item.energy_change for item in results], dtype=float)
        plot.addItem(pg.BarGraphItem(x=xs, height=heights, width=0.55, brush="#42a5f5"))
        plot.getAxis("bottom").setTicks([[(float(i), item.name) for i, item in enumerate(results)]])

        headers = ["Şema", "L2", "Kütle Δ", "Enerji Δ", "TV Δ", "Overshoot", "Süre (ms)"]
        self._set_table(headers, len(results))
        for row, item in enumerate(results):
            tv_delta = item.total_variation_final - item.total_variation_initial
            self._table.setItem(row, 0, QTableWidgetItem(item.name))
            self._table.setItem(row, 1, QTableWidgetItem(f"{item.errors['L2']:.2e}" if item.errors else "-"))
            self._table.setItem(row, 2, QTableWidgetItem(f"{item.mass_change:.2e}"))
            self._table.setItem(row, 3, QTableWidgetItem(f"{item.energy_change:.2e}"))
            self._table.setItem(row, 4, QTableWidgetItem(f"{tv_delta:.2e}"))
            self._table.setItem(row, 5, QTableWidgetItem(f"{item.overshoot:.2e}"))
            self._table.setItem(row, 6, QTableWidgetItem(f"{item.elapsed * 1000:.1f}"))

        self._last_report = ExperimentReport(
            title="Scheme Fingerprint",
            benchmark=benchmark.name,
            metadata={"nx": benchmark.grid.nx, "nt": benchmark.grid.nt, "t_end": benchmark.grid.t_end},
            fingerprints=[item.as_dict() for item in results],
            stability_samples=[],
        )
        self._export_btn.setEnabled(True)

    def _run_stability_atlas(self):
        scheme_key = self._conv_scheme_combo.currentData()
        max_cfl = self._cfl.value()
        cfl_values = [max_cfl] if max_cfl <= 0.2 else [float(value) for value in np.linspace(0.2, max_cfl, 6)]
        self._worker = StabilityWorker(
            self._benchmark_factory_for_current_equation(),
            lambda: create_scheme_1d(scheme_key),
            cfl_values,
            self._base_nx.value(),
        )
        self._worker.finished.connect(lambda samples, key=scheme_key: self._on_stability_done(samples, key))
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_stability_done(self, samples, scheme_key):
        self._run_btn.setEnabled(True)
        self._status_label.setText("Tamamlandı")

        self._glw.clear()
        plot = self._glw.addPlot(row=0, col=0)
        _style_plot(plot)
        plot.setLabel("bottom", "CFL", color=AXIS_COLOR, size="10pt")
        plot.setLabel("left", "Büyüme", color=AXIS_COLOR, size="10pt")
        plot.setTitle("Stability Atlas", color="#cccccc", size="12pt")

        x = np.array([sample.cfl for sample in samples], dtype=float)
        y = np.array([sample.growth_factor for sample in samples], dtype=float)
        plot.plot(x, y, pen=pg.mkPen("#42a5f5", width=2), symbol="o", symbolBrush="#42a5f5", symbolSize=7)

        headers = ["CFL", "nt", "dt", "Durum", "Büyüme", "L∞"]
        self._set_table(headers, len(samples))
        for row, sample in enumerate(samples):
            self._table.setItem(row, 0, QTableWidgetItem(f"{sample.cfl:.3f}"))
            self._table.setItem(row, 1, QTableWidgetItem(str(sample.nt)))
            self._table.setItem(row, 2, QTableWidgetItem(f"{sample.dt:.3e}"))
            self._table.setItem(row, 3, QTableWidgetItem(sample.status))
            self._table.setItem(row, 4, QTableWidgetItem(f"{sample.growth_factor:.3f}"))
            self._table.setItem(row, 5, QTableWidgetItem(f"{sample.errors['Linf']:.2e}" if sample.errors else "-"))

        self._last_report = ExperimentReport(
            title="Stability Atlas",
            benchmark=self._eq_combo.currentData() or "LinearAdvection",
            metadata={"scheme": SCHEME_REGISTRY_1D[scheme_key]["label"], "nx": self._base_nx.value()},
            fingerprints=[],
            stability_samples=[sample.as_dict() for sample in samples],
        )
        self._export_btn.setEnabled(True)

    def _set_table(self, headers, rows):
        self._table.clear()
        self._table.setColumnCount(len(headers))
        self._table.setHorizontalHeaderLabels(headers)
        self._table.setRowCount(rows)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

    def _export_report(self):
        if self._last_report is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "JSON Rapor", "analysis_report.json", "JSON (*.json)")
        if path:
            export_report_json(path, self._last_report)
            self._status_label.setText("Rapor kaydedildi")

    def _on_error(self, msg):
        self._run_btn.setEnabled(True)
        self._status_label.setText(f"Hata: {msg}")
        self._status_label.setStyleSheet(f"color: {COLORS['error']}; font-size: 10px;")
