from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QDoubleSpinBox, QSpinBox, QScrollArea, QFrame, QLineEdit,
    QPushButton, QButtonGroup,
)
import numpy as np
import pyqtgraph as pg

from gui.initial_conditions import IC_REGISTRY, IC_REGISTRY_2D, create_initial_condition, create_initial_condition_2d
from gui.theme import COLORS, BTN_TOGGLE, BTN_TOGGLE_SM, SECTION_HEADER, LABEL_STYLE
from equations.registry import EQUATION_REGISTRY_1D, EQUATION_REGISTRY_2D


class ControlPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(260)
        self.setStyleSheet(f"QWidget {{ background: {COLORS['bg_raised']}; }}")

        self._ndim = 1

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        container = QWidget()
        self._layout = QVBoxLayout(container)
        self._layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._layout.setSpacing(3)
        self._layout.setContentsMargins(10, 8, 10, 8)

        self._build_equation_section()
        self._build_parameter_section()
        self._build_ic_section()
        self._build_bc_section()
        self._build_stability_section()

        self._on_equation_changed()

        self._layout.addStretch()
        scroll.setWidget(container)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    @property
    def ndim(self) -> int:
        return self._ndim

    def set_dimension(self, ndim: int):
        self._ndim = ndim
        self._on_dimension_changed()

    def _add_section_header(self, text: str):
        label = QLabel(text)
        label.setStyleSheet(SECTION_HEADER)
        self._layout.addWidget(label)
        return label

    def _build_equation_section(self):
        self._add_section_header("DENKLEM")
        self._equation_combo = QComboBox()
        self._populate_equation_combo()
        self._equation_combo.currentIndexChanged.connect(self._on_equation_changed)
        self._layout.addWidget(self._equation_combo)

        self._formula_label = QLabel()
        self._formula_label.setStyleSheet(f"color: {COLORS['text_dim']}; font-size: 10px; padding: 2px;")
        self._layout.addWidget(self._formula_label)

        self._eq_param_widgets = []
        self._eq_param_spins = {}
        self._eq_params_container = QWidget()
        self._eq_params_layout = QVBoxLayout(self._eq_params_container)
        self._eq_params_layout.setContentsMargins(0, 0, 0, 0)
        self._eq_params_layout.setSpacing(3)
        self._layout.addWidget(self._eq_params_container)

    def _populate_equation_combo(self):
        self._equation_combo.blockSignals(True)
        self._equation_combo.clear()
        registry = EQUATION_REGISTRY_2D if self._ndim == 2 else EQUATION_REGISTRY_1D
        for key, entry in registry.items():
            self._equation_combo.addItem(entry["label"], key)
        self._equation_combo.blockSignals(False)

    def _current_equation_key(self) -> str:
        return self._equation_combo.currentData() or "Burgers"

    def _current_registry(self) -> dict:
        return EQUATION_REGISTRY_2D if self._ndim == 2 else EQUATION_REGISTRY_1D

    def _on_equation_changed(self):
        key = self._current_equation_key()
        registry = self._current_registry()
        if key not in registry:
            return
        entry = registry[key]

        formula_key = "formula_2d" if self._ndim == 2 else "formula_1d"
        self._formula_label.setText(entry.get(formula_key, ""))

        self._rebuild_equation_params(entry["params_schema"])
        self._update_stability()

    def _rebuild_equation_params(self, schema: list):
        for w in self._eq_param_widgets:
            self._eq_params_layout.removeWidget(w)
            w.deleteLater()
        self._eq_param_widgets.clear()
        self._eq_param_spins.clear()

        for param in schema:
            label = QLabel(param["label"])
            label.setStyleSheet(LABEL_STYLE)
            self._eq_params_layout.addWidget(label)
            self._eq_param_widgets.append(label)

            spin = QDoubleSpinBox()
            spin.setRange(param["min"], param["max"])
            spin.setValue(param["default"])
            spin.setDecimals(param["decimals"])
            spin.setSingleStep(param.get("step", 10 ** (-param["decimals"])))
            spin.valueChanged.connect(self._update_stability)
            self._eq_params_layout.addWidget(spin)
            self._eq_param_widgets.append(spin)
            self._eq_param_spins[param["name"]] = spin

    def _build_parameter_section(self):
        self._add_section_header("GRID PARAMETRELERİ")

        self._nx_spin = self._add_int_spin("nx", 20, 1000, 200, 50)

        self._ny_label = QLabel("ny")
        self._ny_label.setStyleSheet(LABEL_STYLE)
        self._layout.addWidget(self._ny_label)
        self._ny_spin = QSpinBox()
        self._ny_spin.setRange(20, 500)
        self._ny_spin.setValue(100)
        self._ny_spin.setSingleStep(50)
        self._layout.addWidget(self._ny_spin)

        self._nt_spin = self._add_int_spin("nt", 100, 100000, 5000, 1000)
        self._L_spin = self._add_double_spin("Lx", 0.1, 100.0, 2.0, 2, 0.5)

        self._Ly_label = QLabel("Ly")
        self._Ly_label.setStyleSheet(LABEL_STYLE)
        self._layout.addWidget(self._Ly_label)
        self._Ly_spin = QDoubleSpinBox()
        self._Ly_spin.setRange(0.1, 100.0)
        self._Ly_spin.setValue(2.0)
        self._Ly_spin.setDecimals(2)
        self._Ly_spin.setSingleStep(0.5)
        self._layout.addWidget(self._Ly_spin)

        self._t_end_spin = self._add_double_spin("t_end", 0.01, 100.0, 2.0, 2, 0.5)

        for spin in [self._nx_spin, self._ny_spin, self._nt_spin, self._L_spin, self._Ly_spin, self._t_end_spin]:
            spin.valueChanged.connect(self._update_stability)

    def _build_ic_section(self):
        self._add_section_header("BAŞLANGIÇ KOŞULU")

        self._ic_1d_widget = QWidget()
        ic_1d_layout = QHBoxLayout(self._ic_1d_widget)
        ic_1d_layout.setContentsMargins(0, 0, 0, 0)
        ic_1d_layout.setSpacing(3)
        self._ic_group = QButtonGroup(self)
        self._ic_buttons = {}
        for key, label in IC_REGISTRY.items():
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setStyleSheet(BTN_TOGGLE_SM)
            self._ic_group.addButton(btn)
            self._ic_buttons[key] = btn
            ic_1d_layout.addWidget(btn)
        self._ic_buttons["sine"].setChecked(True)
        self._layout.addWidget(self._ic_1d_widget)

        self._ic_2d_widget = QWidget()
        ic_2d_layout = QHBoxLayout(self._ic_2d_widget)
        ic_2d_layout.setContentsMargins(0, 0, 0, 0)
        ic_2d_layout.setSpacing(3)
        self._ic_2d_group = QButtonGroup(self)
        self._ic_2d_buttons = {}
        for key, label in IC_REGISTRY_2D.items():
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setStyleSheet(BTN_TOGGLE_SM)
            self._ic_2d_group.addButton(btn)
            self._ic_2d_buttons[key] = btn
            ic_2d_layout.addWidget(btn)
        self._ic_2d_buttons["gaussian"].setChecked(True)
        self._layout.addWidget(self._ic_2d_widget)

        self._custom_ic_input = QLineEdit()
        self._custom_ic_input.setPlaceholderText("exp(-40*(x-1)**2)")
        self._custom_ic_input.setVisible(False)
        self._layout.addWidget(self._custom_ic_input)

        self._ic_preview_widget = pg.PlotWidget()
        self._ic_preview_widget.setFixedHeight(55)
        self._ic_preview_widget.setBackground(COLORS["bg"])
        self._ic_preview_widget.hideButtons()
        self._ic_preview_widget.setMenuEnabled(False)
        self._ic_preview_widget.getAxis("bottom").setStyle(showValues=False, tickLength=0)
        self._ic_preview_widget.getAxis("left").setStyle(showValues=False, tickLength=0)
        for axis_name in ("bottom", "left", "top", "right"):
            self._ic_preview_widget.getAxis(axis_name).setPen(pg.mkPen(COLORS["border"]))
        self._ic_preview_curve = None
        self._ic_preview_img = None
        self._layout.addWidget(self._ic_preview_widget)

        for btn in self._ic_buttons.values():
            btn.toggled.connect(self._on_ic_changed)
        for btn in self._ic_2d_buttons.values():
            btn.toggled.connect(self._on_ic_changed)
        self._custom_ic_input.textChanged.connect(self._update_ic_preview)

        self._update_ic_preview()

    def _build_bc_section(self):
        self._bc_header = self._add_section_header("SINIR KOŞULU")

        self._bc_1d_widget = QWidget()
        bc_1d_layout = QVBoxLayout(self._bc_1d_widget)
        bc_1d_layout.setContentsMargins(0, 0, 0, 0)
        bc_1d_layout.setSpacing(2)
        self._bc_combo = QComboBox()
        self._bc_combo.addItems(["Periodic", "Dirichlet", "Neumann", "DirichletNeumann"])
        bc_1d_layout.addWidget(self._bc_combo)

        self._bc_left_spin = self._create_double_spin(-10.0, 10.0, 0.0, 2)
        self._bc_right_spin = self._create_double_spin(-10.0, 10.0, 0.0, 2)
        self._bc_inlet_spin = self._create_double_spin(-10.0, 10.0, 1.0, 2)

        self._bc_left_label = QLabel("Sol:")
        self._bc_left_label.setStyleSheet(LABEL_STYLE)
        self._bc_right_label = QLabel("Sağ:")
        self._bc_right_label.setStyleSheet(LABEL_STYLE)
        self._bc_inlet_label = QLabel("Inlet hızı:")
        self._bc_inlet_label.setStyleSheet(LABEL_STYLE)

        bc_1d_layout.addWidget(self._bc_left_label)
        bc_1d_layout.addWidget(self._bc_left_spin)
        bc_1d_layout.addWidget(self._bc_right_label)
        bc_1d_layout.addWidget(self._bc_right_spin)
        bc_1d_layout.addWidget(self._bc_inlet_label)
        bc_1d_layout.addWidget(self._bc_inlet_spin)
        self._layout.addWidget(self._bc_1d_widget)

        self._bc_combo.currentTextChanged.connect(self._on_bc_changed)
        self._bc_combo.currentTextChanged.connect(lambda: self._update_stability())
        self._on_bc_changed(self._bc_combo.currentText())

        self._bc_2d_widget = QWidget()
        bc_2d_layout = QVBoxLayout(self._bc_2d_widget)
        bc_2d_layout.setContentsMargins(0, 0, 0, 0)
        bc_2d_layout.setSpacing(2)

        bc_types = ["Periodic", "Dirichlet", "Neumann", "MovingWall"]
        self._bc_2d_combos = {}
        self._bc_2d_value_spins = {}
        for edge, default in [("Sol", "Periodic"), ("Sağ", "Periodic"), ("Alt", "Periodic"), ("Üst", "Periodic")]:
            edge_key = {"Sol": "left", "Sağ": "right", "Alt": "bottom", "Üst": "top"}[edge]
            lbl = QLabel(f"{edge}:")
            lbl.setStyleSheet(LABEL_STYLE)
            bc_2d_layout.addWidget(lbl)
            combo = QComboBox()
            combo.addItems(bc_types)
            combo.setCurrentText(default)
            bc_2d_layout.addWidget(combo)
            self._bc_2d_combos[edge_key] = combo

            val_spin = self._create_double_spin(-10.0, 10.0, 0.0, 2)
            val_spin.setVisible(False)
            bc_2d_layout.addWidget(val_spin)
            self._bc_2d_value_spins[edge_key] = val_spin

            combo.currentTextChanged.connect(lambda text, k=edge_key: self._on_bc_2d_changed(k, text))

        self._layout.addWidget(self._bc_2d_widget)

    def _build_stability_section(self):
        self._add_section_header("STABİLİTE")
        self._stability_frame = QFrame()
        self._stability_frame.setStyleSheet(
            f"background: {COLORS['bg_input']}; border: 1px solid {COLORS['border']};"
            "border-radius: 4px; padding: 6px;"
        )
        stability_layout = QVBoxLayout(self._stability_frame)
        stability_layout.setSpacing(2)
        self._cfl_label = QLabel()
        self._cfl_y_label = QLabel()
        self._diff_label = QLabel()
        self._diff_y_label = QLabel()
        self._status_label = QLabel()
        for lbl in [self._cfl_label, self._cfl_y_label, self._diff_label, self._diff_y_label]:
            lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 10px;")
        self._status_label.setStyleSheet("font-size: 11px; font-weight: bold;")
        stability_layout.addWidget(self._cfl_label)
        stability_layout.addWidget(self._cfl_y_label)
        stability_layout.addWidget(self._diff_label)
        stability_layout.addWidget(self._diff_y_label)
        stability_layout.addWidget(self._status_label)
        self._layout.addWidget(self._stability_frame)

    def _add_double_spin(self, label_text, min_val, max_val, default, decimals, step=None):
        label = QLabel(label_text)
        label.setStyleSheet(LABEL_STYLE)
        self._layout.addWidget(label)
        spin = QDoubleSpinBox()
        spin.setRange(min_val, max_val)
        spin.setValue(default)
        spin.setDecimals(decimals)
        spin.setSingleStep(step if step is not None else 10 ** (-decimals))
        self._layout.addWidget(spin)
        return spin

    def _add_int_spin(self, label_text, min_val, max_val, default, step=10):
        label = QLabel(label_text)
        label.setStyleSheet(LABEL_STYLE)
        self._layout.addWidget(label)
        spin = QSpinBox()
        spin.setRange(min_val, max_val)
        spin.setValue(default)
        spin.setSingleStep(step)
        self._layout.addWidget(spin)
        return spin

    def _create_double_spin(self, min_val, max_val, default, decimals):
        spin = QDoubleSpinBox()
        spin.setRange(min_val, max_val)
        spin.setValue(default)
        spin.setDecimals(decimals)
        return spin

    def _on_dimension_changed(self):
        is_2d = self.ndim == 2
        self._ny_label.setVisible(is_2d)
        self._ny_spin.setVisible(is_2d)
        self._Ly_label.setVisible(is_2d)
        self._Ly_spin.setVisible(is_2d)
        self._ic_1d_widget.setVisible(not is_2d)
        self._ic_2d_widget.setVisible(is_2d)
        self._bc_1d_widget.setVisible(not is_2d)
        self._bc_2d_widget.setVisible(is_2d)
        self._cfl_y_label.setVisible(is_2d)
        self._diff_y_label.setVisible(is_2d)
        self._populate_equation_combo()
        self._on_equation_changed()
        self._update_stability()
        self._update_ic_preview()

    def _on_ic_changed(self):
        selected = self.get_ic_name()
        self._custom_ic_input.setVisible(selected == "custom")
        self._update_ic_preview()

    def _on_bc_changed(self, bc_name):
        is_dirichlet = bc_name == "Dirichlet"
        is_dn = bc_name == "DirichletNeumann"
        self._bc_left_label.setVisible(is_dirichlet)
        self._bc_left_spin.setVisible(is_dirichlet)
        self._bc_right_label.setVisible(is_dirichlet)
        self._bc_right_spin.setVisible(is_dirichlet)
        self._bc_inlet_label.setVisible(is_dn)
        self._bc_inlet_spin.setVisible(is_dn)

    def _on_bc_2d_changed(self, edge_key, text):
        needs_value = text in ("Dirichlet", "MovingWall")
        self._bc_2d_value_spins[edge_key].setVisible(needs_value)

    def _is_periodic(self) -> bool:
        if self.ndim == 2:
            return self._bc_2d_combos["left"].currentText() == "Periodic"
        return self._bc_combo.currentText() == "Periodic"

    def _is_periodic_y(self) -> bool:
        if self.ndim == 2:
            return self._bc_2d_combos["bottom"].currentText() == "Periodic"
        return False

    def _update_stability(self):
        nx = self._nx_spin.value()
        nt = self._nt_spin.value()
        L = self._L_spin.value()
        t_end = self._t_end_spin.value()

        nu_spin = self._eq_param_spins.get("nu", None)
        eps_spin = self._eq_param_spins.get("epsilon", None)
        nu_val = nu_spin.value() if nu_spin else (eps_spin.value() if eps_spin else 0.0)

        cx_spin = self._eq_param_spins.get("cx", None)
        U = abs(cx_spin.value()) if cx_spin else 1.0
        re_spin = self._eq_param_spins.get("reynolds", None)
        lid_spin = self._eq_param_spins.get("lid_velocity", None)
        length_spin = self._eq_param_spins.get("length", None)
        if re_spin is not None:
            U = abs(lid_spin.value()) if lid_spin else U
            L_ref = length_spin.value() if length_spin else L
            nu_val = U * L_ref / re_spin.value()
        if U < 0.01:
            U = 1.0

        dx = L / nx if self._is_periodic() else L / max(nx - 1, 1)
        dt = t_end / nt
        cfl_x = U * dt / dx
        diff_x = nu_val * dt / dx ** 2 if nu_val > 0 else 0.0

        if self.ndim == 2:
            ny = self._ny_spin.value()
            Ly = self._Ly_spin.value()
            dy = Ly / ny if self._is_periodic_y() else Ly / max(ny - 1, 1)
            cy_spin = self._eq_param_spins.get("cy", None)
            Uy = abs(cy_spin.value()) if cy_spin else U
            if Uy < 0.01:
                Uy = U
            cfl_y = Uy * dt / dy
            diff_y = nu_val * dt / dy ** 2 if nu_val > 0 else 0.0

            cfl_ok = cfl_x < 1.0 and cfl_y < 1.0
            diff_ok = (diff_x + diff_y) < 0.5 if nu_val > 0 else True

            self._cfl_label.setText(self._stability_text(f"CFL_x = {cfl_x:.4f}", cfl_x < 1.0))
            self._cfl_y_label.setText(self._stability_text(f"CFL_y = {cfl_y:.4f}", cfl_y < 1.0))
            self._diff_label.setText(self._stability_text(f"Diff_x = {diff_x:.4f}", diff_x < 0.5))
            self._diff_y_label.setText(self._stability_text(f"Diff_y = {diff_y:.4f}", diff_y < 0.5))
        else:
            cfl_ok = cfl_x < 1.0
            diff_ok = diff_x < 0.5 if nu_val > 0 else True

            self._cfl_label.setText(self._stability_text(f"CFL = {cfl_x:.4f}", cfl_ok))
            self._diff_label.setText(self._stability_text(f"Diff# = {diff_x:.4f}", diff_ok))

        self._cfl_label.setTextFormat(Qt.TextFormat.RichText)
        self._cfl_y_label.setTextFormat(Qt.TextFormat.RichText)
        self._diff_label.setTextFormat(Qt.TextFormat.RichText)
        self._diff_y_label.setTextFormat(Qt.TextFormat.RichText)

        all_ok = cfl_ok and diff_ok
        if all_ok:
            self._status_label.setText("Stabil")
            self._status_label.setStyleSheet(f"color: {COLORS['success']}; font-size: 11px; font-weight: bold;")
        else:
            self._status_label.setText("Dikkat: İnstabil!")
            self._status_label.setStyleSheet(f"color: {COLORS['error']}; font-size: 11px; font-weight: bold;")

    @staticmethod
    def _stability_text(text, ok):
        icon = "\u2713" if ok else "\u2717"
        color = COLORS["success"] if ok else COLORS["error"]
        return f"{text} <span style='color:{color}'>{icon}</span>"

    def _update_ic_preview(self):
        pw = self._ic_preview_widget

        if self._ic_preview_curve is not None:
            pw.removeItem(self._ic_preview_curve)
            self._ic_preview_curve = None
        if self._ic_preview_img is not None:
            pw.removeItem(self._ic_preview_img)
            self._ic_preview_img = None

        try:
            L = self._L_spin.value()
            ic_name = self.get_ic_name()
            params = self.get_ic_params()

            if self.ndim == 2:
                Ly = self._Ly_spin.value()
                x = np.linspace(0, L, 50)
                y = np.linspace(0, Ly, 50)
                X, Y = np.meshgrid(x, y)
                u = create_initial_condition_2d(ic_name, X, Y, params)
                self._ic_preview_img = pg.ImageItem(u.astype(np.float32))
                sx = L / max(u.shape[1] - 1, 1)
                sy = Ly / max(u.shape[0] - 1, 1)
                self._ic_preview_img.setTransform(
                    pg.QtGui.QTransform().scale(sx, sy)
                )
                pw.addItem(self._ic_preview_img)
                pw.setXRange(0, L)
                pw.setYRange(0, Ly)
            else:
                x = np.linspace(0, L, 200)
                u = create_initial_condition(ic_name, x, params)
                self._ic_preview_curve = pw.plot(
                    x, u, pen=pg.mkPen("#cccccc", width=1.5)
                )

            self._custom_ic_input.setToolTip("")
            self._custom_ic_input.setStyleSheet("")
        except Exception as e:
            self._custom_ic_input.setToolTip(str(e))
            self._custom_ic_input.setStyleSheet(
                f"border: 1px solid {COLORS['error']};"
            )

    def get_ic_name(self) -> str:
        if self.ndim == 2:
            for key, btn in self._ic_2d_buttons.items():
                if btn.isChecked():
                    return key
            return "gaussian"
        for key, btn in self._ic_buttons.items():
            if btn.isChecked():
                return key
        return "sine"

    def get_ic_params(self) -> dict:
        params = {"amplitude": 1.0}
        if self.get_ic_name() == "custom":
            params["expression"] = self._custom_ic_input.text()
        return params

    def get_bc_params(self) -> dict:
        bc_name = self._bc_combo.currentText()
        if bc_name == "Dirichlet":
            return {"left": self._bc_left_spin.value(), "right": self._bc_right_spin.value()}
        elif bc_name == "DirichletNeumann":
            return {"inlet_velocity": self._bc_inlet_spin.value()}
        return {}

    def get_bc_name(self) -> str:
        return self._bc_combo.currentText()

    def _get_bc_2d(self) -> dict:
        return {k: combo.currentText() for k, combo in self._bc_2d_combos.items()}

    def _get_bc_2d_params(self) -> dict:
        params = {}
        for edge_key, combo in self._bc_2d_combos.items():
            bc_type = combo.currentText()
            if bc_type == "Dirichlet":
                params[edge_key] = {"value": self._bc_2d_value_spins[edge_key].value()}
            elif bc_type == "MovingWall":
                params[edge_key] = {"velocity": self._bc_2d_value_spins[edge_key].value()}
        return params

    def get_config(self) -> dict:
        eq_params = {name: spin.value() for name, spin in self._eq_param_spins.items()}

        config = {
            "grid_params": {
                "x_start": 0.0,
                "x_end": self._L_spin.value(),
                "t_end": self._t_end_spin.value(),
                "nx": self._nx_spin.value(),
                "nt": self._nt_spin.value(),
            },
            "equation_name": self._current_equation_key(),
            "equation_params": eq_params,
            "bc_name": self.get_bc_name(),
            "bc_params": self.get_bc_params(),
            "ic_name": self.get_ic_name(),
            "ic_params": self.get_ic_params(),
        }
        if self.ndim == 2:
            config["grid_params"]["y_start"] = 0.0
            config["grid_params"]["y_end"] = self._Ly_spin.value()
            config["grid_params"]["ny"] = self._ny_spin.value()
            config["bc_2d"] = self._get_bc_2d()
            config["bc_2d_params"] = self._get_bc_2d_params()
        return config

    def load_config(self, config: dict):
        ndim = config.get("ndim", 1)
        self.set_dimension(ndim)

        eq_name = config.get("equation_name", "Burgers")
        for i in range(self._equation_combo.count()):
            if self._equation_combo.itemData(i) == eq_name:
                self._equation_combo.setCurrentIndex(i)
                break

        ep = config.get("equation_params", {})
        for param_name, value in ep.items():
            if param_name in self._eq_param_spins:
                self._eq_param_spins[param_name].setValue(value)

        gp = config.get("grid_params", {})
        if "nx" in gp:
            self._nx_spin.setValue(gp["nx"])
        if "ny" in gp:
            self._ny_spin.setValue(gp["ny"])
        if "nt" in gp:
            self._nt_spin.setValue(gp["nt"])
        if "x_end" in gp:
            self._L_spin.setValue(gp["x_end"])
        if "y_end" in gp:
            self._Ly_spin.setValue(gp["y_end"])
        if "t_end" in gp:
            self._t_end_spin.setValue(gp["t_end"])

        if ndim == 1:
            bc_name = config.get("bc_name", "Periodic")
            bc_idx = self._bc_combo.findText(bc_name)
            if bc_idx >= 0:
                self._bc_combo.setCurrentIndex(bc_idx)
            bc_params = config.get("bc_params", {})
            if "inlet_velocity" in bc_params:
                self._bc_inlet_spin.setValue(bc_params["inlet_velocity"])
            if "left" in bc_params:
                self._bc_left_spin.setValue(bc_params["left"])
            if "right" in bc_params:
                self._bc_right_spin.setValue(bc_params["right"])
        else:
            bc_2d = config.get("bc_2d", {})
            for edge_key, combo in self._bc_2d_combos.items():
                if edge_key in bc_2d:
                    idx = combo.findText(bc_2d[edge_key])
                    if idx >= 0:
                        combo.setCurrentIndex(idx)
            bc_2d_params = config.get("bc_2d_params", {})
            for edge_key, params in bc_2d_params.items():
                if edge_key in self._bc_2d_value_spins:
                    val = params.get("value", params.get("velocity", 0.0))
                    self._bc_2d_value_spins[edge_key].setValue(val)

        ic_name = config.get("ic_name", "sine" if ndim == 1 else "gaussian")
        if ndim == 1:
            for key, btn in self._ic_buttons.items():
                if key == ic_name:
                    btn.setChecked(True)
        else:
            for key, btn in self._ic_2d_buttons.items():
                if key == ic_name:
                    btn.setChecked(True)

        ic_params = config.get("ic_params", {})
        if ic_name == "custom" and "expression" in ic_params:
            self._custom_ic_input.setText(ic_params["expression"])
