import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from gui.panels.comparison_tab import ComparisonPanel, build_simulation_setup
from gui.presets import PRESETS


def test_comparison_panel_produces_full_1d_config():
    app = QApplication.instance() or QApplication([])
    panel = ComparisonPanel("Panel A")

    config = panel._get_full_config()
    ndim, sim_config, cached_dx, cached_dy, viz_mode, x, y = build_simulation_setup(config)

    assert app is not None
    assert config["scheme_name"] == "Upwind"
    assert ndim == 1
    assert sim_config.scheme_name == "Upwind"
    assert cached_dx > 0
    assert cached_dy is None
    assert viz_mode is None
    assert len(x) == config["grid_params"]["nx"]
    assert y is None


def test_comparison_panel_produces_full_2d_config():
    app = QApplication.instance() or QApplication([])
    panel = ComparisonPanel("Panel A")
    panel._dim_2d_btn.setChecked(True)

    config = panel._get_full_config()
    ndim, sim_config, cached_dx, cached_dy, viz_mode, x, y = build_simulation_setup(config)

    assert app is not None
    assert config["scheme_name"] == "Upwind"
    assert config["backend"] == "cpu"
    assert config["viz_mode"] == "contour"
    assert ndim == 2
    assert sim_config.scheme_name == "Upwind"
    assert cached_dx > 0
    assert cached_dy > 0
    assert viz_mode == "contour"
    assert len(x) == config["grid_params"]["nx"]
    assert len(y) == config["grid_params"]["ny"]


def test_lid_driven_cavity_burgers_preset_uses_reynolds_viscosity():
    preset = PRESETS["2D Lid Driven Cavity (Burgers) Re=100"]

    assert preset["equation_name"] == "Burgers"
    assert preset["equation_params"]["nu"] == 0.01
    assert preset["bc_2d"]["top"] == "MovingWall"
    assert preset["bc_2d_params"]["top"]["velocity"] == 1.0
