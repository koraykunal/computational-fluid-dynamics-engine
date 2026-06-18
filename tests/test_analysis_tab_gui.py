import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from gui.panels.analysis_tab import AnalysisTab


def test_analysis_tab_exposes_short_term_modes():
    app = QApplication.instance() or QApplication([])
    tab = AnalysisTab()

    labels = [tab._mode_combo.itemText(i) for i in range(tab._mode_combo.count())]

    assert app is not None
    assert labels == [
        "Yakınsama Analizi",
        "Şema Karşılaştırma",
        "Scheme Fingerprint",
        "Stability Atlas",
    ]
    assert tab._export_btn.isEnabled() is False
