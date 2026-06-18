COLORS = {
    "bg": "#111111",
    "bg_raised": "#1a1a1a",
    "bg_input": "#222222",
    "text": "#e8e8e8",
    "text_secondary": "#999999",
    "text_dim": "#666666",
    "border": "#2a2a2a",
    "border_light": "#333333",
    "active": "#ffffff",
    "active_bg": "#333333",
    "success": "#8bc34a",
    "error": "#f44336",
}

BTN_TOGGLE = (
    "QPushButton:checked { background: #ffffff; color: #111111; border-radius: 3px; padding: 4px 10px; font-weight: bold; }"
    "QPushButton { background: #222222; color: #999999; border: 1px solid #2a2a2a; border-radius: 3px; padding: 4px 10px; }"
    "QPushButton:hover { border-color: #555555; }"
)

BTN_TOGGLE_SM = (
    "QPushButton:checked { background: #ffffff; color: #111111; border-radius: 3px; padding: 3px 8px; font-size: 10px; font-weight: bold; }"
    "QPushButton { background: #222222; color: #999999; border: 1px solid #2a2a2a; border-radius: 3px; padding: 3px 8px; font-size: 10px; }"
    "QPushButton:hover { border-color: #555555; }"
)

INPUT_STYLE = (
    f"background: {COLORS['bg_input']}; color: {COLORS['text']}; border: 1px solid {COLORS['border']};"
    "border-radius: 3px; padding: 3px;"
    f"selection-background-color: {COLORS['active_bg']};"
)

SECTION_HEADER = f"color: #cccccc; font-weight: bold; font-size: 11px; border-bottom: 1px solid {COLORS['border']}; padding-bottom: 3px; margin-top: 6px;"

LABEL_STYLE = f"color: {COLORS['text_dim']}; font-size: 10px; background: transparent;"

APP_STYLESHEET = f"""
    QMainWindow {{ background: {COLORS["bg"]}; }}
    QWidget {{ color: {COLORS["text"]}; font-family: 'Segoe UI', sans-serif; }}
    QMenuBar {{ background: {COLORS["bg_raised"]}; color: {COLORS["text"]}; border-bottom: 1px solid {COLORS["border"]}; }}
    QMenuBar::item:selected {{ background: {COLORS["active_bg"]}; }}
    QMenu {{ background: {COLORS["bg_raised"]}; color: {COLORS["text"]}; border: 1px solid {COLORS["border"]}; }}
    QMenu::item:selected {{ background: {COLORS["active_bg"]}; }}
    QToolBar {{ background: {COLORS["bg_raised"]}; border-bottom: 1px solid {COLORS["border"]}; spacing: 4px; padding: 2px 4px; }}
    QToolBar QLabel {{ background: transparent; }}
    QStatusBar {{ background: {COLORS["bg_raised"]}; color: {COLORS["text_dim"]}; font-size: 10px; border-top: 1px solid {COLORS["border"]}; }}
    QStatusBar QLabel {{ background: transparent; }}
    QComboBox {{ {INPUT_STYLE} }}
    QComboBox QAbstractItemView {{ background: {COLORS["bg_raised"]}; color: {COLORS["text"]}; selection-background-color: {COLORS["active_bg"]}; }}
    QComboBox::drop-down {{ border: none; }}
    QScrollArea {{ background: {COLORS["bg"]}; }}
    QScrollBar:vertical {{ background: {COLORS["bg"]}; width: 6px; }}
    QScrollBar::handle:vertical {{ background: {COLORS["border_light"]}; border-radius: 3px; min-height: 20px; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
    QDoubleSpinBox, QSpinBox {{ {INPUT_STYLE} }}
    QDoubleSpinBox::up-button, QSpinBox::up-button,
    QDoubleSpinBox::down-button, QSpinBox::down-button {{ width: 16px; border: none; background: {COLORS["bg_input"]}; }}
    QLineEdit {{ {INPUT_STYLE} }}
"""
