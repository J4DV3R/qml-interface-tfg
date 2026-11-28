"""Visual theme of the Workbench.

Refined custom slate/studio design language with clear surface elevation,
crisp 1px dividers, a single primary call-to-action accent and restrained
ghost controls. Supports both dark and light themes switched at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QColor, QFont


@dataclass(frozen=True)
class Theme:
    name: str
    background: str      # panels, toolbars and window chrome
    canvas: str          # node canvas background
    layer: str           # elevated cards, inputs, headers
    layer_hover: str     # hovered surface
    border: str          # subtle 1px structural dividers
    border_strong: str   # control borders
    text: str
    text_secondary: str
    text_muted: str
    primary: str
    primary_hover: str
    primary_soft: str    # subtle tint for active toggles / selections
    danger: str
    danger_soft: str
    grid: str
    grid_major: str
    selection: str
    code_background: str


DARK = Theme(
    name="dark",
    background="#181B21",
    canvas="#111318",
    layer="#20242D",
    layer_hover="#2A303C",
    border="#2A2F3A",
    border_strong="#3A4150",
    text="#ECEFF4",
    text_secondary="#98A2B3",
    text_muted="#6E7787",
    primary="#4F80FF",
    primary_hover="#6693FF",
    primary_soft="#1E2B47",
    danger="#F05A66",
    danger_soft="#361C22",
    grid="#1D222E",
    grid_major="#293142",
    selection="#6E9BFF",
    code_background="#13161C",
)

LIGHT = Theme(
    name="light",
    background="#FAFBFD",
    canvas="#F2F4F8",
    layer="#FFFFFF",
    layer_hover="#ECEFF5",
    border="#E1E5EE",
    border_strong="#C8CFDC",
    text="#161B26",
    text_secondary="#5A6476",
    text_muted="#858F9F",
    primary="#2F63F5",
    primary_hover="#2152DB",
    primary_soft="#E9F0FF",
    danger="#D93848",
    danger_soft="#FCECEF",
    grid="#E2E6F0",
    grid_major="#CBD3E3",
    selection="#2F63F5",
    code_background="#F7F9FC",
)

_current = DARK


def theme() -> Theme:
    return _current


def set_theme(name: str) -> Theme:
    global _current
    _current = LIGHT if name == "light" else DARK
    return _current


# Bahnschrift (DIN-style, ships with Windows 10/11) gives the interface a technical,
# distinctive look; Cascadia Code is used for code and logs.
UI_FAMILIES = ["Bahnschrift", "IBM Plex Sans", "Segoe UI", "Helvetica Neue", "Arial"]
MONO_FAMILIES = ["Cascadia Code", "Cascadia Mono", "IBM Plex Mono", "Consolas", "Courier New"]


def ui_font(point_size: float = 10, bold: bool = False) -> QFont:
    font = QFont()
    font.setFamilies(UI_FAMILIES)
    font.setPointSizeF(point_size)
    font.setWeight(QFont.DemiBold if bold else QFont.Normal)
    return font


def mono_font(point_size: float = 9.5) -> QFont:
    font = QFont()
    font.setFamilies(MONO_FAMILIES)
    font.setPointSizeF(point_size)
    return font


def configure_matplotlib() -> None:
    import matplotlib
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    families = [f for f in UI_FAMILIES if f in available] + ["DejaVu Sans"]
    matplotlib.rcParams["font.family"] = families


# Operation tiles: colour and short code per category (like gate tiles).
CATEGORY_COLORS = {
    "Datos": QColor("#4FC3F7"),
    "Modelos": QColor("#B388FF"),
    "Evaluación": QColor("#FFB74D"),
    "Salida": QColor("#81C784"),
}

NODE_CODES = {"dataset": "DS", "qml": "QML", "evaluation": "EV", "results": "RES"}

STATE_COLORS = {
    "pending": QColor("#98A2B3"),
    "incomplete": QColor("#F1C21B"),
    "running": QColor("#4F80FF"),
    "done": QColor("#42BE65"),
    "error": QColor("#F05A66"),
    "cancelled": QColor("#6E7787"),
}

STATE_LABELS = {
    "pending": "Pendiente",
    "incomplete": "Faltan entradas",
    "running": "Ejecutando…",
    "done": "Hecho",
    "error": "Error",
    "cancelled": "Cancelado",
}

PORT_COLORS = {
    "Dataset": QColor("#4FC3F7"),
    "TrainingResult": QColor("#B388FF"),
    "EvaluationReport": QColor("#FFB74D"),
}

NODE_WIDTH = 240
HEADER_HEIGHT = 46
PORT_SPACING = 26
PORT_RADIUS = 6
TILE_SIZE = 30


def node_code(type_id: str) -> str:
    return NODE_CODES.get(type_id, type_id[:3].upper())


def stylesheet(t: Theme) -> str:
    """Qt style sheet for the whole application."""
    warn_bg = "#2B2416" if t.name == "dark" else "#FFF8E6"
    warn_border = "#8C6516" if t.name == "dark" else "#E6C165"
    warn_text = "#F5C451" if t.name == "dark" else "#8A5A00"
    return f"""
    QWidget {{
        background: {t.background};
        color: {t.text};
        font-family: "Bahnschrift", "IBM Plex Sans", "Segoe UI";
    }}
    QPlainTextEdit, QTextEdit {{
        font-family: "Cascadia Code", "Consolas";
    }}
    QMainWindow::separator {{
        background: {t.border};
        width: 1px;
        height: 1px;
    }}
    QSplitter::handle {{
        background: {t.background};
    }}
    QSplitter::handle:horizontal {{
        width: 4px;
        border-left: 1px solid {t.border};
    }}
    QSplitter::handle:vertical {{
        height: 4px;
        border-top: 1px solid {t.border};
    }}
    QSplitter::handle:horizontal:hover {{
        background: {t.primary_soft};
        border-left: 1px solid {t.primary};
    }}
    QSplitter::handle:vertical:hover {{
        background: {t.primary_soft};
        border-top: 1px solid {t.primary};
    }}
    QFrame#ToolbarDivider {{
        background: {t.border};
        min-width: 1px;
        max-width: 1px;
        min-height: 18px;
        max-height: 18px;
    }}
    QFrame#HDivider {{
        background: {t.border};
        min-height: 1px;
        max-height: 1px;
    }}

    /* Project tabs bar */
    #ProjectTabsBar {{
        background: {t.background};
        border-bottom: 1px solid {t.border};
    }}
    QTabBar#ProjectTabs {{
        background: transparent;
        border: none;
    }}
    /* Tab sizes come from ProjectTabBar.tabSizeHint (main_window.py); no
       font-size or max-width here, so measured and drawn text always match. */
    QTabBar#ProjectTabs::tab {{
        background: transparent;
        color: {t.text_secondary};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 0px 8px 0px 11px;
        margin: 2px 2px;
    }}
    /* Scroll arrows when the tabs do not fit */
    QTabBar#ProjectTabs QToolButton {{
        background: {t.layer};
        color: {t.text};
        border: 1px solid {t.border};
        border-radius: 4px;
    }}
    QTabBar#ProjectTabs QToolButton#TabCloseButton {{
        background: transparent;
        border: none;
        border-radius: 4px;
        padding: 0px;
        margin-right: 4px;
    }}
    QTabBar#ProjectTabs QToolButton#TabCloseButton:hover {{
        background: {t.layer_hover};
    }}
    QTabBar#ProjectTabs::tab:hover {{
        background: {t.layer};
        color: {t.text};
    }}
    QTabBar#ProjectTabs::tab:selected {{
        background: {t.layer};
        color: {t.text};
        border-color: {t.border_strong};
        font-weight: 600;
    }}
    QToolButton#NewTabButton {{
        background: transparent;
        color: {t.text_secondary};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 2px;
        font-size: 11pt;
        font-weight: 600;
    }}
    QToolButton#NewTabButton:hover {{
        background: {t.layer};
        border-color: {t.border};
        color: {t.text};
    }}
    /* Start page shown when no project is open */
    #EmptyWorkspace {{
        background: {t.canvas};
    }}
    QWidget#EmptyColumn {{
        background: transparent;
    }}
    QLabel#EmptyEyebrow {{
        background: transparent;
        color: {t.primary};
        font-size: 8.5pt;
        font-weight: 700;
        letter-spacing: 1px;
    }}
    QLabel#EmptyTitle {{
        background: transparent;
        color: {t.text};
        font-size: 19pt;
        font-weight: 700;
    }}
    QLabel#EmptySubtitle {{
        background: transparent;
        color: {t.text_secondary};
        font-size: 10pt;
    }}
    QLabel#EmptySection {{
        background: transparent;
        color: {t.text_muted};
        font-size: 8.5pt;
        font-weight: 700;
        letter-spacing: 1px;
    }}
    QPushButton#StartCard {{
        background: {t.layer};
        border: 1px solid {t.border};
        border-radius: 10px;
        text-align: left;
        padding: 0px;
    }}
    QPushButton#StartCard:hover {{
        background: {t.layer_hover};
        border-color: {t.primary};
    }}
    QPushButton#StartCard:pressed {{
        background: {t.primary_soft};
    }}
    QPushButton#StartCard[primary="true"] {{
        border-color: {t.primary};
    }}
    QLabel#StartCardIcon {{
        background: {t.primary_soft};
        border-radius: 8px;
    }}
    QLabel#StartCardTitle {{
        background: transparent;
        color: {t.text};
        font-size: 10.5pt;
        font-weight: 700;
    }}
    QLabel#StartCardText {{
        background: transparent;
        color: {t.text_secondary};
        font-size: 9pt;
    }}
    QLabel#StartCardShortcut {{
        background: transparent;
        color: {t.text_muted};
        font-size: 8.5pt;
    }}
    QFrame#TemplateRow {{
        background: transparent;
        border: 1px solid {t.border};
        border-radius: 8px;
    }}
    QLabel#TemplateName {{
        background: transparent;
        color: {t.text};
        font-size: 9.5pt;
        font-weight: 600;
    }}
    QLabel#TemplateFlow {{
        background: transparent;
        color: {t.text_secondary};
        font-size: 9pt;
    }}
    QLabel#EmptyHint {{
        background: transparent;
        color: {t.text_muted};
        font-size: 9pt;
    }}

    /* Top bar */
    #TopBar {{
        background: {t.background};
        border-bottom: 1px solid {t.border};
    }}
    #TopBar QLabel#BrandDot {{
        background: {t.primary};
        border-radius: 4px;
        min-width: 8px;
        max-width: 8px;
        min-height: 8px;
        max-height: 8px;
    }}
    #TopBar QLabel#AppTitle {{
        font-size: 11.5pt;
        font-weight: 700;
        letter-spacing: 0.3px;
        color: {t.text};
        background: transparent;
    }}
    #TopBar QLabel#ProjectName {{
        font-size: 9.5pt;
        color: {t.text_secondary};
        background: {t.layer};
        border: 1px solid {t.border};
        border-radius: 6px;
        padding: 3px 10px;
    }}
    #TopBar QToolButton {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 5px 10px;
        color: {t.text};
        font-size: 9.5pt;
    }}
    #TopBar QToolButton:hover, #TopBar QToolButton:menu-open {{
        background: {t.layer};
        border-color: {t.border};
    }}
    #TopBar QToolButton::menu-indicator {{
        image: none;
    }}
    QPushButton#GhostButton {{
        background: transparent;
        color: {t.text};
        border: 1px solid {t.border};
        border-radius: 6px;
        padding: 0 14px;
        min-height: 32px;
        font-size: 9.5pt;
        font-weight: 500;
    }}
    QPushButton#GhostButton:hover {{
        background: {t.layer};
        border-color: {t.border_strong};
    }}
    QPushButton#GhostButton:pressed {{
        background: {t.layer_hover};
    }}
    QPushButton#PrimaryButton {{
        background: {t.primary};
        color: #FFFFFF;
        border: 1px solid {t.primary};
        border-radius: 6px;
        padding: 0 18px;
        min-height: 32px;
        font-weight: 600;
        font-size: 9.5pt;
        text-align: center;
    }}
    QPushButton#PrimaryButton:hover {{
        background: {t.primary_hover};
        border-color: {t.primary_hover};
    }}
    QPushButton#PrimaryButton:pressed {{
        background: {t.primary};
    }}
    QPushButton#PrimaryButton:disabled {{
        background: {t.layer};
        color: {t.text_muted};
        border-color: {t.border};
    }}
    QPushButton#PrimaryButton[running="true"] {{
        background: {t.danger};
        border-color: {t.danger};
    }}
    QPushButton#PrimaryButton[running="true"]:hover {{
        background: #E04855;
        border-color: #E04855;
    }}
    QPushButton#PrimaryButton[cancelling="true"],
    QPushButton#PrimaryButton[cancelling="true"]:disabled {{
        background: {t.danger_soft};
        border-color: {t.danger};
        color: {t.danger};
    }}

    /* Panel headers & canvas toolbar */
    #PanelHeader {{
        background: {t.background};
        border-bottom: 1px solid {t.border};
    }}
    #PanelHeader QLabel {{
        font-weight: 600;
        font-size: 9.5pt;
        color: {t.text};
        background: transparent;
    }}
    #PanelHeader QComboBox {{
        border: 1px solid transparent;
        border-radius: 6px;
        font-weight: 600;
        font-size: 9.5pt;
        background: transparent;
        color: {t.text};
        padding: 3px 22px 3px 8px;
    }}
    #PanelHeader QComboBox:hover {{
        background: {t.layer};
        border-color: {t.border};
    }}
    #PanelHeader QComboBox::drop-down {{
        border: none;
        width: 18px;
    }}
    #PanelHeader QComboBox QAbstractItemView {{
        background: {t.layer};
        border: 1px solid {t.border_strong};
        selection-background-color: {t.layer_hover};
        selection-color: {t.text};
    }}
    #CanvasToolbar {{
        background: {t.background};
        border-bottom: 1px solid {t.border};
    }}
    #CanvasToolbar QLabel {{
        color: {t.text_secondary};
        background: transparent;
    }}
    #PanelHeader QToolButton, #CanvasToolbar QToolButton {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 4px 10px;
        color: {t.text};
        font-size: 9pt;
    }}
    #CanvasToolbar QToolButton#IconTool {{
        padding: 4px;
    }}
    #PanelHeader QToolButton:hover, #CanvasToolbar QToolButton:hover {{
        background: {t.layer};
        border-color: {t.border};
    }}
    #PanelHeader QToolButton:pressed, #CanvasToolbar QToolButton:pressed {{
        background: {t.layer_hover};
    }}
    #CanvasToolbar QToolButton:checked {{
        background: {t.primary_soft};
        border-color: {t.primary};
        color: {t.primary};
        font-weight: 600;
    }}
    #CanvasToolbar QToolButton#DangerButton:hover {{
        background: {t.danger_soft};
        border-color: {t.danger};
        color: {t.danger};
    }}

    /* Left node palette */
    QFrame#NodeCard {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
    }}
    QFrame#NodeCard:hover {{
        background: {t.layer};
        border-color: {t.border};
    }}
    QToolButton#Tile {{
        border: none;
        color: #111318;
        font-weight: 700;
        font-size: 8.5pt;
        padding: 0;
    }}
    QLabel#NodeCardTitle {{
        font-weight: 600;
        font-size: 9.5pt;
        color: {t.text};
        background: transparent;
    }}
    QLabel#NodeCardDesc {{
        font-size: 8.5pt;
        color: {t.text_secondary};
        background: transparent;
    }}
    QLabel#CategoryLabel {{
        color: {t.text_muted};
        font-size: 8pt;
        font-weight: 600;
        letter-spacing: 0.6px;
        padding-top: 8px;
        padding-bottom: 2px;
        background: transparent;
    }}
    QLabel#PaletteHint {{
        color: {t.text_muted};
        font-size: 8.5pt;
        background: transparent;
    }}

    /* Settings inspector */
    QWidget#SettingsHeader {{
        background: {t.background};
        border-bottom: 1px solid {t.border};
    }}
    QLabel#SettingsTitle {{
        font-size: 11pt;
        font-weight: 700;
        color: {t.text};
        background: transparent;
    }}
    QLabel#SettingsDescription {{
        font-size: 9pt;
        color: {t.text_secondary};
        background: transparent;
    }}
    QLabel#SettingsError {{
        font-size: 9pt;
        color: {t.danger};
        background: {t.danger_soft};
        border: 1px solid {t.danger};
        border-radius: 6px;
        padding: 6px 10px;
    }}
    QWidget#SettingsFooter {{
        background: {t.background};
        border-top: 1px solid {t.border};
    }}
    QWidget#EstimateCard {{
        background: {t.background};
        border-top: 1px solid {t.border};
    }}
    QToolButton#EstimateToggle {{
        background: transparent;
        border: none;
        color: {t.text};
        font-weight: 600;
        font-size: 9pt;
        padding: 2px 0;
        text-align: left;
    }}
    QToolButton#EstimateToggle:hover {{
        color: {t.primary};
    }}
    QToolButton#EstimateTool {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 5px;
        color: {t.text_secondary};
        font-size: 9pt;
        padding: 2px 6px;
    }}
    QToolButton#EstimateTool:hover {{
        background: {t.layer};
        border-color: {t.border};
        color: {t.text};
    }}
    QFrame#EstimateSubCard {{
        background: {t.layer};
        border: 1px solid {t.border};
        border-radius: 7px;
    }}
    QLabel#EstimateSubHeader {{
        font-size: 7.5pt;
        font-weight: 700;
        letter-spacing: 0.4px;
        color: {t.text_muted};
        background: transparent;
    }}
    QLabel#EstimateValue {{
        font-size: 10.5pt;
        font-weight: 700;
        color: {t.text};
        background: transparent;
    }}
    QLabel#EstimateMeta {{
        font-size: 8pt;
        color: {t.text_secondary};
        background: transparent;
    }}
    QLabel#EstimateBadge {{
        font-size: 7.5pt;
        font-weight: 600;
        color: {t.primary};
        background: {t.primary_soft};
        border: 1px solid {t.primary};
        border-radius: 4px;
        padding: 1px 6px;
    }}
    QLabel#EstimateWarn {{
        font-size: 8pt;
        color: {warn_text};
        background: {warn_bg};
        border: 1px solid {warn_border};
        border-radius: 5px;
        padding: 4px 8px;
    }}

    /* Form inputs */
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background: {t.layer};
        color: {t.text};
        border: 1px solid {t.border_strong};
        border-radius: 6px;
        padding: 4px 8px;
        min-height: 22px;
        selection-background-color: {t.primary};
        selection-color: #FFFFFF;
    }}
    QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
        border-color: {t.text_muted};
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border: 1px solid {t.primary};
        background: {t.layer};
    }}
    QComboBox::drop-down {{
        border: none;
        background: transparent;
        width: 20px;
    }}
    QSpinBox::up-button, QSpinBox::down-button,
    QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
        background: transparent;
        border: none;
        width: 16px;
    }}
    QSpinBox::up-button:hover, QSpinBox::down-button:hover,
    QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{
        background: {t.layer_hover};
    }}
    QComboBox QAbstractItemView {{
        background: {t.layer};
        color: {t.text};
        border: 1px solid {t.border_strong};
        border-radius: 6px;
        selection-background-color: {t.primary_soft};
        selection-color: {t.text};
        padding: 2px;
    }}
    QCheckBox {{
        spacing: 8px;
        background: transparent;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {t.border_strong};
        background: {t.layer};
    }}
    QCheckBox::indicator:hover {{
        border-color: {t.primary};
    }}
    QCheckBox::indicator:checked {{
        background: {t.primary};
        border-color: {t.primary};
    }}
    QGroupBox {{
        border: none;
        border-top: 1px solid {t.border};
        margin-top: 16px;
        padding-top: 10px;
        font-weight: 600;
        font-size: 8.5pt;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 0px;
        padding: 0 6px 2px 0;
        color: {t.text_secondary};
    }}

    /* General buttons */
    QPushButton {{
        background: {t.layer};
        color: {t.text};
        border: 1px solid {t.border_strong};
        border-radius: 6px;
        padding: 6px 14px;
        font-size: 9pt;
    }}
    QPushButton:hover {{
        background: {t.layer_hover};
        border-color: {t.primary};
    }}
    QPushButton:pressed {{
        background: {t.primary_soft};
    }}
    QPushButton:default {{
        background: {t.primary};
        border-color: {t.primary};
        color: #FFFFFF;
        font-weight: 600;
    }}
    QPushButton:default:hover {{
        background: {t.primary_hover};
        border-color: {t.primary_hover};
    }}
    QPushButton:disabled {{
        color: {t.text_muted};
        border-color: {t.border};
        background: {t.background};
    }}

    /* Code, logs & tables */
    QPlainTextEdit, QTextEdit {{
        background: {t.code_background};
        color: {t.text};
        border: none;
        padding: 6px;
    }}
    QTableWidget {{
        background: {t.background};
        alternate-background-color: {t.layer};
        gridline-color: {t.border};
        border: none;
        selection-background-color: {t.primary_soft};
        selection-color: {t.text};
    }}
    QTableWidget::item {{
        padding: 4px 8px;
    }}
    QHeaderView::section {{
        background: {t.layer};
        color: {t.text_secondary};
        border: none;
        border-bottom: 1px solid {t.border};
        border-right: 1px solid {t.border};
        padding: 6px 10px;
        font-weight: 600;
        font-size: 8.5pt;
    }}
    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px 0;
    }}
    QScrollBar::handle:vertical {{
        background: {t.border_strong};
        border-radius: 4px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {t.text_muted};
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 0 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {t.border_strong};
        border-radius: 4px;
        min-width: 28px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {t.text_muted};
    }}
    QScrollBar::add-line, QScrollBar::sub-line,
    QScrollBar::add-page, QScrollBar::sub-page {{
        background: transparent;
        width: 0;
        height: 0;
    }}

    /* Menus, tabs, tooltips, banners */
    QMenu {{
        background: {t.layer};
        border: 1px solid {t.border_strong};
        border-radius: 8px;
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 28px 6px 14px;
        border-radius: 4px;
    }}
    QMenu::item:selected {{
        background: {t.primary_soft};
        color: {t.text};
    }}
    QMenu::separator {{
        height: 1px;
        background: {t.border};
        margin: 4px 6px;
    }}
    QTabWidget::pane {{
        border: none;
        border-top: 1px solid {t.border};
    }}
    QTabBar::tab {{
        background: transparent;
        color: {t.text_secondary};
        padding: 8px 16px;
        border-bottom: 2px solid transparent;
    }}
    QTabBar::tab:hover {{
        color: {t.text};
    }}
    QTabBar::tab:selected {{
        color: {t.text};
        border-bottom: 2px solid {t.primary};
        font-weight: 600;
    }}
    QToolTip {{
        background: {t.layer};
        color: {t.text};
        border: 1px solid {t.border_strong};
        border-radius: 6px;
        padding: 5px 8px;
    }}
    QLabel#WarningBanner {{
        background: {warn_bg};
        color: {warn_text};
        border: 1px solid {warn_border};
        border-radius: 6px;
        padding: 8px 12px;
    }}

    /* Status bar & segmented theme toggle */
    QStatusBar {{
        background: {t.background};
        border-top: 1px solid {t.border};
        color: {t.text_secondary};
        font-size: 8.5pt;
    }}
    QStatusBar::item {{
        border: none;
    }}
    QStatusBar QToolButton#ThemeSegmentLeft {{
        background: transparent;
        color: {t.text_secondary};
        border: 1px solid {t.border};
        border-right: none;
        border-top-left-radius: 5px;
        border-bottom-left-radius: 5px;
        padding: 3px 10px;
    }}
    QStatusBar QToolButton#ThemeSegmentRight {{
        background: transparent;
        color: {t.text_secondary};
        border: 1px solid {t.border};
        border-top-right-radius: 5px;
        border-bottom-right-radius: 5px;
        padding: 3px 10px;
    }}
    QStatusBar QToolButton#ThemeSegmentLeft:hover,
    QStatusBar QToolButton#ThemeSegmentRight:hover {{
        background: {t.layer};
        color: {t.text};
    }}
    QStatusBar QToolButton#ThemeSegmentLeft:checked,
    QStatusBar QToolButton#ThemeSegmentRight:checked {{
        background: {t.layer_hover};
        border-color: {t.border_strong};
        color: {t.text};
        font-weight: 600;
    }}
    QProgressBar {{
        background: {t.layer};
        border: none;
        border-radius: 3px;
        max-height: 5px;
    }}
    QProgressBar::chunk {{
        background: {t.primary};
        border-radius: 3px;
    }}
    """
