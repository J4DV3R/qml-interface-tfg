"""Main window, laid out like a circuit composer.

* Top bar: application and project name, menus (Archivo, Editar, Ver, Ayuda),
  «Guardar» and the primary «Ejecutar flujo» button.
* Left: operations panel with coloured node tiles.
* Centre: canvas toolbar and the node canvas.
* Right: «Parámetros» of the selected node, or the project file (.qmlflow).
* Bottom: two visualisation panels (accuracy chart / metrics table, and
  curves / confusion matrices / log), updated when a run finishes.
* Status bar: messages, progress and the light/dark theme switch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QAction, QFont, QFontMetrics, QKeySequence
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QInputDialog, QLabel, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton,
                               QSizePolicy, QSplitter, QStackedWidget, QTabBar, QToolButton, QVBoxLayout, QWidget)

from ..controller import WorkflowController, WorkspaceController
from . import style
from .canvas import WorkflowScene, WorkflowView
from .icons import app_icon, make_icon
from .panels import ChartPanel, DetailPanel, FlowSourcePanel, OperationsPanel, PanelHeader
from .results_view import ResultsWindow
from .settings import SettingsPanel
from .style import STATE_LABELS, ui_font


def _v_divider() -> QFrame:
    line = QFrame()
    line.setObjectName("ToolbarDivider")
    line.setFrameShape(QFrame.NoFrame)
    return line


class ProjectTabBar(QTabBar):
    """Tab bar for open projects with stable, predictable tab sizes.

    Qt measures tabs with the widget font while the stylesheet draws the
    selected tab in bold, so widths jumped and titles were elided whenever a
    tab was opened, closed or selected. Here every tab is measured with the
    bold font (the widest variant), clamped to a fixed range and given a fixed
    height that matches the bar.
    """

    MIN_WIDTH = 120
    MAX_WIDTH = 260
    HEIGHT = 28
    TEXT_PADDING = 22   # left/right padding inside the tab (see style.py)
    CLOSE_SPACE = 26    # close button plus its gap

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFont(ui_font(9))
        # Own close buttons (themed icon); Qt's default one was invisible in the light theme.
        self.setTabsClosable(False)
        self.setMovable(True)
        self.setExpanding(False)
        self.setDrawBase(False)
        self.setElideMode(Qt.ElideRight)
        self.setUsesScrollButtons(True)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def _tab_width(self, index: int) -> int:
        bold = QFont(self.font())
        bold.setWeight(QFont.DemiBold)
        text_width = QFontMetrics(bold).horizontalAdvance(self.tabText(index))
        width = text_width + self.TEXT_PADDING + self.CLOSE_SPACE
        return max(self.MIN_WIDTH, min(self.MAX_WIDTH, width))

    def tabSizeHint(self, index: int) -> QSize:  # noqa: N802 (Qt API)
        return QSize(self._tab_width(index), self.HEIGHT)

    def minimumTabSizeHint(self, index: int) -> QSize:  # noqa: N802 (Qt API)
        return self.tabSizeHint(index)

    def tabInserted(self, index: int) -> None:  # noqa: N802 (Qt API)
        super().tabInserted(index)
        button = QToolButton(self)
        button.setObjectName("TabCloseButton")
        button.setFixedSize(18, 18)
        button.setAutoRaise(True)
        button.setCursor(Qt.PointingHandCursor)
        button.setToolTip("Cerrar proyecto")
        button.setIcon(self._close_icon())
        button.setIconSize(QSize(12, 12))
        button.clicked.connect(lambda _=False, b=button: self._close_clicked(b))
        self.setTabButton(index, QTabBar.RightSide, button)
        self._sync_visibility()

    @staticmethod
    def _close_icon():
        t = style.theme()
        return make_icon("close", t.text_secondary, active_color=t.text, size=12)

    def _close_clicked(self, button: QToolButton) -> None:
        for index in range(self.count()):
            if self.tabButton(index, QTabBar.RightSide) is button:
                self.tabCloseRequested.emit(index)
                return

    def refresh_icons(self) -> None:
        for index in range(self.count()):
            button = self.tabButton(index, QTabBar.RightSide)
            if button is not None:
                button.setIcon(self._close_icon())

    def tabRemoved(self, index: int) -> None:  # noqa: N802 (Qt API)
        super().tabRemoved(index)
        self._sync_visibility()

    def _sync_visibility(self) -> None:
        # An empty QTabBar keeps a stale width that pushed the «+» button away.
        self.setVisible(self.count() > 0)
        self.updateGeometry()


class GuiDispatcher(QObject):
    """Runs controller callbacks in the GUI thread (queued across threads)."""

    _call = Signal(object)

    def __init__(self):
        super().__init__()
        self._call.connect(lambda fn: fn())

    def __call__(self, fn) -> None:
        self._call.emit(fn)


@dataclass
class ProjectSession:
    """View state of one open project tab (canvas, log, last report shown).

    The list of open projects, the active one and the open/close rules live in
    :class:`WorkspaceController`; this only keeps what the view draws.
    """

    controller: WorkflowController
    scene: WorkflowScene
    view: WorkflowView
    current_report: Any = None
    log_lines: list[str] = field(default_factory=list)
    status_text: str = ""
    progress_value: int = 0
    closed: bool = False
    selection_slot: Any = None

    def display_name(self) -> str:
        return self.controller.display_name


class MainWindow(QMainWindow):
    def __init__(self, template: str | None = "clasificacion-qml", theme: str = "dark"):
        super().__init__()
        self.dispatcher = GuiDispatcher()
        self.workspace = WorkspaceController(dispatcher=self.dispatcher)
        self.workspace.subscribe(self._on_workspace_event)
        self._sessions: list[ProjectSession] = []  # same order as workspace.projects
        self._active_session: ProjectSession | None = None
        self._results_windows: list[ResultsWindow] = []
        self._closed = False
        self.apply_theme(theme, refresh=False)
        self.resize(1440, 900)
        self.setWindowIcon(app_icon())  # same logo as the executable (packaging/make_app_icon.py)
        self._build_ui()
        if template:
            self.open_template(template)
        else:
            self._activate_session(None)

    @property
    def controller(self) -> WorkflowController | None:
        return self._active_session.controller if self._active_session is not None else None

    @property
    def scene(self) -> WorkflowScene | None:
        return self._active_session.scene if self._active_session is not None else None

    @property
    def view(self) -> WorkflowView | None:
        return self._active_session.view if self._active_session is not None else None

    @property
    def current_report(self):
        return self._active_session.current_report if self._active_session is not None else None

    @current_report.setter
    def current_report(self, value) -> None:
        if self._active_session is not None:
            self._active_session.current_report = value

    # ------------------------------------------------------------------ theme
    def apply_theme(self, name: str, refresh: bool = True) -> None:
        theme = style.set_theme(name)
        app = QApplication.instance()
        if app is not None:
            app.setFont(ui_font(10))
            app.setStyleSheet(style.stylesheet(theme))
        style.configure_matplotlib()
        if refresh:
            if name in getattr(self, "theme_buttons", {}):
                self.theme_buttons[name].setChecked(True)
            self._refresh_toolbar_icons()
            self._refresh_start_icons()
            self.project_tabs.refresh_icons()
            for session in self._sessions:
                session.scene.update()
                session.view.viewport().update()
            self.chart_panel.show_report(self.current_report)
            self.detail_panel.show_report(self.current_report)
            for window in list(self._results_windows):
                if window.isVisible():
                    window.refresh_theme()

    # ------------------------------------------------------------------ layout
    def _build_ui(self) -> None:
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_top_bar())
        outer.addWidget(self._build_project_tabs_bar())

        self.palette_widget = OperationsPanel()
        self.palette_widget.setMinimumWidth(240)
        self.palette_widget.add_requested.connect(self._add_at_center)

        canvas_area = QWidget()
        canvas_layout = QVBoxLayout(canvas_area)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)
        canvas_layout.addWidget(self._build_canvas_toolbar())
        self._canvas_stack = QStackedWidget()
        self._empty_workspace = self._build_empty_workspace()
        self._canvas_stack.addWidget(self._empty_workspace)
        canvas_layout.addWidget(self._canvas_stack, 1)

        self.chart_panel = ChartPanel()
        self.detail_panel = DetailPanel()
        self.chart_panel.clear_requested.connect(self.clear_results)
        self.detail_panel.clear_requested.connect(self.clear_results)
        self.log = self.detail_panel.log
        self.bottom = QSplitter(Qt.Horizontal)
        self.bottom.setHandleWidth(4)
        self.bottom.addWidget(self.chart_panel)
        self.bottom.addWidget(self.detail_panel)
        self.bottom.setSizes([410, 410])

        self.centre = QSplitter(Qt.Vertical)
        self.centre.setHandleWidth(4)
        self.centre.setChildrenCollapsible(False)
        self.centre.addWidget(canvas_area)
        self.centre.addWidget(self.bottom)
        self.centre.setStretchFactor(0, 3)
        self.centre.setStretchFactor(1, 2)
        self.centre.setSizes([540, 300])

        self.right_panel = self._build_right_panel()
        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setHandleWidth(4)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.addWidget(self.palette_widget)
        self.main_splitter.addWidget(self.centre)
        self.main_splitter.addWidget(self.right_panel)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setSizes([260, 820, 360])
        outer.addWidget(self.main_splitter, 1)
        self.setCentralWidget(root)
        self._build_status_bar()
        self._build_view_menu_actions()

    def _build_top_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("TopBar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        bar.setFixedHeight(52)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(6)

        brand_dot = QLabel()
        brand_dot.setObjectName("BrandDot")
        layout.addWidget(brand_dot)
        layout.addSpacing(2)

        title = QLabel("QML Workbench")
        title.setObjectName("AppTitle")
        layout.addWidget(title)
        layout.addSpacing(4)
        layout.addWidget(_v_divider())
        layout.addSpacing(4)

        self.project_label = QLabel("")
        self.project_label.setObjectName("ProjectName")
        layout.addWidget(self.project_label)
        layout.addSpacing(4)
        layout.addWidget(_v_divider())
        layout.addSpacing(2)

        for name, builder in (("Archivo", self._file_menu), ("Editar", self._edit_menu),
                              ("Ver", self._view_menu), ("Ayuda", self._help_menu)):
            button = QToolButton()
            button.setText(name)
            button.setCursor(Qt.PointingHandCursor)
            button.setPopupMode(QToolButton.InstantPopup)
            menu = QMenu(button)
            builder(menu)
            button.setMenu(menu)
            layout.addWidget(button)

        layout.addStretch(1)
        self.save_button = QPushButton("⤓  Guardar")
        self.save_button.setObjectName("GhostButton")
        self.save_button.setCursor(Qt.PointingHandCursor)
        self.save_button.clicked.connect(self._save)
        layout.addWidget(self.save_button)
        layout.addSpacing(2)

        self.run_button = QPushButton("▶  Ejecutar flujo")
        self.run_button.setObjectName("PrimaryButton")
        self.run_button.setMinimumWidth(156)
        self.run_button.setCursor(Qt.PointingHandCursor)
        self.run_button.clicked.connect(self._run_or_cancel)
        layout.addWidget(self.run_button)
        return bar

    def _build_project_tabs_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("ProjectTabsBar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        bar.setFixedHeight(34)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 0, 10, 0)
        layout.setSpacing(6)

        self.project_tabs = ProjectTabBar()
        self.project_tabs.setObjectName("ProjectTabs")
        self.project_tabs.setVisible(False)
        self.project_tabs.setContextMenuPolicy(Qt.CustomContextMenu)
        self.project_tabs.currentChanged.connect(self._on_tab_changed)
        self.project_tabs.tabCloseRequested.connect(self._on_tab_close_requested)
        self.project_tabs.tabMoved.connect(self._on_tab_moved)
        self.project_tabs.customContextMenuRequested.connect(self._show_tab_context_menu)
        layout.addWidget(self.project_tabs)

        self.new_tab_button = QToolButton()
        self.new_tab_button.setObjectName("NewTabButton")
        self.new_tab_button.setText("+")
        self.new_tab_button.setFixedSize(26, 26)
        self.new_tab_button.setToolTip("Nuevo proyecto desde plantilla (Ctrl+N)")
        self.new_tab_button.setCursor(Qt.PointingHandCursor)
        self.new_tab_button.clicked.connect(lambda: self.open_template("clasificacion-qml"))
        layout.addWidget(self.new_tab_button)
        layout.addStretch(1)
        return bar

    def _build_empty_workspace(self) -> QWidget:
        page = QWidget()
        page.setObjectName("EmptyWorkspace")
        page.setAttribute(Qt.WA_StyledBackground, True)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(32, 28, 32, 28)
        outer.addStretch(2)

        column = QWidget()
        column.setObjectName("EmptyColumn")
        column.setMaximumWidth(860)
        column.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        eyebrow = QLabel("QML WORKBENCH")
        eyebrow.setObjectName("EmptyEyebrow")
        title = QLabel("Ningún proyecto abierto")
        title.setObjectName("EmptyTitle")
        subtitle = QLabel(
            "Un proyecto es un flujo de nodos: un conjunto de datos, un modelo QML, el procesado "
            "de resultados y su informe. Cada proyecto se abre en su propia pestaña, así que "
            "puedes tener varios a la vez y comparar configuraciones."
        )
        subtitle.setObjectName("EmptySubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(eyebrow)
        layout.addSpacing(6)
        layout.addWidget(title)
        layout.addSpacing(8)
        layout.addWidget(subtitle)
        layout.addSpacing(26)

        section = QLabel("EMPEZAR")
        section.setObjectName("EmptySection")
        layout.addWidget(section)
        layout.addSpacing(10)

        templates = WorkflowController.templates()
        default = next((t for t in templates if t["id"] == "clasificacion-qml"), templates[0] if templates else None)
        cards = QGridLayout()
        cards.setHorizontalSpacing(12)
        cards.setVerticalSpacing(12)
        self.start_cards: dict[str, QPushButton] = {}
        specs = []
        if default is not None:
            specs.append(("template", "template", f"Nuevo desde «{default['name']}»",
                          "Flujo completo ya conectado (Dataset → QML → Procesado → Resultados), "
                          "listo para configurar y ejecutar.", "Ctrl+N",
                          lambda _=False, t=default["id"]: self.open_template(t), True))
        specs.append(("blank", "blank", "Proyecto vacío",
                      "Lienzo en blanco para montar tu propio flujo arrastrando nodos desde el panel «Nodos».",
                      "", lambda _=False: self._new_empty(), False))
        specs.append(("open", "folder", "Abrir proyecto…",
                      "Uno o varios archivos .qmlflow guardados; cada uno se abre en una pestaña.",
                      "Ctrl+O", lambda _=False: self._open(), False))
        for column_index, (key, icon, heading, text, shortcut, callback, primary) in enumerate(specs):
            card = self._start_card(icon, heading, text, shortcut, primary)
            card.clicked.connect(callback)
            cards.addWidget(card, 0, column_index)
            cards.setColumnStretch(column_index, 1)
            self.start_cards[key] = card
        layout.addLayout(cards)

        if templates:
            layout.addSpacing(26)
            tpl_section = QLabel("PLANTILLAS DISPONIBLES")
            tpl_section.setObjectName("EmptySection")
            layout.addWidget(tpl_section)
            layout.addSpacing(10)
            for template in templates:
                layout.addWidget(self._template_row(template))
                layout.addSpacing(6)

        layout.addSpacing(20)
        hint = QLabel(
            "Atajos: Ctrl+N nuevo · Ctrl+O abrir · Ctrl+S guardar · F5 ejecutar · Esc cancelar · "
            "Ctrl+W cerrar la pestaña. Clic derecho en una pestaña para cerrar otras o todas."
        )
        hint.setObjectName("EmptyHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(column, 12)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(3)
        return page

    def _start_card(self, icon: str, heading: str, text: str, shortcut: str, primary: bool) -> QPushButton:
        card = QPushButton()
        card.setObjectName("StartCard")
        card.setProperty("primary", primary)
        card.setCursor(Qt.PointingHandCursor)
        card.setMinimumHeight(150)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        card.setAccessibleName(heading)
        body = QVBoxLayout(card)
        body.setContentsMargins(18, 16, 18, 14)
        body.setSpacing(6)

        badge = QLabel()
        badge.setObjectName("StartCardIcon")
        badge.setFixedSize(36, 36)
        badge.setAlignment(Qt.AlignCenter)
        badge.setProperty("icon_name", icon)
        badge.setPixmap(make_icon(icon, style.theme().primary, size=20).pixmap(20, 20))
        title = QLabel(heading)
        title.setObjectName("StartCardTitle")
        title.setWordWrap(True)
        description = QLabel(text)
        description.setObjectName("StartCardText")
        description.setWordWrap(True)
        description.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        body.addWidget(badge)
        body.addSpacing(4)
        body.addWidget(title)
        body.addWidget(description, 1)
        if shortcut:
            keys = QLabel(shortcut)
            keys.setObjectName("StartCardShortcut")
            body.addWidget(keys)
        for child in (badge, title, description) + ((keys,) if shortcut else ()):
            child.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        return card

    def _template_row(self, template: dict[str, str]) -> QFrame:
        row = QFrame()
        row.setObjectName("TemplateRow")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(14, 10, 10, 10)
        layout.setSpacing(12)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        name = QLabel(template["name"])
        name.setObjectName("TemplateName")
        flow = QLabel(template.get("description", ""))
        flow.setObjectName("TemplateFlow")
        flow.setWordWrap(True)
        texts.addWidget(name)
        texts.addWidget(flow)
        layout.addLayout(texts, 1)
        open_button = QPushButton("Crear")
        open_button.setObjectName("GhostButton")
        open_button.setCursor(Qt.PointingHandCursor)
        open_button.clicked.connect(lambda _=False, t=template["id"]: self.open_template(t))
        layout.addWidget(open_button, 0, Qt.AlignVCenter)
        return row

    def _refresh_start_icons(self) -> None:
        for card in getattr(self, "start_cards", {}).values():
            badge = card.findChild(QLabel, "StartCardIcon")
            if badge is not None:
                name = badge.property("icon_name")
                badge.setPixmap(make_icon(name, style.theme().primary, size=20).pixmap(20, 20))

    def _build_canvas_toolbar(self) -> QWidget:
        bar = QWidget()
        self.canvas_toolbar = bar
        bar.setObjectName("CanvasToolbar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        bar.setFixedHeight(38)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 0, 10, 0)
        layout.setSpacing(4)
        self._canvas_tool_buttons: list[tuple[QToolButton, str, str]] = []

        def tool(icon_name: str, text: str, tooltip: str, callback, role: str = "normal"):
            button = QToolButton()
            button.setText(text)
            button.setToolTip(tooltip)
            button.setIconSize(QSize(16, 16))
            button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon if text else Qt.ToolButtonIconOnly)
            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(callback)
            layout.addWidget(button)
            self._canvas_tool_buttons.append((button, icon_name, role))
            return button

        tool("fit", "Ajustar", "Ajustar el flujo a la vista (Ctrl+0)", self._fit_active_view)
        zoom_out = tool("zoom_out", "", "Alejar (Ctrl + rueda)", lambda: self._zoom_active(1 / 1.2))
        zoom_out.setObjectName("IconTool")
        zoom_out.setFixedSize(30, 28)
        zoom_in = tool("zoom_in", "", "Acercar (Ctrl + rueda)", lambda: self._zoom_active(1.2))
        zoom_in.setObjectName("IconTool")
        zoom_in.setFixedSize(30, 28)
        layout.addSpacing(4)
        layout.addWidget(_v_divider())
        layout.addSpacing(4)
        tool("play", "Ejecutar nodo", "Ejecuta el nodo seleccionado y lo que necesita", self._run_selected)
        delete_btn = tool("trash", "Eliminar", "Elimina los nodos o conexiones seleccionados (Supr)",
                          self._delete_selection, role="danger")
        delete_btn.setObjectName("DangerButton")
        layout.addStretch(1)
        self.snap_button = tool(
            "grid", "Cuadrícula", "Muestra la cuadrícula y ajusta los nodos a ella al moverlos",
            self._toggle_snap, role="grid",
        )
        self.snap_button.setCheckable(True)
        self.snap_button.setChecked(True)
        self._refresh_toolbar_icons()
        return bar

    def _refresh_toolbar_icons(self) -> None:
        t = style.theme()
        for button, icon_name, role in getattr(self, "_canvas_tool_buttons", []):
            active_color = t.danger if role == "danger" else None
            checked_color = t.primary if role == "grid" else None
            button.setIcon(make_icon(icon_name, t.text, active_color=active_color, checked_color=checked_color))

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(320)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = PanelHeader("", ["Parámetros", "Proyecto (.qmlflow)"])
        self.right_selector = header.selector
        layout.addWidget(header)
        stack = QStackedWidget()
        self.settings = SettingsPanel(None)
        self.flow_source = FlowSourcePanel()
        stack.addWidget(self.settings)
        stack.addWidget(self.flow_source)
        header.selector.currentIndexChanged.connect(stack.setCurrentIndex)
        layout.addWidget(stack, 1)
        return panel

    def _build_status_bar(self) -> None:
        bar = self.statusBar()
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        self.status_label = QLabel("")
        bar.addPermanentWidget(self.status_label)
        bar.addPermanentWidget(self.progress)

        segment = QWidget()
        seg_layout = QHBoxLayout(segment)
        seg_layout.setContentsMargins(4, 2, 6, 2)
        seg_layout.setSpacing(0)
        group = QButtonGroup(self)
        self.theme_buttons: dict[str, QToolButton] = {}
        for name, label, tooltip, obj_name in (
            ("light", "☀  Claro", "Tema claro", "ThemeSegmentLeft"),
            ("dark", "☾  Oscuro", "Tema oscuro", "ThemeSegmentRight"),
        ):
            button = QToolButton()
            button.setObjectName(obj_name)
            button.setText(label)
            button.setToolTip(tooltip)
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.setChecked(style.theme().name == name)
            button.clicked.connect(lambda _=False, n=name: self.apply_theme(n))
            group.addButton(button)
            self.theme_buttons[name] = button
            seg_layout.addWidget(button)
        bar.addPermanentWidget(segment)

    # ------------------------------------------------------------------ menus
    def _file_menu(self, menu: QMenu) -> None:
        self._shortcut(
            menu.addAction("Nuevo proyecto", lambda: self.open_template("clasificacion-qml")),
            QKeySequence.New,
        )
        new_menu = menu.addMenu("Nuevo desde plantilla")
        for template in WorkflowController.templates():
            action = new_menu.addAction(template["name"])
            action.setToolTip(template["description"])
            action.triggered.connect(lambda _=False, t=template["id"]: self._new_from_template(t))
        menu.addAction("Proyecto vacío", self._new_empty)
        menu.addSeparator()
        self._shortcut(menu.addAction("Abrir…", self._open), QKeySequence.Open)
        self._shortcut(menu.addAction("Guardar", self._save), QKeySequence.Save)
        self._shortcut(menu.addAction("Guardar como…", self._save_as), QKeySequence.SaveAs)
        menu.addSeparator()
        self._shortcut(menu.addAction("Cerrar proyecto", self._close_current_project), QKeySequence.Close)
        menu.addAction("Cerrar todos los proyectos", self.close_all_projects)
        menu.addSeparator()
        self._shortcut(menu.addAction("Salir", self.close), QKeySequence.Quit)

    def _edit_menu(self, menu: QMenu) -> None:
        menu.addAction("Eliminar selección", self._delete_selection)
        menu.addAction("Seleccionar todo", self._select_all)
        menu.addAction("Renombrar nodo…", self._rename_selected)

    def _view_menu(self, menu: QMenu) -> None:
        # Filled once the panels exist (see _build_view_menu_actions).
        self.view_menu = menu

    def _build_view_menu_actions(self) -> None:
        menu = self.view_menu
        self._shortcut(menu.addAction("Ajustar el flujo a la vista", self._fit_active_view), "Ctrl+0")
        menu.addSeparator()
        menu.addSection("Paneles")
        self.panel_actions = {}
        for key, label, widget, shortcut in (
                ("nodes", "Nodos", self.palette_widget, "Ctrl+1"),
                ("right", "Parámetros / Proyecto", self.right_panel, "Ctrl+2"),
                ("chart", "Resultados: accuracy y métricas", self.chart_panel, "Ctrl+3"),
                ("detail", "Resultados: curvas, matriz y registro", self.detail_panel, "Ctrl+4"),
                ("toolbar", "Barra de herramientas del lienzo", self.canvas_toolbar, None)):
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(True)
            action.toggled.connect(lambda visible, w=widget: self._set_panel_visible(w, visible))
            if shortcut:
                self._shortcut(action, shortcut)
            self.panel_actions[key] = action
        menu.addSeparator()
        content = menu.addMenu("Contenido de los paneles")
        for panel, title in ((self.chart_panel, "Abajo izquierda"), (self.detail_panel, "Abajo derecha"),
                             (self.right_panel, "Derecha")):
            selector = self.right_selector if panel is self.right_panel else panel.header.selector
            sub = content.addMenu(title)
            for index in range(selector.count()):
                sub.addAction(selector.itemText(index), lambda s=selector, i=index: s.setCurrentIndex(i))
        menu.addAction("Restablecer la disposición", self.reset_layout)
        menu.addSeparator()
        menu.addSection("Tema")
        menu.addAction("Tema oscuro", lambda: self.apply_theme("dark"))
        menu.addAction("Tema claro", lambda: self.apply_theme("light"))
        menu.addSeparator()
        menu.addAction("Limpiar métricas y gráficas", self.clear_results)

    def _set_panel_visible(self, widget: QWidget, visible: bool) -> None:
        if widget is self.canvas_toolbar:
            self._sync_workspace_chrome()
            return
        widget.setVisible(visible)
        self._sync_workspace_chrome()

    def _sync_workspace_chrome(self) -> None:
        """Show the canvas toolbar and the results area only while a project is open.

        Without a project the start page takes the whole centre column, so it is
        not squeezed above two empty result panels. The «Ver» menu choices are
        kept and applied again when a project is opened.
        """
        has_project = self._active_session is not None
        actions = getattr(self, "panel_actions", {})
        toolbar_wanted = actions["toolbar"].isChecked() if "toolbar" in actions else True
        self.canvas_toolbar.setVisible(has_project and toolbar_wanted)
        # Hide the whole bottom area when both result panels are hidden.
        results_wanted = not (self.chart_panel.isHidden() and self.detail_panel.isHidden())
        self.bottom.setVisible(has_project and results_wanted)

    def reset_layout(self) -> None:
        for action in self.panel_actions.values():
            action.setChecked(True)
        self.main_splitter.setSizes([260, 820, 360])
        self.centre.setSizes([540, 300])
        self.bottom.setSizes([410, 410])
        self.chart_panel.header.selector.setCurrentIndex(0)
        self.detail_panel.header.selector.setCurrentIndex(0)
        self.right_selector.setCurrentIndex(0)

    def clear_results(self) -> None:
        """Clear the metrics and charts of the bottom panels (results stay cached in the engine)."""
        self._set_report(None)
        self.statusBar().showMessage("Métricas y gráficas limpiadas.", 4000)

    def _help_menu(self, menu: QMenu) -> None:
        menu.addAction("Cómo se usa", self._show_help)

    def _shortcut(self, action: QAction, key) -> None:
        action.setShortcut(key)
        self.addAction(action)

    # ------------------------------------------------------------------ project tabs
    # Project commands go to the WorkspaceController; the view reacts to its events.
    def _session_for(self, controller: WorkflowController | None) -> ProjectSession | None:
        return next((s for s in self._sessions if s.controller is controller), None)

    def open_template(self, template_id: str) -> ProjectSession:
        return self._session_for(self.workspace.new_from_template(template_id))

    def open_empty_project(self, name: str = "Proyecto") -> ProjectSession:
        return self._session_for(self.workspace.new_project(name))

    def open_project(self, path: str | Path) -> ProjectSession:
        return self._session_for(self.workspace.open(path))

    def close_project(self, index: int | None = None, *, force: bool = False) -> bool:
        if index is None:
            index = self.project_tabs.currentIndex()
        if index < 0 or index >= len(self._sessions):
            return True
        controller = self._sessions[index].controller
        if not (force or not controller.dirty or self._confirm_discard([controller])):
            return False
        return self.workspace.close(controller, discard=True)

    def close_other_projects(self, keep_index: int) -> None:
        if keep_index < 0 or keep_index >= len(self._sessions):
            return
        keep = self._sessions[keep_index].controller
        for controller in self.workspace.projects:
            if controller is not keep and not self.close_project(self.workspace.index_of(controller)):
                break

    def close_all_projects(self, *, force: bool = False) -> bool:
        if not force and not self._confirm_discard(self.workspace.unsaved()):
            return False
        return self.workspace.close_all(discard=True)

    def _on_workspace_event(self, event: str, payload: dict) -> None:
        if event == "project_added":
            self._add_session(payload["controller"], payload["index"])
        elif event == "project_removed":
            self._remove_session(payload["index"])
        elif event == "project_moved":
            # The tab bar already moved the tab (drag); keep the session list in step.
            session = self._sessions.pop(payload["source"])
            self._sessions.insert(payload["target"], session)
        elif event == "active_changed":
            session = self._session_for(payload["controller"])
            if session is not None:
                index = self._sessions.index(session)
                if self.project_tabs.currentIndex() != index:
                    self.project_tabs.blockSignals(True)
                    self.project_tabs.setCurrentIndex(index)
                    self.project_tabs.blockSignals(False)
            self._activate_session(session)

    def _add_session(self, controller: WorkflowController, index: int) -> None:
        scene = WorkflowScene(controller, self)
        view = WorkflowView(scene)
        session = ProjectSession(controller=controller, scene=scene, view=view)
        slot = lambda s=session: self._on_session_selection_changed(s)
        session.selection_slot = slot
        scene.selectionChanged.connect(slot)
        scene.node_activated.connect(lambda nid, s=session: self._activate_node(nid, s))
        scene.message.connect(lambda text: self.statusBar().showMessage(text, 8000))
        controller.subscribe(lambda ev, pl, s=session: self._on_session_event(s, ev, pl))
        # The workflow was loaded before the view subscribed: draw it now.
        scene.rebuild()
        view.fit_all()
        self._canvas_stack.addWidget(view)
        self._sessions.insert(index, session)
        self.project_tabs.blockSignals(True)
        self.project_tabs.insertTab(index, session.display_name())
        self.project_tabs.blockSignals(False)
        self._update_tab_appearance(index)

    def _remove_session(self, index: int) -> None:
        session = self._sessions.pop(index)
        if not session.closed:
            session.closed = True
            self._disconnect_selection(session)
        self.project_tabs.blockSignals(True)
        self.project_tabs.removeTab(index)
        self.project_tabs.blockSignals(False)
        self._canvas_stack.removeWidget(session.view)
        session.view.deleteLater()

    def _on_tab_changed(self, index: int) -> None:
        if 0 <= index < len(self._sessions):
            self.workspace.activate(self._sessions[index].controller)

    def _on_tab_close_requested(self, index: int) -> None:
        self.close_project(index)

    def _on_tab_moved(self, from_idx: int, to_idx: int) -> None:
        self.workspace.move(from_idx, to_idx)

    def _show_tab_context_menu(self, pos: QPoint) -> None:
        idx = self.project_tabs.tabAt(pos)
        if idx < 0:
            return
        menu = QMenu(self)
        close_one = menu.addAction("Cerrar")
        close_others = menu.addAction("Cerrar otros")
        close_others.setEnabled(len(self._sessions) > 1)
        close_all = menu.addAction("Cerrar todos")
        chosen = menu.exec(self.project_tabs.mapToGlobal(pos))
        if chosen == close_one:
            self.close_project(idx)
        elif chosen == close_others:
            self.close_other_projects(idx)
        elif chosen == close_all:
            self.close_all_projects()

    def _update_tab_appearance(self, index: int) -> None:
        if not (0 <= index < len(self._sessions)):
            return
        session = self._sessions[index]
        prefix = "● " if session.controller.is_running else ""
        star = "*" if session.controller.dirty else ""
        self.project_tabs.setTabText(index, f"{prefix}{session.display_name()}{star}")
        tip = str(session.controller.path) if session.controller.path else "Proyecto sin guardar"
        self.project_tabs.setTabToolTip(index, tip)

    def _update_session_tab(self, session: ProjectSession) -> None:
        if session in self._sessions:
            self._update_tab_appearance(self._sessions.index(session))

    def _activate_session(self, session: ProjectSession | None) -> None:
        self._active_session = session
        has_project = session is not None
        self.save_button.setEnabled(has_project)
        self.run_button.setEnabled(has_project)
        self.canvas_toolbar.setEnabled(has_project)
        self._sync_workspace_chrome()

        if session is None:
            self._canvas_stack.setCurrentWidget(self._empty_workspace)
            self.settings.set_controller(None)
            self.flow_source.show_workflow(None)
            self.chart_panel.show_report(None)
            self.detail_panel.show_report(None)
            self.log.clear()
            self.progress.setVisible(False)
            self.progress.setValue(0)
            self.status_label.setText("")
            self.run_button.setText("▶  Ejecutar flujo")
            self.run_button.setProperty("running", False)
            self.run_button.setProperty("cancelling", False)
            self.run_button.style().unpolish(self.run_button)
            self.run_button.style().polish(self.run_button)
            self._update_title()
            return

        self._canvas_stack.setCurrentWidget(session.view)
        self.settings.set_controller(session.controller)
        selected = session.scene.selected_node_ids()
        self.settings.show_node(selected[0] if len(selected) == 1 else None)
        self.flow_source.show_workflow(session.controller.workflow)
        self.chart_panel.show_report(session.current_report)
        self.detail_panel.show_report(session.current_report)
        self.log.setPlainText("\n".join(session.log_lines))
        self.snap_button.blockSignals(True)
        self.snap_button.setChecked(session.scene.snap)
        self.snap_button.blockSignals(False)
        if session.controller.is_cancelling:
            self._set_cancelling()
        elif session.controller.is_running:
            self._set_running(True)
            self.progress.setValue(session.progress_value)
            if session.status_text:
                self.status_label.setText(session.status_text)
        else:
            self._set_running(False)
        self._update_title()

    # ------------------------------------------------------------------ controller events
    def _on_session_event(self, session: ProjectSession, event: str, payload: dict) -> None:
        if session.closed:
            return
        is_active = session is self._active_session
        if event == "workflow_reset":
            session.scene.rebuild()
            session.view.fit_all()
            session.current_report = None
            if is_active:
                self.settings.show_node(None)
                self.flow_source.show_workflow(session.controller.workflow)
                self._set_report(None)
                self._update_title()
            self._update_session_tab(session)
        elif event == "workflow_changed":
            if payload.get("kind") != "node_moved":
                session.scene.rebuild()
                if is_active:
                    if self.settings.node_id not in session.controller.workflow.nodes:
                        self.settings.show_node(None)
                    else:
                        self.settings.refresh_estimate(delay_ms=100)
            if is_active:
                self.flow_source.show_workflow(session.controller.workflow)
            self._update_session_tab(session)
        elif event == "node_state":
            item = session.scene.nodes.get(payload["node_id"])
            if item is not None:
                item.set_state(payload["state"])
            if payload.get("error"):
                self._append_log_for(session, payload["node_id"], f"ERROR: {payload['error']}")
        elif event == "node_progress":
            item = session.scene.nodes.get(payload["node_id"])
            if item is not None:
                item.set_progress(payload["fraction"], payload["message"])
            session.progress_value = int(payload["fraction"] * 100)
            if not session.controller.is_cancelling and payload.get("message"):
                session.status_text = f"Ejecutando… · {payload['message']}"
            if is_active:
                self.progress.setValue(session.progress_value)
                if not session.controller.is_cancelling and payload.get("message"):
                    self.status_label.setText(session.status_text)
        elif event == "log":
            self._append_log_for(session, payload.get("node_id"), payload["message"])
        elif event == "run_started":
            session.progress_value = 0
            session.status_text = "Ejecutando…"
            if is_active:
                self._set_running(True)
            self._append_log_for(session, None, "— Ejecución iniciada —")
            self._update_session_tab(session)
        elif event == "run_cancelling":
            session.status_text = "Deteniendo…"
            if is_active:
                self._set_cancelling()
        elif event == "run_finished":
            session.progress_value = 0
            session.status_text = ""
            states = payload.get("states", {})
            summary = ", ".join(
                f"{self._title_in(session, n)}: {STATE_LABELS.get(s, s)}" for n, s in states.items()
            )
            self._append_log_for(session, None, f"— Ejecución terminada — {summary}")
            report = session.controller.final_report(states)
            if report is not None:
                session.current_report = report
                if is_active:
                    self._set_report(report)
            if is_active:
                self._set_running(False)
            self._update_session_tab(session)
        elif event == "dirty":
            self._update_session_tab(session)
            if is_active:
                self._update_title()

    def _set_report(self, report) -> None:
        if self._active_session is not None:
            self._active_session.current_report = report
        self.chart_panel.show_report(report)
        self.detail_panel.show_report(report)

    def _title_in(self, session: ProjectSession, node_id: str | None) -> str:
        node = session.controller.workflow.nodes.get(node_id) if node_id else None
        return node.display_title if node else ""

    def _append_log_for(self, session: ProjectSession, node_id: str | None, message: str) -> None:
        prefix = f"[{self._title_in(session, node_id)}] " if node_id else ""
        line = prefix + message
        session.log_lines.append(line)
        if session is self._active_session:
            self.log.appendPlainText(line)

    def _set_running(self, running: bool) -> None:
        self.run_button.setEnabled(self._active_session is not None)
        self.run_button.setText("■  Cancelar" if running else "▶  Ejecutar flujo")
        self.run_button.setProperty("running", running)
        self.run_button.setProperty("cancelling", False)
        self.run_button.style().unpolish(self.run_button)
        self.run_button.style().polish(self.run_button)
        self.progress.setVisible(running)
        self.progress.setValue(0)
        self.status_label.setText("Ejecutando…" if running else "")
        self.settings.apply_button.setEnabled(not running and self.settings.node_id is not None)

    def _set_cancelling(self) -> None:
        self.run_button.setEnabled(False)
        self.run_button.setText("⏳  Deteniendo…")
        self.run_button.setProperty("cancelling", True)
        self.run_button.style().unpolish(self.run_button)
        self.run_button.style().polish(self.run_button)
        self.status_label.setText("Deteniendo…")

    def _update_title(self) -> None:
        if self._active_session is None:
            self.project_label.setText("Sin proyecto")
            self.setWindowTitle("QML Workbench")
            return
        name = self._active_session.display_name()
        star = "*" if self._active_session.controller.dirty else ""
        self.project_label.setText(f"{name}{star}")
        self.setWindowTitle(f"{star}{name} — QML Workbench")

    # ------------------------------------------------------------------ actions
    def _fit_active_view(self) -> None:
        if self.view is not None:
            self.view.fit_all()

    def _zoom_active(self, factor: float) -> None:
        if self.view is not None:
            self.view.zoom(factor)

    def _delete_selection(self) -> None:
        if self.scene is not None:
            self.scene.delete_selection()

    def _select_all(self) -> None:
        if self.scene is not None:
            for node in self.scene.nodes.values():
                node.setSelected(True)

    def _run_or_cancel(self) -> None:
        if self.controller is None:
            return
        if self.controller.is_running:
            self._set_cancelling()
            self.controller.cancel()
        else:
            self.controller.run()

    def _toggle_snap(self) -> None:
        if self.scene is None or self.view is None:
            return
        enabled = self.snap_button.isChecked()
        self.scene.set_grid_enabled(enabled)
        self.view.viewport().update()
        msg = "Cuadrícula y ajuste a rejilla activados" if enabled else "Cuadrícula y ajuste a rejilla desactivados"
        self.statusBar().showMessage(msg, 3000)

    def _on_session_selection_changed(self, session: ProjectSession) -> None:
        if self._closed or session.closed or session is not self._active_session:
            return
        try:
            selected = session.scene.selected_node_ids()
        except RuntimeError:
            return
        self.settings.show_node(selected[0] if len(selected) == 1 else None)
        if len(selected) == 1:
            report = session.controller.report(selected[0])
            if report is not None:
                self._set_report(report)

    def _activate_node(self, node_id: str, session: ProjectSession | None = None) -> None:
        target = session or self._active_session
        if target is None:
            return
        report = target.controller.report(node_id)
        if report is not None:
            window = ResultsWindow(report, self)
            window.setModal(False)
            window.show()
            self._results_windows.append(window)
        else:
            target.scene.clearSelection()
            target.scene.nodes[node_id].setSelected(True)

    def _add_at_center(self, type_id: str) -> None:
        if self.view is None or self.controller is None:
            self.statusBar().showMessage("Abre o crea un proyecto primero.", 4000)
            return
        center = self.view.mapToScene(self.view.viewport().rect().center())
        try:
            self.controller.add_node(type_id, (center.x() - 100, center.y() - 40))
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(str(exc), 8000)

    def _run_selected(self) -> None:
        if self.scene is None or self.controller is None:
            return
        selected = self.scene.selected_node_ids()
        if selected:
            self.controller.run(selected)
        else:
            self.statusBar().showMessage("Selecciona un nodo.", 5000)

    def _rename_selected(self) -> None:
        if self.scene is None or self.controller is None:
            return
        selected = self.scene.selected_node_ids()
        if len(selected) != 1:
            self.statusBar().showMessage("Selecciona un nodo.", 5000)
            return
        node = self.controller.workflow.nodes[selected[0]]
        title, ok = QInputDialog.getText(self, "Renombrar nodo", "Nombre:", text=node.display_title)
        if ok:
            self.controller.rename_node(selected[0], title.strip() or None)

    def _show_help(self) -> None:
        QMessageBox.information(self, "Cómo se usa", (
            "• Arrastra una ficha del panel «Nodos» al lienzo o haz doble clic en ella.\n"
            "• Conecta arrastrando de una salida (derecha) a una entrada (izquierda); "
            "solo se aceptan tipos compatibles.\n"
            "• Selecciona un nodo para editar sus parámetros a la derecha; los cambios válidos se aplican al momento.\n"
            "• «Ejecutar flujo» (F5) ejecuta lo que ha cambiado; los resultados aparecen abajo.\n"
            "• Doble clic en «Resultados» abre el informe completo."))

    def _confirm_discard(self, controllers: list[WorkflowController]) -> bool:
        """Ask the user whether to discard unsaved changes (True when there are none)."""
        dirty = [c for c in controllers if c.dirty]
        if not dirty:
            return True
        if len(dirty) == 1:
            text = f"«{dirty[0].display_name}» tiene cambios sin guardar. ¿Descartarlos?"
        else:
            bullets = "\n".join(f"• {c.display_name}" for c in dirty)
            text = f"Los siguientes proyectos tienen cambios sin guardar:\n{bullets}\n\n¿Descartarlos?"
        answer = QMessageBox.question(self, "Cambios sin guardar", text, QMessageBox.Discard | QMessageBox.Cancel)
        return answer == QMessageBox.Discard

    def _new_from_template(self, template_id: str) -> None:
        self.open_template(template_id)

    def _new_empty(self) -> None:
        name, ok = QInputDialog.getText(self, "Proyecto vacío", "Nombre del proyecto:", text="Proyecto")
        if ok:
            self.open_empty_project(name.strip() or "Proyecto")

    def _open(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Abrir proyectos", "", "Flujos QML (*.qmlflow)")
        for path in paths:
            try:
                self.open_project(path)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "No se pudo abrir", str(exc))

    def _close_current_project(self) -> None:
        self.close_project()

    def _save(self) -> None:
        if self.controller is None:
            return
        if self.controller.path is None:
            self._save_as()
        else:
            saved = self.controller.save()
            self.statusBar().showMessage(f"Guardado en {saved}", 5000)

    def _save_as(self) -> None:
        if self.controller is None or self._active_session is None:
            return
        suggested = str(self.controller.path) if self.controller.path else f"{self._active_session.display_name()}.qmlflow"
        path, _ = QFileDialog.getSaveFileName(self, "Guardar proyecto", suggested, "Flujos QML (*.qmlflow)")
        if path:
            saved = self.controller.save(Path(path))
            self.statusBar().showMessage(f"Guardado en {saved}", 5000)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_F5:
            self._run_or_cancel()
        elif event.key() == Qt.Key_Escape and self.controller is not None and self.controller.is_running:
            self._run_or_cancel()
        else:
            super().keyPressEvent(event)

    @staticmethod
    def _disconnect_selection(session: ProjectSession) -> None:
        if session.selection_slot is None:
            return
        slot = session.selection_slot
        session.selection_slot = None
        try:
            session.scene.selectionChanged.disconnect(slot)
        except (RuntimeError, TypeError):
            pass

    def closeEvent(self, event) -> None:
        if self._closed:
            event.accept()
            return
        if not self._confirm_discard(self.workspace.unsaved()):
            event.ignore()
            return
        self.workspace.shutdown()
        for session in list(self._sessions):
            session.closed = True
            self._disconnect_selection(session)
        self.settings.shutdown()
        self._closed = True
        event.accept()
