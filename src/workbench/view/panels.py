"""Panels of the composer-style layout: headers, operation tiles and result views."""

from __future__ import annotations

import json

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPlainTextEdit, QScrollArea, QSizePolicy, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from ..controller import WorkflowController
from ..model.data import EvaluationReport
from . import style
from .style import CATEGORY_COLORS, mono_font, node_code

NODE_MIME = "application/x-qml-workbench-node"
SPLIT_LABELS = {"train": "Entrenamiento", "validation": "Validación", "test": "Test"}
METRIC_LABELS = {"accuracy": "Accuracy", "balanced_accuracy": "Accuracy balanceada", "precision": "Precisión",
                 "recall": "Recall", "f1": "F1", "mse": "MSE", "support": "Muestras"}


def _tight_layout(figure: Figure) -> None:
    """``tight_layout`` that tolerates a hidden (zero-sized) canvas.

    The results area is hidden while no project is open; matplotlib then sees a
    degenerate figure and ``tight_layout`` raises ``LinAlgError``. The layout is
    recomputed on the next draw once the panel has a real size.
    """
    width, height = figure.get_size_inches()
    if width <= 0.05 or height <= 0.05:
        return
    try:
        figure.tight_layout(pad=1.2)
    except (ValueError, np.linalg.LinAlgError):
        pass


def fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}".replace(".", ",")
    return str(value)


class PanelHeader(QWidget):
    """Title (or selector) on the left, small tool buttons on the right."""

    def __init__(self, title: str, choices: list[str] | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("PanelHeader")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFixedHeight(38)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 8, 0)
        layout.setSpacing(6)
        if choices:
            self.selector = QComboBox()
            self.selector.addItems(choices)
            self.selector.setCursor(Qt.PointingHandCursor)
            layout.addWidget(self.selector)
        else:
            self.selector = None
            layout.addWidget(QLabel(title))
        layout.addStretch(1)
        self._tools = layout

    def add_tool(self, text: str, tooltip: str, callback) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setToolTip(tooltip)
        button.setCursor(Qt.PointingHandCursor)
        button.clicked.connect(callback)
        self._tools.addWidget(button)
        return button


class Tile(QToolButton):
    """Coloured operation badge; drag it onto the canvas or double-click it."""

    def __init__(self, entry: dict, parent=None):
        super().__init__(parent)
        self.type_id = entry["type_id"]
        self.setObjectName("Tile")
        self.setText(node_code(self.type_id))
        self.setFixedSize(40, 34)
        self.setToolTip(f"<b>{entry['title']}</b><br>{entry['description']}")
        color = CATEGORY_COLORS.get(entry["category"])
        if color is not None:
            self.setStyleSheet(f"QToolButton#Tile {{ background: {color.name()}; border-radius: 7px; }}"
                               f"QToolButton#Tile:hover {{ background: {color.lighter(115).name()}; border-radius: 7px; }}")
        self._press = None

    def mousePressEvent(self, event) -> None:
        self._press = event.position()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._press is not None and (event.position() - self._press).manhattanLength() > 6:
            mime = QMimeData()
            mime.setData(NODE_MIME, self.type_id.encode("utf-8"))
            drag = QDrag(self)
            drag.setMimeData(mime)
            drag.setPixmap(self.grab())
            self._press = None
            drag.exec(Qt.CopyAction)
            self.setDown(False)
            return
        super().mouseMoveEvent(event)


class NodePaletteCard(QFrame):
    """Interactive node card in the left palette: drag or double-click anywhere on the card."""

    double_clicked = Signal(str)

    def __init__(self, entry: dict, parent=None):
        super().__init__(parent)
        self.type_id = entry["type_id"]
        self.setObjectName("NodeCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip(entry["description"])
        self._press = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 7, 8, 7)
        layout.setSpacing(10)

        self.tile = Tile(entry)
        self.tile.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        layout.addWidget(self.tile, 0, Qt.AlignTop)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)
        title = QLabel(entry["title"])
        title.setObjectName("NodeCardTitle")
        title.setWordWrap(True)
        title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        title.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        desc = QLabel(_short(entry["description"], limit=54))
        desc.setObjectName("NodeCardDesc")
        desc.setWordWrap(True)
        desc.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        desc.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        text_col.addWidget(title)
        text_col.addWidget(desc)
        layout.addLayout(text_col, 1)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._press = event.position()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._press is not None and (event.position() - self._press).manhattanLength() > 6:
            mime = QMimeData()
            mime.setData(NODE_MIME, self.type_id.encode("utf-8"))
            drag = QDrag(self)
            drag.setMimeData(mime)
            drag.setPixmap(self.grab())
            self._press = None
            drag.exec(Qt.CopyAction)
            return
        super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self.double_clicked.emit(self.type_id)


class OperationsPanel(QWidget):
    """Equivalent of the composer's «Operations»: node cards grouped by category."""

    add_requested = Signal(str)

    def __init__(self, controller: WorkflowController | None = None, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = PanelHeader("Nodos")

        self.search_box = QWidget()
        search_layout = QHBoxLayout(self.search_box)
        search_layout.setContentsMargins(10, 8, 10, 4)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Buscar nodo…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        search_layout.addWidget(self.search)
        self.search_box.setVisible(False)

        header.add_tool("Buscar", "Buscar un nodo", self._toggle_search)
        layout.addWidget(header)
        layout.addWidget(self.search_box)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        body.setMinimumWidth(0)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(10, 6, 10, 10)
        body_layout.setSpacing(4)

        self.tiles: list[tuple[Tile, dict, NodePaletteCard]] = []
        self._category_groups: list[tuple[QLabel, list[NodePaletteCard]]] = []

        categories: dict[str, list[dict]] = {}
        palette_entries = controller.palette() if controller is not None else WorkflowController.palette()
        for entry in palette_entries:
            categories.setdefault(entry["category"], []).append(entry)
        for category, entries in categories.items():
            label = QLabel(category.upper())
            label.setObjectName("CategoryLabel")
            label.setContentsMargins(4, 4, 4, 2)
            body_layout.addWidget(label)
            cards: list[NodePaletteCard] = []
            for entry in entries:
                card = NodePaletteCard(entry)
                card.double_clicked.connect(self.add_requested.emit)
                body_layout.addWidget(card)
                self.tiles.append((card.tile, entry, card))
                cards.append(card)
            self._category_groups.append((label, cards))
        body_layout.addStretch(1)
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)

        divider = QFrame()
        divider.setObjectName("HDivider")
        divider.setFrameShape(QFrame.NoFrame)
        layout.addWidget(divider)

        hint = QLabel("Arrastra una ficha al lienzo o haz doble clic.")
        hint.setObjectName("PaletteHint")
        hint.setWordWrap(True)
        hint.setContentsMargins(12, 8, 12, 10)
        layout.addWidget(hint)

    def _toggle_search(self) -> None:
        visible = not self.search_box.isVisible()
        self.search_box.setVisible(visible)
        if visible:
            self.search.setFocus()
        else:
            self.search.clear()

    def _filter(self, text: str) -> None:
        query = text.lower().strip()
        for _tile, entry, card in self.tiles:
            visible = not query or query in entry["title"].lower() or query in entry["description"].lower()
            card.setVisible(visible)
        for label, cards in self._category_groups:
            label.setVisible(any(not card.isHidden() for card in cards))


def _short(text: str, limit: int = 54) -> str:
    first = text.split(". ")[0].rstrip(".")
    return first if len(first) <= limit else first[: limit - 1].rstrip() + "…"


class _ClearableMixin:
    """Right-click anywhere in the panel offers to clear the results views.

    Subclasses (QWidgets) declare the ``clear_requested`` signal.
    """

    def _install_context_menu(self, *widgets) -> None:
        for widget in (self, *widgets):
            widget.setContextMenuPolicy(Qt.CustomContextMenu)
            widget.customContextMenuRequested.connect(
                lambda pos, w=widget: self._context_menu(w.mapToGlobal(pos)))

    def _context_menu(self, global_pos) -> None:
        from PySide6.QtWidgets import QMenu

        menu = QMenu(self)
        clear = menu.addAction("Limpiar métricas y gráficas")
        extra = self._extra_actions(menu)
        chosen = menu.exec(global_pos)
        if chosen == clear:
            self.clear_requested.emit()
        elif chosen is not None and chosen in extra:
            extra[chosen]()

    def _extra_actions(self, menu) -> dict:
        return {}


class ChartPanel(_ClearableMixin, QWidget):
    """Bottom-left panel (like «Probabilities»): accuracy chart or metrics table."""

    clear_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header = PanelHeader("", ["Accuracy por partición", "Tabla de métricas"])
        layout.addWidget(self.header)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.figure = Figure(figsize=(5, 3))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.table = QTableWidget()
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.stack.addWidget(self.canvas)
        self.stack.addWidget(self.table)
        self.header.selector.currentIndexChanged.connect(self.stack.setCurrentIndex)
        self.header.add_tool("Limpiar", "Limpiar métricas y gráficas (también con clic derecho)",
                             lambda: self.clear_requested.emit())
        self._install_context_menu(self.canvas, self.table)
        self.report: EvaluationReport | None = None
        self.show_report(None)

    def show_report(self, report: EvaluationReport | None) -> None:
        self.report = report
        self._draw_chart()
        self._fill_table()

    def _draw_chart(self) -> None:
        t = style.theme()
        self.figure.clear()
        self.figure.set_facecolor(t.background)
        ax = self.figure.add_subplot(1, 1, 1)
        _style_axes(ax, t, empty=self.report is None)
        if self.report is None:
            ax.text(0.5, 0.5, "Ejecuta el flujo para ver resultados", ha="center", va="center",
                    fontsize=9.5, color=t.text_muted, transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            splits = list(self.report.metrics)
            series = [("Modelo QML", [self.report.metrics[s]["accuracy"] for s in splits], "#B388FF")]
            colors = ["#98A2B3", "#FFB74D", "#81C784"]
            for (name, values), color in zip(self.report.baselines.items(), colors):
                series.append((name, [values[s] for s in splits], color))
            width = 0.78 / len(series)
            for i, (name, values, color) in enumerate(series):
                xs = [j + (i - (len(series) - 1) / 2) * width for j in range(len(splits))]
                ax.bar(xs, values, width * 0.9, label=name, color=color, edgecolor="none")
            ax.set_xticks(range(len(splits)))
            ax.set_xticklabels([SPLIT_LABELS.get(s, s) for s in splits])
            ax.set_ylim(0, 1.06)
            ax.set_ylabel("Accuracy")
            legend = ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01),
                               ncol=len(series))
            for text in legend.get_texts():
                text.set_color(t.text)
        _tight_layout(self.figure)
        self.canvas.draw_idle()

    def _fill_table(self) -> None:
        self.table.clear()
        if self.report is None:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            return
        splits = list(self.report.metrics)
        names = list(next(iter(self.report.metrics.values())).keys())
        self.table.setColumnCount(len(splits) + 1)
        self.table.setRowCount(len(names) + len(self.report.baselines))
        self.table.setHorizontalHeaderLabels(["Métrica", *[SPLIT_LABELS.get(s, s) for s in splits]])
        rows = [[METRIC_LABELS.get(n, n), *[fmt(self.report.metrics[s][n]) for s in splits]] for n in names]
        rows += [[f"Baseline: {n}", *[fmt(v[s]) for s in splits]] for n, v in self.report.baselines.items()]
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                self.table.setItem(i, j, QTableWidgetItem(value))


class DetailPanel(_ClearableMixin, QWidget):
    """Bottom-right panel (like «Q-sphere»): curves, confusion matrices or the log."""

    clear_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header = PanelHeader("", ["Curvas de entrenamiento", "Matriz de confusión", "Registro"])
        layout.addWidget(self.header)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.figure = Figure(figsize=(5, 3))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.confusion = QTableWidget()
        self.confusion.verticalHeader().setVisible(False)
        self.confusion.verticalHeader().setDefaultSectionSize(30)
        self.confusion.setAlternatingRowColors(True)
        self.confusion.setShowGrid(True)
        self.confusion.setEditTriggers(QTableWidget.NoEditTriggers)
        self.confusion.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setFont(mono_font(9))
        self.log.setViewportMargins(8, 6, 8, 6)
        for widget in (self.canvas, self.confusion, self.log):
            self.stack.addWidget(widget)
        self.header.selector.currentIndexChanged.connect(self.stack.setCurrentIndex)
        self.header.add_tool("Limpiar", "Limpiar métricas y gráficas (también con clic derecho)",
                             lambda: self.clear_requested.emit())
        self._install_context_menu(self.canvas, self.confusion, self.log)
        self.report: EvaluationReport | None = None
        self.show_report(None)

    def _extra_actions(self, menu) -> dict:
        clear_log = menu.addAction("Limpiar el registro")
        copy_log = menu.addAction("Copiar el registro")
        return {clear_log: self.log.clear, copy_log: lambda: (self.log.selectAll(), self.log.copy())}

    def show_report(self, report: EvaluationReport | None) -> None:
        self.report = report
        t = style.theme()
        self.figure.clear()
        self.figure.set_facecolor(t.background)
        ax = self.figure.add_subplot(1, 1, 1)
        _style_axes(ax, t, empty=report is None)
        if report is None:
            ax.text(0.5, 0.5, "Sin resultados todavía", ha="center", va="center", fontsize=9.5,
                    color=t.text_muted, transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            steps = report.curves.get("step", [])
            if any(v is not None for v in report.curves.get("train_loss", [])):
                ax.plot(steps, report.curves["train_loss"], label="Train", color="#4FC3F7", linewidth=1.8)
            ax.plot(steps, report.curves.get("validation_loss", []), label="Validation", color="#B388FF",
                    linewidth=1.8)
            checkpoint = report.configuration.get("checkpoint", {}).get("step")
            if checkpoint is not None:
                ax.axvline(checkpoint, color=t.text_secondary, linestyle="--", linewidth=1, label="Checkpoint")
            ax.set_xlabel("Paso")
            ax.set_ylabel("Pérdida (MSE)")
            legend = ax.legend(frameon=False, fontsize=8)
            for text in legend.get_texts():
                text.set_color(t.text)
        _tight_layout(self.figure)
        self.canvas.draw_idle()
        self.confusion.clear()
        if report is None:
            self.confusion.setRowCount(0)
            self.confusion.setColumnCount(0)
            return
        self.confusion.setColumnCount(5)
        self.confusion.setHorizontalHeaderLabels(["Partición", "VP", "FN", "FP", "VN"])
        self.confusion.setRowCount(len(report.confusion))
        for i, (split, c) in enumerate(report.confusion.items()):
            for j, value in enumerate([SPLIT_LABELS.get(split, split), c["tp"], c["fn"], c["fp"], c["tn"]]):
                self.confusion.setItem(i, j, QTableWidgetItem(str(value)))


class FlowSourcePanel(QPlainTextEdit):
    """Read-only view of the project file (like the composer's OpenQASM panel)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(mono_font(9))
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setViewportMargins(8, 8, 8, 8)

    def show_workflow(self, workflow) -> None:
        if workflow is None:
            self.setPlainText("")
            return
        self.setPlainText(json.dumps(workflow.to_dict(), indent=2, ensure_ascii=False))


def _style_axes(ax, t, *, empty: bool = False) -> None:
    ax.set_facecolor(t.background)
    for spine in ax.spines.values():
        spine.set_color(t.border)
    if empty:
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(False)
        return
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=t.text_secondary, labelsize=8)
    ax.yaxis.label.set_color(t.text_secondary)
    ax.xaxis.label.set_color(t.text_secondary)
    ax.grid(axis="y", color=t.border, alpha=0.4, linewidth=0.6)
    ax.set_axisbelow(True)
