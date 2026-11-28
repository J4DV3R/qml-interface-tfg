"""Results window: metrics, baselines, curves, confusion matrices and configuration."""

from __future__ import annotations

import json

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (QDialog, QHeaderView, QLabel, QPlainTextEdit, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from ..model.data import EvaluationReport
from . import style
from .panels import _style_axes
from .style import mono_font

try:
    from src.runtime_estimation import format_count, format_duration
except Exception:  # pragma: no cover
    format_count = str
    format_duration = lambda s: f"{s:.1f} s"

SPLIT_LABELS = {"train": "Entrenamiento", "validation": "Validación", "test": "Test"}
METRIC_LABELS = {"accuracy": "Accuracy", "balanced_accuracy": "Accuracy balanceada", "precision": "Precisión",
                 "recall": "Recall", "f1": "F1", "mse": "MSE", "support": "Muestras"}


def _table(rows: list[list[str]], header: list[str]) -> QTableWidget:
    table = QTableWidget(len(rows), len(header))
    table.setHorizontalHeaderLabels(header)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            table.setItem(i, j, QTableWidgetItem(value))
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(30)
    table.setAlternatingRowColors(True)
    table.setEditTriggers(QTableWidget.NoEditTriggers)
    return table


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}".replace(".", ",")
    return str(value)


class ResultsWindow(QDialog):
    def __init__(self, report: EvaluationReport, parent=None):
        super().__init__(parent)
        self.report = report
        self.setWindowTitle(f"Resultados — {report.title}")
        self.resize(920, 660)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        tabs.addTab(self._summary(report), "Resumen")
        tabs.addTab(self._curves(report), "Curvas")
        tabs.addTab(self._confusion(report), "Matriz de confusión")
        config = QPlainTextEdit(json.dumps(report.configuration, indent=2, ensure_ascii=False, default=str))
        config.setReadOnly(True)
        config.setFont(mono_font(9))
        config.setViewportMargins(8, 8, 8, 8)
        tabs.addTab(config, "Configuración")

    def refresh_theme(self) -> None:
        self._draw_curves(self.report)

    def _summary(self, report: EvaluationReport) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        splits = list(report.metrics)
        names = list(next(iter(report.metrics.values())).keys())
        rows = [[METRIC_LABELS.get(n, n), *[_fmt(report.metrics[s][n]) for s in splits]] for n in names]
        layout.addWidget(QLabel("<b>Métricas del checkpoint (elegido con validation; test evaluado una vez)</b>"))
        layout.addWidget(_table(rows, ["Métrica", *[SPLIT_LABELS.get(s, s) for s in splits]]))
        if report.baselines:
            layout.addWidget(QLabel("<b>Baselines clásicas (accuracy)</b>"))
            rows = [[name, *[_fmt(values[s]) for s in splits]] for name, values in report.baselines.items()]
            rows.insert(0, ["Modelo QML", *[_fmt(report.metrics[s]["accuracy"]) for s in splits]])
            layout.addWidget(_table(rows, ["Modelo", *[SPLIT_LABELS.get(s, s) for s in splits]]))
        checkpoint = report.configuration.get("checkpoint", {})
        cost = report.configuration.get("cost", {})
        est_s = cost.get("estimated_seconds")
        est_part = f" (estimado: {format_duration(est_s)})" if isinstance(est_s, (int, float)) else ""
        info = (f"Checkpoint en el paso {checkpoint.get('step')} de {checkpoint.get('steps_completed')} "
                f"({checkpoint.get('stop_reason')}). Circuitos de optimización: "
                f"{format_count(cost['optimization_circuits']) if 'optimization_circuits' in cost else '—'}. "
                f"Tiempo real: {format_duration(cost.get('elapsed_seconds', 0))}{est_part}.")
        hw = cost.get("hardware_estimate")
        if isinstance(hw, dict):
            info += (
                f"\nHardware Ona (supuestos): entrenamiento ~{format_duration(hw.get('training_batched_seconds', 0))} "
                f"con lotes (sin lotes {format_duration(hw.get('training_unbatched_seconds', 0))}) · "
                f"inferencia H1 ~{format_duration(hw.get('inference_batched_seconds', 0))}."
            )
        label = QLabel(info)
        label.setWordWrap(True)
        layout.addWidget(label)
        for note in report.notes:
            note_label = QLabel(f"⚠  {note}")
            note_label.setObjectName("WarningBanner")
            note_label.setWordWrap(True)
            layout.addWidget(note_label)
        return widget

    def _curves(self, report: EvaluationReport) -> QWidget:
        self._curves_figure = Figure(figsize=(8, 5), layout="tight")
        self._curves_canvas = FigureCanvasQTAgg(self._curves_figure)
        self._draw_curves(report)
        return self._curves_canvas

    def _draw_curves(self, report: EvaluationReport) -> None:
        t = style.theme()
        self._curves_figure.clear()
        self._curves_figure.set_facecolor(t.background)
        steps = report.curves.get("step", [])

        ax1 = self._curves_figure.add_subplot(1, 2, 1)
        _style_axes(ax1, t)
        if any(v is not None for v in report.curves.get("train_loss", [])):
            ax1.plot(steps, report.curves["train_loss"], label="Train", color="#4FC3F7", linewidth=1.8)
        ax1.plot(steps, report.curves.get("validation_loss", []), label="Validation", color="#B388FF", linewidth=1.8)
        checkpoint = report.configuration.get("checkpoint", {}).get("step")
        if checkpoint is not None:
            ax1.axvline(checkpoint, color=t.text_secondary, linestyle="--", linewidth=1, label="Checkpoint")
        ax1.set_xlabel("Paso")
        ax1.set_ylabel("Pérdida (MSE)")
        legend = ax1.legend(frameon=False, fontsize=8.5)
        for text in legend.get_texts():
            text.set_color(t.text)

        ax2 = self._curves_figure.add_subplot(1, 2, 2)
        _style_axes(ax2, t)
        ax2.plot(steps, report.curves.get("validation_accuracy", []), color="#81C784", linewidth=1.8)
        ax2.set_xlabel("Paso")
        ax2.set_ylabel("Accuracy de validation")

        self._curves_canvas.draw_idle()

    def _confusion(self, report: EvaluationReport) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        for split, c in report.confusion.items():
            layout.addWidget(QLabel(f"<b>{SPLIT_LABELS.get(split, split)}</b>"))
            rows = [["Real +1", str(c["tp"]), str(c["fn"])], ["Real −1", str(c["fp"]), str(c["tn"])]]
            table = _table(rows, ["", "Predicho +1", "Predicho −1"])
            table.setMaximumHeight(104)
            layout.addWidget(table)
        layout.addStretch(1)
        return widget
