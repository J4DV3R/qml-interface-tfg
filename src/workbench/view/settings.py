"""Settings form generated from a node's parameter schema."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea,
                               QSizePolicy, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from src.runtime_estimation import format_compact_count, format_count, format_duration

from ..controller import WorkflowController
from ..model.parameters import BoolParam, ChoiceParam, FloatParam, IntParam, Param, ParameterError, StringParam

INT_LIMIT = 2_000_000_000


class _Field:
    """Widget wrapper with uniform get/set for one parameter."""

    def __init__(self, param: Param, on_change):
        self.param = param
        if isinstance(param, ChoiceParam):
            widget = QComboBox()
            widget.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            widget.setMinimumContentsLength(10)
            for value, label in param.choices:
                widget.addItem(label, value)
            widget.currentIndexChanged.connect(on_change)
        elif isinstance(param, BoolParam):
            widget = QCheckBox()
            widget.toggled.connect(on_change)
        elif isinstance(param, IntParam):
            widget = QSpinBox()
            low = param.minimum if param.minimum is not None else -INT_LIMIT
            if param.optional:
                low -= 1
                widget.setSpecialValueText("—")
            widget.setRange(low, param.maximum if param.maximum is not None else INT_LIMIT)
            widget.valueChanged.connect(on_change)
        elif isinstance(param, FloatParam):
            widget = QDoubleSpinBox()
            widget.setDecimals(param.decimals)
            widget.setSingleStep(param.step)
            widget.setRange(param.minimum if param.minimum is not None else -1e12,
                            param.maximum if param.maximum is not None else 1e12)
            widget.valueChanged.connect(on_change)
        else:
            widget = QLineEdit()
            widget.textChanged.connect(on_change)
        widget.setMinimumWidth(0)
        if not isinstance(param, BoolParam):
            widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.input = widget
        if isinstance(param, StringParam) and param.is_path:
            container = QWidget()
            container.setMinimumWidth(0)
            layout = QHBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(6)
            button = QPushButton("…")
            button.setFixedWidth(30)
            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(self._browse)
            layout.addWidget(widget, 1)
            layout.addWidget(button)
            self.widget = container
        else:
            self.widget = widget
        if param.help:
            self.widget.setToolTip(param.help)

    def _browse(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self.widget, self.param.label, self.input.text())
        if path:
            self.input.setText(path)

    def get(self) -> Any:
        w = self.input
        if isinstance(self.param, ChoiceParam):
            return w.currentData()
        if isinstance(self.param, BoolParam):
            return w.isChecked()
        if isinstance(self.param, IntParam):
            if self.param.optional and w.value() == w.minimum():
                return None
            return w.value()
        if isinstance(self.param, FloatParam):
            return w.value()
        return w.text()

    def set(self, value: Any) -> None:
        w = self.input
        w.blockSignals(True)
        try:
            if isinstance(self.param, ChoiceParam):
                index = w.findData(value)
                w.setCurrentIndex(max(index, 0))
            elif isinstance(self.param, BoolParam):
                w.setChecked(bool(value))
            elif isinstance(self.param, IntParam):
                w.setValue(w.minimum() if value is None else int(value))
            elif isinstance(self.param, FloatParam):
                w.setValue(float(value))
            else:
                w.setText("" if value is None else str(value))
        finally:
            w.blockSignals(False)


class EstimatePanel(QWidget):
    """Collapsible runtime estimation card for QML nodes (simulation + Ona assumptions)."""

    def __init__(self, controller: WorkflowController | None, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("EstimateCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._node_id: str | None = None
        self._params: dict[str, Any] | None = None
        self._generation = 0
        self._force = False
        self._closed = False
        self._expanded = True

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._launch_worker)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 8, 14, 10)
        outer.setSpacing(6)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)
        self.toggle_btn = QToolButton()
        self.toggle_btn.setObjectName("EstimateToggle")
        self.toggle_btn.setText("▾  Tiempo estimado")
        self.toggle_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_btn.clicked.connect(self._toggle_expanded)
        top.addWidget(self.toggle_btn)

        self.badge = QLabel("Cota máx.")
        self.badge.setObjectName("EstimateBadge")
        self.badge.setToolTip("Patience está activo: el entrenamiento puede detenerse antes del máximo de pasos.")
        self.badge.setVisible(False)
        top.addWidget(self.badge)
        top.addStretch(1)

        self.recalibrate_btn = QToolButton()
        self.recalibrate_btn.setObjectName("EstimateTool")
        self.recalibrate_btn.setText("↻")
        self.recalibrate_btn.setToolTip("Recalibrar el rendimiento de simulación en este equipo")
        self.recalibrate_btn.setCursor(Qt.PointingHandCursor)
        self.recalibrate_btn.clicked.connect(lambda: self.schedule(self._node_id, self._params,
                                                                   force_recalibrate=True, delay_ms=0))
        top.addWidget(self.recalibrate_btn)
        outer.addLayout(top)

        self._body = QWidget()
        body_layout = QVBoxLayout(self._body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(6)

        cards_row = QHBoxLayout()
        cards_row.setContentsMargins(0, 0, 0, 0)
        cards_row.setSpacing(8)

        self.sim_card = QFrame()
        self.sim_card.setObjectName("EstimateSubCard")
        sim_l = QVBoxLayout(self.sim_card)
        sim_l.setContentsMargins(10, 7, 10, 7)
        sim_l.setSpacing(2)
        sim_h = QLabel("SIMULACIÓN")
        sim_h.setObjectName("EstimateSubHeader")
        self.sim_value = QLabel("—")
        self.sim_value.setObjectName("EstimateValue")
        self.sim_meta = QLabel("")
        self.sim_meta.setObjectName("EstimateMeta")
        self.sim_meta.setWordWrap(True)
        self.sim_meta.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        for w in (sim_h, self.sim_value, self.sim_meta):
            sim_l.addWidget(w)

        self.hw_card = QFrame()
        self.hw_card.setObjectName("EstimateSubCard")
        hw_l = QVBoxLayout(self.hw_card)
        hw_l.setContentsMargins(10, 7, 10, 7)
        hw_l.setSpacing(2)
        hw_h = QLabel("HARDWARE (ONA)")
        hw_h.setObjectName("EstimateSubHeader")
        self.hw_value = QLabel("—")
        self.hw_value.setObjectName("EstimateValue")
        self.hw_meta = QLabel("")
        self.hw_meta.setObjectName("EstimateMeta")
        self.hw_meta.setWordWrap(True)
        self.hw_meta.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        for w in (hw_h, self.hw_value, self.hw_meta):
            hw_l.addWidget(w)

        cards_row.addWidget(self.sim_card, 1)
        cards_row.addWidget(self.hw_card, 1)
        self._cards_widget = QWidget()
        self._cards_widget.setLayout(cards_row)
        body_layout.addWidget(self._cards_widget)

        self.status_label = QLabel("")
        self.status_label.setObjectName("EstimateMeta")
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status_label.setVisible(False)
        body_layout.addWidget(self.status_label)

        outer.addWidget(self._body)
        self.setVisible(False)

    def _toggle_expanded(self) -> None:
        self._expanded = not self._expanded
        self.toggle_btn.setText("▾  Tiempo estimado" if self._expanded else "▸  Tiempo estimado")
        self._body.setVisible(self._expanded)

    def shutdown(self) -> None:
        self._closed = True
        self._timer.stop()

    def set_controller(self, controller: WorkflowController | None) -> None:
        self._generation += 1
        self._timer.stop()
        self._node_id = None
        self._params = None
        self._force = False
        self.controller = controller
        if controller is None:
            self.setVisible(False)

    def schedule(
        self,
        node_id: str | None,
        params: dict[str, Any] | None = None,
        *,
        force_recalibrate: bool = False,
        delay_ms: int = 200,
    ) -> None:
        if self._closed:
            return
        self._node_id = node_id
        self._params = dict(params) if params is not None else None
        self._force = self._force or force_recalibrate
        self._timer.stop()
        # Which nodes can be estimated is a model rule, asked through the controller.
        if self.controller is None or not self.controller.supports_estimate(node_id):
            self.setVisible(False)
            return
        self.setVisible(True)
        if delay_ms <= 0:
            self._launch_worker()
        else:
            self._timer.start(delay_ms)

    def _launch_worker(self) -> None:
        if self._closed or self.controller is None or self._node_id is None:
            return
        self._generation += 1
        gen = self._generation
        node_id = self._node_id
        params = self._params
        force = self._force
        self._force = False

        if force:
            self._show_status("Recalibrando en este equipo…")

        def deliver(result: dict[str, Any] | None) -> None:
            # Called in the GUI thread by the controller's dispatcher.
            if not self._closed:
                self._apply_result(gen, result)

        # The controller owns the background thread (as it does for runs).
        self.controller.estimate_node_async(node_id, params, deliver, force_recalibrate=force)

    def _show_status(self, message: str) -> None:
        self._cards_widget.setVisible(False)
        self.badge.setVisible(False)
        self.status_label.setText(message)
        self.status_label.setVisible(True)

    def _apply_result(self, gen: int, result: dict[str, Any] | None) -> None:
        if self._closed or gen != self._generation:
            return
        if result is None:
            self.setVisible(False)
            return
        status = result.get("status")
        if status != "ok":
            self._show_status(result.get("message", "No se puede estimar."))
            return

        est = result["estimate"]
        sim, hw = est.simulation, est.hardware
        self.status_label.setVisible(False)
        self._cards_widget.setVisible(True)

        self.badge.setVisible(sim.is_upper_bound)
        self.sim_value.setText(f"~{format_duration(sim.seconds)}")
        self.sim_meta.setText("Cota máxima" if sim.is_upper_bound else "Simulación local")
        sim_tip = [
            f"Rango estimado: {format_duration(sim.low_seconds)} – {format_duration(sim.high_seconds)}",
            f"Equipo: {sim.device.short_summary()} · RAM ~{sim.estimated_ram_mb:.1f} MB".replace(".", ","),
            f"Calibración: {sim.calibration_eval_ms:.3f} ms/circuito".replace(".", ","),
        ]
        if sim.notes:
            sim_tip.extend(sim.notes)
        self.sim_card.setToolTip("\n".join(sim_tip))

        self.hw_value.setText(f"~{format_duration(hw.training_batched_seconds)}")
        self.hw_meta.setText(f"Inferencia H1: ~{format_duration(hw.inference_batched_seconds)} · sup.")
        shots_lbl = f"{hw.shots_per_circuit} shots/circ." + (" (ref.)" if hw.shots_assumed_reference else "")
        hw_tip = [
            f"{result['dataset_name']} · {format_count(hw.training_circuits)} circ. · "
            f"{shots_lbl} ({format_compact_count(hw.training_total_shots)} shots)",
            f"Sin lotes: ~{format_duration(hw.training_unbatched_seconds)}",
        ]
        if hw.impractical_training:
            hw_tip.append("Entrenamiento largo en QPU: recomendado entrenar en simulación y llevar solo inferencia H1 a Ona.")
        hw_tip.append(hw.assumptions_note)
        self.hw_card.setToolTip("\n".join(hw_tip))


class SettingsPanel(QWidget):
    """Shows the parameters of one node; valid changes apply immediately."""

    applied = Signal(str)

    def __init__(self, controller: WorkflowController | None, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.node_id: str | None = None
        self._fields: dict[str, _Field] = {}
        self._rows: dict[str, tuple[QFormLayout, QWidget]] = {}
        self._schema_names: list[str] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QWidget()
        header.setObjectName("SettingsHeader")
        header.setAttribute(Qt.WA_StyledBackground, True)
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(14, 12, 14, 10)
        header_layout.setSpacing(4)
        self.title = QLabel("Selecciona un nodo para ver sus parámetros.")
        self.title.setObjectName("SettingsTitle")
        self.title.setWordWrap(True)
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.description = QLabel("")
        self.description.setObjectName("SettingsDescription")
        self.description.setWordWrap(True)
        self.description.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        header_layout.addWidget(self.title)
        header_layout.addWidget(self.description)
        outer.addWidget(header)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll, 1)

        self._error_box = QWidget()
        error_layout = QVBoxLayout(self._error_box)
        error_layout.setContentsMargins(14, 6, 14, 6)
        self.error = QLabel("")
        self.error.setObjectName("SettingsError")
        self.error.setWordWrap(True)
        self.error.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        error_layout.addWidget(self.error)
        self._error_box.setVisible(False)
        outer.addWidget(self._error_box)

        self.estimate_panel = EstimatePanel(self.controller)
        outer.addWidget(self.estimate_panel)

        footer = QWidget()
        footer.setObjectName("SettingsFooter")
        footer.setAttribute(Qt.WA_StyledBackground, True)
        buttons = QHBoxLayout(footer)
        buttons.setContentsMargins(14, 10, 14, 10)
        buttons.setSpacing(8)
        hint = QLabel("Se aplica al momento")
        hint.setToolTip("Los cambios válidos se aplican sin pulsar ningún botón.")
        hint.setObjectName("PaletteHint")
        self.reset_button = QPushButton("Valores por defecto")
        self.reset_button.setCursor(Qt.PointingHandCursor)
        self.apply_button = QPushButton("Aplicar")
        self.apply_button.setVisible(False)  # kept for keyboard/tests; changes apply automatically
        self.reset_button.clicked.connect(self.reset_defaults)
        self.apply_button.clicked.connect(self.apply)
        buttons.addWidget(hint)
        buttons.addStretch(1)
        buttons.addWidget(self.reset_button)
        buttons.addWidget(self.apply_button)
        outer.addWidget(footer)

        self.show_node(None)

    def shutdown(self) -> None:
        self.estimate_panel.shutdown()

    def refresh_estimate(self, *, force_recalibrate: bool = False, delay_ms: int = 80) -> None:
        if self.node_id is None:
            self.estimate_panel.schedule(None)
            return
        self.estimate_panel.schedule(
            self.node_id,
            self.values(),
            force_recalibrate=force_recalibrate,
            delay_ms=delay_ms,
        )

    def set_controller(self, controller: WorkflowController | None) -> None:
        self.controller = controller
        self.estimate_panel.set_controller(controller)
        self.show_node(None)

    def _set_error(self, text: str) -> None:
        self.error.setText(text)
        self._error_box.setVisible(bool(text))

    # ------------------------------------------------------------------ building
    def show_node(self, node_id: str | None) -> None:
        if self.controller is None:
            self.node_id = None
            self.apply_button.setEnabled(False)
            self.reset_button.setEnabled(False)
            self.title.setText("Ningún proyecto abierto.")
            self.description.setText("")
            self.description.setVisible(False)
            self.scroll.setWidget(QWidget())
            self._fields = {}
            self._set_error("")
            self.estimate_panel.schedule(None)
            return
        self.node_id = node_id if node_id in self.controller.workflow.nodes else None
        enabled = self.node_id is not None
        self.apply_button.setEnabled(enabled)
        self.reset_button.setEnabled(enabled)
        if not enabled:
            self.title.setText("Selecciona un nodo para ver sus parámetros.")
            self.description.setText("")
            self.description.setVisible(False)
            self.scroll.setWidget(QWidget())
            self._fields = {}
            self._set_error("")
            self.estimate_panel.schedule(None)
            return
        node = self.controller.workflow.nodes[self.node_id]
        self.title.setText(node.display_title)
        desc = self.controller.node_description(self.node_id)
        self.description.setText(desc)
        self.description.setVisible(bool(desc))
        self._build(dict(node.params))
        self.estimate_panel.schedule(self.node_id, dict(node.params), delay_ms=20)

    def reload(self) -> None:
        self.show_node(self.node_id)

    def reset_defaults(self) -> None:
        if self.node_id is None:
            return
        node = self.controller.workflow.nodes[self.node_id]
        try:
            self.controller.set_params(self.node_id, node.node_type.default_parameters())
        except Exception as exc:  # noqa: BLE001
            self._set_error(str(exc))
            return
        self.reload()

    def _build(self, values: dict[str, Any]) -> None:
        schema = self.controller.schema(self.node_id, values)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(14, 8, 14, 14)
        layout.setSpacing(6)
        groups: dict[str, QFormLayout] = {}
        self._fields, self._rows = {}, {}
        for param in schema:
            if param.group not in groups:
                box = QGroupBox(param.group)
                form = QFormLayout(box)
                form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
                form.setRowWrapPolicy(QFormLayout.WrapLongRows)
                form.setHorizontalSpacing(10)
                form.setVerticalSpacing(8)
                form.setContentsMargins(0, 6, 0, 4)
                groups[param.group] = form
                layout.addWidget(box)
            field = _Field(param, self._on_change)
            field.set(values.get(param.name, param.default))
            label = QLabel(param.label)
            label.setWordWrap(True)
            groups[param.group].addRow(label, field.widget)
            self._fields[param.name] = field
            self._rows[param.name] = (groups[param.group], field.widget)
        if not schema:
            layout.addWidget(QLabel("Este nodo no tiene parámetros."))
        layout.addStretch(1)
        self.scroll.setWidget(container)
        self._schema_names = [p.name for p in schema]
        self._update_visibility()
        self._set_error("")

    def values(self) -> dict[str, Any]:
        return {name: field.get() for name, field in self._fields.items()}

    def _on_change(self, *_):
        if self.node_id is None:
            return
        values = self.values()
        # A choice may change the schema (e.g. another algorithm): rebuild keeping values.
        new_names = [p.name for p in self.controller.schema(self.node_id, values)]
        if new_names != self._schema_names:
            self._build(values)
        else:
            self._update_visibility()
        problem = self.controller.validate_params(self.node_id, self.values())
        self._set_error(problem or "")
        if problem is None and self.controller.workflow.nodes[self.node_id].params != self.values():
            # Valid changes apply immediately (no "Aplicar" needed before running).
            self.apply()
        self.estimate_panel.schedule(self.node_id, self.values(), delay_ms=220)

    def _update_visibility(self) -> None:
        values = self.values()
        for param_name, field in self._fields.items():
            visible = field.param.is_visible(values)
            layout, widget = self._rows[param_name]
            layout.setRowVisible(widget, visible)

    def _visible_values(self) -> dict[str, Any]:
        values = self.values()
        return {n: v for n, v in values.items() if self._fields[n].param.is_visible(values)}

    def apply(self) -> None:
        if self.node_id is None:
            return
        try:
            self.controller.set_params(self.node_id, self.values())
        except ParameterError as exc:
            self._set_error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            self._set_error(str(exc))
            return
        self._set_error("")
        self.applied.emit(self.node_id)


__all__ = ["SettingsPanel"]
