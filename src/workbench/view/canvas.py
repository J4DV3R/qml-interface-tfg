"""Node canvas: nodes, typed ports and links drawn with QGraphicsView.

The canvas never changes the model directly: every edit goes through the
controller, and the canvas redraws itself from controller events. Nodes are
drawn as elevated rounded cards with coloured category badges, typed ports
and an inline status footer.
"""

from __future__ import annotations

from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QGraphicsItem, QGraphicsPathItem, QGraphicsScene, QGraphicsView, QMenu,
                               QStyleOptionGraphicsItem, QWidget)

from ..controller import WorkflowController
from ..model.data import PORT_TYPE_LABELS
from . import style
from .style import (CATEGORY_COLORS, HEADER_HEIGHT, NODE_WIDTH, PORT_COLORS, PORT_RADIUS, PORT_SPACING,
                    STATE_COLORS, STATE_LABELS, TILE_SIZE, node_code, ui_font)

NODE_MIME = "application/x-qml-workbench-node"
GRID = 24


class PortItem(QGraphicsItem):
    def __init__(self, node_item: "NodeItem", name: str, label: str, data_type: str, is_output: bool):
        super().__init__(node_item)
        self.node_item, self.name, self.label = node_item, name, label
        self.data_type, self.is_output = data_type, is_output
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CrossCursor)
        self.setToolTip(f"{label} · {PORT_TYPE_LABELS.get(data_type, data_type)}")
        self._hover = False

    def boundingRect(self) -> QRectF:
        r = PORT_RADIUS + 5
        return QRectF(-r, -r, 2 * r, 2 * r)

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None) -> None:
        painter.setRenderHint(QPainter.Antialiasing)
        color = PORT_COLORS.get(self.data_type, QColor("#98A2B3"))
        if self._hover:
            halo = QColor(color)
            halo.setAlpha(60)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(halo))
            painter.drawEllipse(QPointF(0, 0), PORT_RADIUS + 4, PORT_RADIUS + 4)
        painter.setPen(QPen(QColor(style.theme().layer), 1.8))
        painter.setBrush(QBrush(color.lighter(120) if self._hover else color))
        r = PORT_RADIUS + (1.5 if self._hover else 0)
        painter.drawEllipse(QPointF(0, 0), r, r)

    def hoverEnterEvent(self, event) -> None:
        self._hover = True
        self.update()

    def hoverLeaveEvent(self, event) -> None:
        self._hover = False
        self.update()

    def scene_center(self) -> QPointF:
        return self.mapToScene(QPointF(0, 0))


class NodeItem(QGraphicsItem):
    def __init__(self, scene: "WorkflowScene", node_id: str):
        super().__init__()
        self.workflow_scene = scene
        self.node_id = node_id
        self.state = "pending"
        self.progress: float | None = None
        self.message = ""
        self._hover = False
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable
                      | QGraphicsItem.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.OpenHandCursor)
        node = scene.controller.workflow.nodes[node_id]
        node_type = node.node_type
        self.title = node.display_title
        self.type_id = node.type_id
        self.category = node_type.category
        self.setToolTip(node_type.description)
        self.inputs = [PortItem(self, p.name, p.label, p.data_type, False) for p in node_type.inputs]
        self.outputs = [PortItem(self, p.name, p.label, p.data_type, True) for p in node_type.outputs]
        rows = max(len(self.inputs), len(self.outputs), 1)
        self.height = HEADER_HEIGHT + rows * PORT_SPACING + 28
        for i, port in enumerate(self.inputs):
            port.setPos(0, HEADER_HEIGHT + PORT_SPACING * (i + 0.5))
        for i, port in enumerate(self.outputs):
            port.setPos(NODE_WIDTH, HEADER_HEIGHT + PORT_SPACING * (i + 0.5))
        self.setPos(*node.position)

    def boundingRect(self) -> QRectF:
        return QRectF(-PORT_RADIUS - 8, -8, NODE_WIDTH + 2 * PORT_RADIUS + 16, self.height + 18)

    def hoverEnterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().hoverLeaveEvent(event)

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None) -> None:
        t = style.theme()
        painter.setRenderHint(QPainter.Antialiasing)
        accent = CATEGORY_COLORS.get(self.category, QColor("#98A2B3"))
        state_color = STATE_COLORS.get(self.state, QColor("#98A2B3"))
        body = QRectF(0, 0, NODE_WIDTH, self.height)

        shadow_path = QPainterPath()
        shadow_path.addRoundedRect(body.translated(0, 3), 10, 10)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 50 if t.name == "dark" else 22))
        painter.drawPath(shadow_path)

        card_path = QPainterPath()
        card_path.addRoundedRect(body, 10, 10)
        if self.isSelected():
            border_pen = QPen(QColor(t.selection), 2.0)
        elif self._hover:
            border_pen = QPen(QColor(t.border_strong), 1.3)
        else:
            border_pen = QPen(QColor(t.border), 1.0)
        painter.setPen(border_pen)
        painter.setBrush(QColor(t.layer))
        painter.drawPath(card_path)

        tile = QRectF(10, (HEADER_HEIGHT - TILE_SIZE) / 2, TILE_SIZE + 6, TILE_SIZE)
        painter.setPen(Qt.NoPen)
        painter.setBrush(accent)
        painter.drawRoundedRect(tile, 6, 6)
        painter.setPen(QColor("#111318"))
        painter.setFont(ui_font(8.5, bold=True))
        painter.drawText(tile, Qt.AlignCenter, node_code(self.type_id))

        painter.setPen(QColor(t.text))
        painter.setFont(ui_font(10.5, bold=True))
        title_rect = QRectF(tile.right() + 10, 0, NODE_WIDTH - tile.right() - 18, HEADER_HEIGHT)
        painter.drawText(title_rect, Qt.AlignVCenter | Qt.AlignLeft,
                         painter.fontMetrics().elidedText(self.title, Qt.ElideRight, int(title_rect.width())))

        painter.setPen(QPen(QColor(t.border), 1))
        painter.drawLine(QPointF(1, HEADER_HEIGHT), QPointF(NODE_WIDTH - 1, HEADER_HEIGHT))

        painter.setFont(ui_font(9))
        painter.setPen(QColor(t.text_secondary))
        for port in self.inputs:
            painter.drawText(QRectF(14, port.y() - 9, NODE_WIDTH / 2 - 8, 18),
                             Qt.AlignVCenter | Qt.AlignLeft, port.label)
        for port in self.outputs:
            painter.drawText(QRectF(NODE_WIDTH / 2 - 6, port.y() - 9, NODE_WIDTH / 2 - 8, 18),
                             Qt.AlignVCenter | Qt.AlignRight, port.label)

        y_foot = self.height - 24
        painter.setPen(QPen(QColor(t.border), 1))
        painter.drawLine(QPointF(10, y_foot), QPointF(NODE_WIDTH - 10, y_foot))

        status = STATE_LABELS.get(self.state, self.state)
        if self.state == "running" and self.progress is not None:
            status = f"{int(self.progress * 100)} % · {self.message}" if self.message else f"{int(self.progress * 100)} %"
        painter.setPen(Qt.NoPen)
        painter.setBrush(state_color)
        painter.drawEllipse(QPointF(16, y_foot + 12), 3.5, 3.5)
        painter.setPen(QColor(t.text_secondary))
        painter.setFont(ui_font(8.5))
        painter.drawText(QRectF(26, y_foot + 3, NODE_WIDTH - 36, 18), Qt.AlignVCenter | Qt.AlignLeft,
                         painter.fontMetrics().elidedText(status, Qt.ElideRight, NODE_WIDTH - 36))

        if self.state == "running" and self.progress is not None:
            painter.save()
            painter.setClipPath(card_path)
            painter.fillRect(QRectF(0, self.height - 3, NODE_WIDTH * self.progress, 3), QColor(t.primary))
            painter.restore()
        elif self.state in ("done", "error"):
            painter.save()
            painter.setClipPath(card_path)
            painter.fillRect(QRectF(0, self.height - 2.5, NODE_WIDTH, 2.5), state_color)
            painter.restore()

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionChange and self.workflow_scene.snap:
            return QPointF(round(value.x() / GRID) * GRID, round(value.y() / GRID) * GRID)
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.workflow_scene.update_links_for(self.node_id)
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        node = self.workflow_scene.controller.workflow.nodes.get(self.node_id)
        if node is not None and (abs(node.position[0] - self.x()) > 0.5 or abs(node.position[1] - self.y()) > 0.5):
            self.workflow_scene.controller.move_node(self.node_id, (self.x(), self.y()))

    def mouseDoubleClickEvent(self, event) -> None:
        self.workflow_scene.node_activated.emit(self.node_id)

    def set_state(self, state: str) -> None:
        self.state = state
        if state != "running":
            self.progress, self.message = None, ""
        self.update()

    def set_progress(self, fraction: float, message: str) -> None:
        self.progress, self.message = fraction, message
        self.update()

    def port(self, name: str, output: bool) -> PortItem | None:
        return next((p for p in (self.outputs if output else self.inputs) if p.name == name), None)


class LinkItem(QGraphicsPathItem):
    def __init__(self, link_id: str | None, source: PortItem, target: PortItem | None = None):
        super().__init__()
        self.link_id, self.source, self.target = link_id, source, target
        self.color = PORT_COLORS.get(source.data_type, QColor("#98A2B3"))
        self._hover = False
        self.setPen(QPen(self.color, 2.2))
        self.setZValue(-1)
        if link_id is not None:
            self.setFlag(QGraphicsItem.ItemIsSelectable)
            self.setAcceptHoverEvents(True)
            self.setToolTip(PORT_TYPE_LABELS.get(source.data_type, source.data_type))
        self.update_path()

    def hoverEnterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().hoverLeaveEvent(event)

    def update_path(self, end: QPointF | None = None) -> None:
        start = self.source.scene_center()
        if end is not None:
            stop = end
        elif self.target is not None:
            stop = self.target.scene_center()
        else:  # temporary link being dragged, before the first mouse move
            stop = start
        dx = max(60.0, abs(stop.x() - start.x()) * 0.5)
        path = QPainterPath(start)
        path.cubicTo(start + QPointF(dx, 0), stop - QPointF(dx, 0), stop)
        self.setPath(path)

    def paint(self, painter, option, widget=None):
        pen = QPen(self.pen())
        if self.isSelected():
            pen.setColor(QColor(style.theme().selection))
            pen.setWidthF(3.2)
        elif self._hover:
            pen.setColor(self.color.lighter(115))
            pen.setWidthF(2.8)
        else:
            pen.setWidthF(2.2)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(pen)
        painter.drawPath(self.path())


class WorkflowScene(QGraphicsScene):
    node_activated = Signal(str)       # double click
    message = Signal(str)              # status-bar message

    def __init__(self, controller: WorkflowController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.nodes: dict[str, NodeItem] = {}
        self.links: dict[str, LinkItem] = {}
        self._drag: LinkItem | None = None
        self.snap = True
        self.setSceneRect(-2000, -2000, 6000, 4000)

    def set_grid_enabled(self, enabled: bool) -> None:
        self.snap = bool(enabled)
        self.invalidate(self.sceneRect(), QGraphicsScene.BackgroundLayer)

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        t = style.theme()
        painter.fillRect(rect, QColor(t.canvas))
        if not self.snap:
            return
        major = GRID * 4
        left = int(rect.left()) - (int(rect.left()) % GRID)
        top = int(rect.top()) - (int(rect.top()) % GRID)
        right = int(rect.right()) + GRID
        bottom = int(rect.bottom()) + GRID
        minor_lines: list[QLineF] = []
        major_lines: list[QLineF] = []
        for x in range(left, right, GRID):
            line = QLineF(x, top, x, bottom)
            (major_lines if x % major == 0 else minor_lines).append(line)
        for y in range(top, bottom, GRID):
            line = QLineF(left, y, right, y)
            (major_lines if y % major == 0 else minor_lines).append(line)
        if painter.transform().m11() >= 0.35 and minor_lines:
            minor_pen = QPen(QColor(t.grid), 1.0)
            minor_pen.setCosmetic(True)
            painter.setPen(minor_pen)
            painter.drawLines(minor_lines)
        if major_lines:
            major_pen = QPen(QColor(t.grid_major), 1.0)
            major_pen.setCosmetic(True)
            painter.setPen(major_pen)
            painter.drawLines(major_lines)

    # ------------------------------------------------------------------ building
    def rebuild(self) -> None:
        selected = {n.node_id for n in self.nodes.values() if n.isSelected()}
        states = {node_id: item.state for node_id, item in self.nodes.items()}
        # Selection is restored below; do not notify transient changes (keeps the
        # settings form, and its focus, intact while editing).
        blocked = self.blockSignals(True)
        try:
            self._rebuild(selected, states)
        finally:
            self.blockSignals(blocked)

    def _rebuild(self, selected: set[str], states: dict[str, str]) -> None:
        self.clear()
        self.nodes, self.links, self._drag = {}, {}, None
        workflow = self.controller.workflow
        for node_id in workflow.nodes:
            item = NodeItem(self, node_id)
            item.set_state(states.get(node_id, self.controller.state(node_id)))
            self.addItem(item)
            self.nodes[node_id] = item
            item.setSelected(node_id in selected)
        for link in workflow.links.values():
            source = self.nodes[link.source_node].port(link.source_port, True)
            target = self.nodes[link.target_node].port(link.target_port, False)
            item = LinkItem(link.link_id, source, target)
            self.addItem(item)
            self.links[link.link_id] = item

    def update_links_for(self, node_id: str) -> None:
        for item in self.links.values():
            if node_id in (item.source.node_item.node_id, item.target.node_item.node_id):
                item.update_path()

    def selected_node_ids(self) -> list[str]:
        return [i.node_id for i in self.selectedItems() if isinstance(i, NodeItem)]

    def delete_selection(self) -> None:
        links = [i.link_id for i in self.selectedItems() if isinstance(i, LinkItem) and i.link_id]
        nodes = self.selected_node_ids()
        try:
            for link_id in links:
                if link_id in self.controller.workflow.links:
                    self.controller.disconnect(link_id)
            if nodes:
                self.controller.remove_nodes(nodes)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.message.emit(str(exc))

    # ------------------------------------------------------------------ link dragging
    def _port_at(self, pos: QPointF) -> PortItem | None:
        for item in self.items(pos):
            if isinstance(item, PortItem):
                return item
        return None

    def mousePressEvent(self, event) -> None:
        port = self._port_at(event.scenePos())
        if port is not None and event.button() == Qt.LeftButton:
            if port.is_output:
                self._drag = LinkItem(None, port)
                self._drag.setPen(QPen(PORT_COLORS.get(port.data_type, QColor("#98A2B3")), 2.2, Qt.DashLine))
                self.addItem(self._drag)
                self._drag.update_path(event.scenePos())
                return
            # Dragging from a connected input detaches the link and lets the user move it.
            for link in list(self.controller.workflow.incoming(port.node_item.node_id)):
                if link.target_port == port.name:
                    source_node, source_port = link.source_node, link.source_port
                    try:
                        self.controller.disconnect(link.link_id)  # the scene is rebuilt here
                    except Exception as exc:  # noqa: BLE001
                        self.message.emit(str(exc))
                        return
                    source = self.nodes[source_node].port(source_port, True)
                    self._drag = LinkItem(None, source)
                    self.addItem(self._drag)
                    self._drag.update_path(event.scenePos())
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            self._drag.update_path(event.scenePos())
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is None:
            super().mouseReleaseEvent(event)
            return
        source = self._drag.source
        self.removeItem(self._drag)
        self._drag = None
        target = self._port_at(event.scenePos())
        if target is None or target.is_output:
            return
        args = (source.node_item.node_id, source.name, target.node_item.node_id, target.name)
        reason = self.controller.can_connect(*args)
        if reason:
            self.message.emit(reason)
            return
        try:
            self.controller.connect(*args)
        except Exception as exc:  # noqa: BLE001
            self.message.emit(str(exc))

    # ------------------------------------------------------------------ context menu
    def contextMenuEvent(self, event) -> None:
        item = next((i for i in self.items(event.scenePos()) if isinstance(i, (NodeItem, LinkItem))), None)
        menu = QMenu()
        if isinstance(item, NodeItem):
            if not item.isSelected():
                self.clearSelection()
                item.setSelected(True)
            open_action = menu.addAction("Ver resultados")
            run_action = menu.addAction("Ejecutar hasta aquí")
            menu.addSeparator()
            delete_action = menu.addAction("Eliminar")
            chosen = menu.exec(event.screenPos())
            if chosen == open_action:
                self.node_activated.emit(item.node_id)
            elif chosen == run_action:
                self.controller.run([item.node_id])
            elif chosen == delete_action:
                self.delete_selection()
        elif isinstance(item, LinkItem) and item.link_id:
            delete_action = menu.addAction("Eliminar conexión")
            if menu.exec(event.screenPos()) == delete_action:
                self.controller.disconnect(item.link_id)


class WorkflowView(QGraphicsView):
    def __init__(self, scene: WorkflowScene, parent=None):
        super().__init__(scene, parent)
        self.workflow_scene = scene
        self.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setAcceptDrops(True)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        delete = QAction(self)
        delete.setShortcuts([Qt.Key_Delete, Qt.Key_Backspace])
        delete.triggered.connect(scene.delete_selection)
        self.addAction(delete)

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.ControlModifier:
            self.zoom(1.15 if event.angleDelta().y() > 0 else 1 / 1.15)
        else:
            super().wheelEvent(event)

    def zoom(self, factor: float) -> None:
        self.scale(factor, factor)

    def fit_all(self) -> None:
        rect = self.workflow_scene.itemsBoundingRect().adjusted(-60, -60, 60, 60)
        if rect.isValid():
            self.fitInView(rect, Qt.KeepAspectRatio)
            if self.transform().m11() > 1.1:
                self.resetTransform()
                self.centerOn(rect.center())

    # Drops from the operations panel create nodes.
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasFormat(NODE_MIME):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasFormat(NODE_MIME):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        if not event.mimeData().hasFormat(NODE_MIME):
            return super().dropEvent(event)
        type_id = bytes(event.mimeData().data(NODE_MIME)).decode("utf-8")
        pos = self.mapToScene(event.position().toPoint())
        try:
            self.workflow_scene.controller.add_node(type_id, (pos.x() - NODE_WIDTH / 2, pos.y() - 20))
        except Exception as exc:  # noqa: BLE001
            self.workflow_scene.message.emit(str(exc))
        event.acceptProposedAction()


__all__ = ["NODE_MIME", "NodeItem", "WorkflowScene", "WorkflowView"]
