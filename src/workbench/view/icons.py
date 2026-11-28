"""Vector QPainter icons for Workbench toolbars."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF


def _draw_glyph(painter: QPainter, name: str, color: QColor) -> None:
    painter.setRenderHint(QPainter.Antialiasing)
    pen = QPen(color, 1.55, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    if name == "fit":
        # Four corner brackets framing the view
        painter.drawPolyline(QPolygonF([QPointF(2.5, 6.0), QPointF(2.5, 2.5), QPointF(6.0, 2.5)]))
        painter.drawPolyline(QPolygonF([QPointF(10.0, 2.5), QPointF(13.5, 2.5), QPointF(13.5, 6.0)]))
        painter.drawPolyline(QPolygonF([QPointF(13.5, 10.0), QPointF(13.5, 13.5), QPointF(10.0, 13.5)]))
        painter.drawPolyline(QPolygonF([QPointF(6.0, 13.5), QPointF(2.5, 13.5), QPointF(2.5, 10.0)]))
    elif name in ("zoom_in", "zoom_out"):
        painter.drawEllipse(QRectF(2.5, 2.5, 9.0, 9.0))
        painter.drawLine(QPointF(10.3, 10.3), QPointF(13.8, 13.8))
        painter.drawLine(QPointF(5.0, 7.0), QPointF(9.0, 7.0))
        if name == "zoom_in":
            painter.drawLine(QPointF(7.0, 5.0), QPointF(7.0, 9.0))
    elif name == "play":
        tri = QPolygonF([QPointF(4.5, 3.0), QPointF(13.0, 8.0), QPointF(4.5, 13.0)])
        painter.setPen(QPen(color, 1.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(color)
        painter.drawPolygon(tri)
    elif name == "trash":
        painter.drawLine(QPointF(2.5, 4.5), QPointF(13.5, 4.5))
        painter.drawPolyline(QPolygonF([QPointF(6.0, 4.5), QPointF(6.0, 2.8), QPointF(10.0, 2.8), QPointF(10.0, 4.5)]))
        painter.drawPolyline(QPolygonF([QPointF(4.0, 4.5), QPointF(4.6, 13.2), QPointF(11.4, 13.2), QPointF(12.0, 4.5)]))
        painter.drawLine(QPointF(6.6, 7.0), QPointF(6.8, 11.0))
        painter.drawLine(QPointF(9.4, 7.0), QPointF(9.2, 11.0))
    elif name == "grid":
        painter.setPen(QPen(color, 1.35, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawRoundedRect(QRectF(2.2, 2.2, 11.6, 11.6), 1.8, 1.8)
        for offset in (6.0, 10.0):
            painter.drawLine(QPointF(offset, 2.2), QPointF(offset, 13.8))
            painter.drawLine(QPointF(2.2, offset), QPointF(13.8, offset))
    elif name == "close":
        painter.setPen(QPen(color, 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawLine(QPointF(4.5, 4.5), QPointF(11.5, 11.5))
        painter.drawLine(QPointF(11.5, 4.5), QPointF(4.5, 11.5))
    elif name == "template":
        # Three connected node tiles (a ready-made flow)
        painter.setPen(QPen(color, 1.35, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawRoundedRect(QRectF(1.5, 2.0, 4.5, 4.5), 1.1, 1.1)
        painter.drawRoundedRect(QRectF(10.0, 2.0, 4.5, 4.5), 1.1, 1.1)
        painter.drawRoundedRect(QRectF(5.75, 9.5, 4.5, 4.5), 1.1, 1.1)
        painter.drawLine(QPointF(6.0, 4.25), QPointF(10.0, 4.25))
        painter.drawLine(QPointF(12.25, 6.5), QPointF(9.4, 9.5))
    elif name == "blank":
        # Empty sheet with a plus sign
        painter.drawRoundedRect(QRectF(2.5, 1.8, 11.0, 12.4), 1.6, 1.6)
        painter.drawLine(QPointF(8.0, 5.2), QPointF(8.0, 10.8))
        painter.drawLine(QPointF(5.2, 8.0), QPointF(10.8, 8.0))
    elif name == "folder":
        painter.drawPolyline(QPolygonF([
            QPointF(1.8, 12.8), QPointF(1.8, 3.2), QPointF(6.0, 3.2), QPointF(7.6, 4.9),
            QPointF(14.2, 4.9), QPointF(14.2, 12.8), QPointF(1.8, 12.8),
        ]))
        painter.drawLine(QPointF(1.8, 7.0), QPointF(14.2, 7.0))
    else:
        raise ValueError(f"Unknown icon name: {name!r}")


def _render_pixmap(name: str, color: str | QColor, size: int) -> QPixmap:
    scale = 2.0
    pixmap = QPixmap(int(size * scale), int(size * scale))
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.scale(size / 16.0, size / 16.0)
    _draw_glyph(painter, name, QColor(color))
    painter.end()
    return pixmap


def make_icon(
    name: str,
    color: str,
    active_color: str | None = None,
    checked_color: str | None = None,
    size: int = 16,
) -> QIcon:
    """Create a crisp high-DPI vector QIcon for Workbench toolbars."""
    icon = QIcon()
    icon.addPixmap(_render_pixmap(name, color, size), QIcon.Normal, QIcon.Off)
    if active_color is not None:
        icon.addPixmap(_render_pixmap(name, active_color, size), QIcon.Active, QIcon.Off)
    if checked_color is not None:
        checked_px = _render_pixmap(name, checked_color, size)
        icon.addPixmap(checked_px, QIcon.Normal, QIcon.On)
        icon.addPixmap(checked_px, QIcon.Active, QIcon.On)
    return icon


# --------------------------------------------------------------------- app logo
LOGO_SURFACE = "#181B21"   # style.DARK.background
LOGO_WIRE = "#4F80FF"      # style.DARK.primary
LOGO_TILES = ("#4FC3F7", "#B388FF", "#FFB74D", "#81C784")  # DS, QML, EV, RES
APP_ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)


def paint_app_logo(painter: QPainter, size: int) -> None:
    """Draw the QML Workbench logo (a four-node flow) in a ``size`` x ``size`` box."""
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    painter.scale(size / 64.0, size / 64.0)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(LOGO_SURFACE))
    painter.drawRoundedRect(QRectF(2, 2, 60, 60), 14, 14)
    # Dataset -> QML -> Evaluation -> Results
    centres = [QPointF(14, 22), QPointF(32, 22), QPointF(50, 22), QPointF(32, 44)]
    painter.setPen(QPen(QColor(LOGO_WIRE), 3.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.drawLine(centres[0], centres[1])
    painter.drawLine(centres[1], centres[2])
    painter.drawLine(centres[2], centres[3])
    painter.setPen(Qt.NoPen)
    for centre, colour in zip(centres, LOGO_TILES):
        painter.setBrush(QColor(colour))
        painter.drawRoundedRect(QRectF(centre.x() - 7, centre.y() - 7, 14, 14), 4, 4)
    painter.restore()


def app_logo_pixmap(size: int) -> QPixmap:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    paint_app_logo(painter, size)
    painter.end()
    return pixmap


def app_icon() -> QIcon:
    """Application icon (window title bar, taskbar, Alt+Tab), drawn at several sizes."""
    icon = QIcon()
    for size in APP_ICON_SIZES:
        icon.addPixmap(app_logo_pixmap(size))
    return icon
