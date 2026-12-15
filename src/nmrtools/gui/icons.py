# SPDX-License-Identifier: GPL-3.0-or-later
"""Window icons, drawn in code (docs/GUI.md, "Windows"): the main window's is a dark tile with
the package name; a Spectra window's is a white tile with one contoured peak per spectrum,
stepping along a diagonal, in the window's own spectrum colours."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtCore, QtGui

SIZES = (16, 24, 32, 48, 64, 128, 256)
MAX_COLORS = 4
_MAIN_FILL, _MAIN_EDGE = "#1f3a5f", "#0f1e33"
_SPECTRA_FILL, _SPECTRA_EDGE = "#ffffff", "#9aa3ad"

_P = QtCore.QPointF


def pick(colors: Sequence[str], k: int = MAX_COLORS) -> list[str]:
    """At most ``k`` of ``colors``: the first, the last and evenly between, so a series keeps
    its two ends. No colours: black."""
    colors = list(colors) or ["#000000"]
    if len(colors) <= k:
        return colors
    return [colors[round(i * (len(colors) - 1) / (k - 1))] for i in range(k)]


def _canvas(size: int, fill: str, edge: str) -> tuple[QtGui.QPixmap, QtGui.QPainter]:
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    s = float(size)
    p.setPen(QtGui.QPen(QtGui.QColor(edge), max(1.0, s / 32)))
    p.setBrush(QtGui.QColor(fill))
    m = s * 0.04
    p.drawRoundedRect(QtCore.QRectF(m, m, s - 2 * m, s - 2 * m), s * 0.16, s * 0.16)
    return pm, p


def spectra_pixmap(colors: Sequence[str], size: int) -> QtGui.QPixmap:
    """The Spectra window icon at ``size`` pixels for spectra drawn in ``colors`` (positive
    contours, in the window's order): one peak per colour (see `pick`), from lower left to
    upper right. Below 20 pixels each peak is a ring around a dot."""
    pm, p = _canvas(size, _SPECTRA_FILL, _SPECTRA_EDGE)
    s = float(size)
    cols = pick(colors)
    n = len(cols)
    small = size < 20
    start, end = _P(s * 0.36, s * 0.64), _P(s * 0.64, s * 0.36)
    p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    for i, col in enumerate(cols):
        c = start + (end - start) * (i / (n - 1) if n > 1 else 0.5)
        color = QtGui.QColor(col)
        p.setPen(QtGui.QPen(color, max(1.2, s / 22)))
        rings = (1,) if small else (1, 2, 3) if n == 1 else (1, 2)
        for j in rings:
            r = s * (0.07 if n == 1 else 0.055) * j + s * 0.025
            p.drawEllipse(c, r * 1.25, r)
        if small:
            p.setBrush(color)
            p.drawEllipse(c, s * 0.06, s * 0.06)
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    p.end()
    return pm


def spectra_icon(colors: Sequence[str]) -> QtGui.QIcon:
    """`spectra_pixmap` at every size in `SIZES`."""
    icon = QtGui.QIcon()
    for z in SIZES:
        icon.addPixmap(spectra_pixmap(colors, z))
    return icon


def main_pixmap(size: int, text: str = "nmr\ntools") -> QtGui.QPixmap:
    """The main window (and application) icon: ``text`` in white on a dark tile. Small sizes
    squeeze it (owner, 15 Dec 2026: acceptable while the package name is not settled)."""
    pm, p = _canvas(size, _MAIN_FILL, _MAIN_EDGE)
    s = float(size)
    font = QtGui.QFont()
    font.setPixelSize(max(5, int(s * 0.24)))
    font.setBold(True)
    p.setFont(font)
    p.setPen(QtGui.QColor("#ffffff"))
    p.drawText(QtCore.QRectF(0, 0, s, s), QtCore.Qt.AlignmentFlag.AlignCenter, text)
    p.end()
    return pm


def main_icon() -> QtGui.QIcon:
    """`main_pixmap` at every size in `SIZES`."""
    icon = QtGui.QIcon()
    for z in SIZES:
        icon.addPixmap(main_pixmap(z))
    return icon
