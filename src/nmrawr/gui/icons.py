# SPDX-License-Identifier: GPL-3.0-or-later
"""Window icons, drawn in code (docs/GUI.md, "Windows"): the main window's is a dark tile with
the 'nmRAWR' wordmark; a Spectra window's is a white tile with one contoured peak per spectrum,
stepping along a diagonal, in the window's own spectrum colours."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtCore, QtGui

SIZES = (16, 24, 32, 48, 64, 128, 256)
MAX_COLORS = 4
_MAIN_FILL, _MAIN_EDGE = "#1f3a5f", "#0f1e33"
_SPECTRA_FILL, _SPECTRA_EDGE = "#ffffff", "#9aa3ad"
_WORD, _WORD_FAMILY = "nmRAWR", "DejaVu Sans"
_WORD_NM, _WORD_RAWR = "#ffffff", "#f2b134"
_ITALIC = (2, 5)  # the two R, bold italic
_GAP = 0.05  # between letters, as a fraction of their height
# letters (by position) pulled toward the one before, as fractions of the letter height
_PULL = {3: 0.045, 4: 0.155, 5: 0.16}  # A, W, last R
WORD_FROM = 48  # smallest icon size (pixels) that shows the whole word

_P = QtCore.QPointF


def pick(colors: Sequence[str], k: int = MAX_COLORS) -> list[str]:
    """At most ``k`` of ``colors``: the first, the last and evenly between, so a series keeps
    its two ends. No colours: black."""
    colors = list(colors) or ["#000000"]
    if len(colors) <= k:
        return colors
    return [colors[round(i * (len(colors) - 1) / (k - 1))] for i in range(k)]


def _tile(p: QtGui.QPainter, size: int, fill: str, edge: str) -> None:
    """The rounded tile every icon is drawn on, ``size`` pixels square."""
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    s = float(size)
    p.setPen(QtGui.QPen(QtGui.QColor(edge), max(1.0, s / 32)))
    p.setBrush(QtGui.QColor(fill))
    m = s * 0.04
    p.drawRoundedRect(QtCore.QRectF(m, m, s - 2 * m, s - 2 * m), s * 0.16, s * 0.16)


def _canvas(size: int, fill: str, edge: str) -> tuple[QtGui.QPixmap, QtGui.QPainter]:
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    _tile(p, size, fill, edge)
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


def main_text(size: int) -> str:
    """The letters of the main icon at ``size`` pixels: the whole word from `WORD_FROM` up,
    where it can be read, and its first three letters below."""
    return _WORD if size >= WORD_FROM else _WORD[:3]


def wordmark(text: str, box: QtCore.QRectF,
             nm_color: str = _WORD_NM) -> list[tuple[QtGui.QPainterPath, str]]:
    """The letters of ``text`` ('nmRAWR' or 'nmR') as outlines with their colours, as large as
    fits in ``box`` and centred in it (owner, 16 Dec 2026): every letter the same height (n and
    m enlarged evenly to the R's height), both R bold italic, spaced by `_GAP` with A, W and the
    last R pulled in by `_PULL`; n and m in ``nm_color`` (white on the icon's tile) and RAWR
    amber. The font is condensed bold DejaVu Sans; where it is missing Qt substitutes another,
    which changes the look but not the layout."""
    glyphs, x, h = [], 0.0, 100.0
    for i, ch in enumerate(text):
        font = QtGui.QFont(_WORD_FAMILY)
        font.setPixelSize(round(h))
        font.setBold(True)
        font.setItalic(i in _ITALIC)
        font.setStretch(QtGui.QFont.Stretch.Condensed)
        path = QtGui.QPainterPath()
        path.addText(_P(0, 0), font, ch)
        r = path.boundingRect()
        s = h / r.height()
        x -= _PULL.get(i, 0.0) * h
        path = QtGui.QTransform(s, 0, 0, s, x - r.left() * s, -r.top() * s).map(path)
        glyphs.append(path)
        x = path.boundingRect().right() + _GAP * h
    whole = QtGui.QPainterPath()
    for path in glyphs:
        whole.addPath(path)
    r = whole.boundingRect()
    k = min(box.width() / r.width(), box.height() / r.height())
    fit = QtGui.QTransform(k, 0, 0, k, box.center().x() - r.center().x() * k,
                           box.center().y() - r.center().y() * k)
    return [(fit.map(path), nm_color if i < 2 else _WORD_RAWR)
            for i, path in enumerate(glyphs)]


def paint_main(p: QtGui.QPainter, size: int) -> None:
    """Paint the main icon at ``size`` pixels with ``p`` (a pixmap, or an SVG file for the
    docs): the `wordmark` on a dark tile, 'nmR' below `WORD_FROM` pixels."""
    _tile(p, size, _MAIN_FILL, _MAIN_EDGE)
    text = main_text(size)
    m = size * (0.09 if text == _WORD else 0.12)
    p.setPen(QtCore.Qt.PenStyle.NoPen)
    for path, color in wordmark(text, QtCore.QRectF(m, m, size - 2 * m, size - 2 * m)):
        p.setBrush(QtGui.QColor(color))
        p.drawPath(path)


def main_pixmap(size: int) -> QtGui.QPixmap:
    """The main window (and application) icon (owner, 16 Dec 2026), drawn by `paint_main`."""
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    paint_main(p, size)
    p.end()
    return pm


def main_icon() -> QtGui.QIcon:
    """`main_pixmap` at every size in `SIZES`."""
    icon = QtGui.QIcon()
    for z in SIZES:
        icon.addPixmap(main_pixmap(z))
    return icon
