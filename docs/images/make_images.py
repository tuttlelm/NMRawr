# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the icon images for the README and GitHub from the viewer's own drawing code
(`nmrawr.gui.icons`), so they match the program's icon:

- nmrawr_icon.png: the main icon, 256 pixels (README, PyPI page);
- nmrawr_icon.svg: the same as vector outlines (no font needed to view it);
- nmrawr_wordmark.png / .svg: the letters alone on a transparent background, n and m in the
  tile's blue (for light backgrounds; the README's image);
- nmrawr_wordmark_dark.png / .svg: the same with white n and m, as on the icon (for dark
  backgrounds; the README shows it in GitHub's dark theme);
- nmrawr_social.png: 1280 x 640 for GitHub's social preview (Settings, General, uploaded by
  hand there; GitHub takes no file from the repository for it).

Run after changing the icon: .venv/bin/python docs/images/make_images.py
"""

import os
import re
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtGui, QtSvg  # noqa: E402

from nmrawr.gui import icons  # noqa: E402

HERE = Path(__file__).resolve().parent
ICON = 256
SOCIAL_W, SOCIAL_H = 1280, 640
SUBTITLE = "NMR peak analysis and viewer"
SOCIAL_MARGIN = 0.07  # of the width, each side of the wordmark
SOCIAL_TEXT = 64  # subtitle size, pixels
SOCIAL_GAP = 56  # pixels between the wordmark and the subtitle
WORDMARK_H = 200  # pixels, the tallest letter; the width follows
PAD = 4  # pixels of transparent margin around the letters


def write_png(path: Path) -> None:
    icons.main_pixmap(ICON).save(str(path))


def write_svg(path: Path) -> None:
    gen = QtSvg.QSvgGenerator()
    gen.setFileName(str(path))
    gen.setSize(QtCore.QSize(ICON, ICON))
    gen.setViewBox(QtCore.QRect(0, 0, ICON, ICON))
    gen.setTitle("NMRawr")
    p = QtGui.QPainter(gen)
    icons.paint_main(p, ICON)
    p.end()
    _svg_px(path, ICON, ICON)


def _svg_px(path: Path, w: int, h: int) -> None:
    """Qt writes an SVG's size in millimetres; give it in pixels."""
    text = re.sub(r'<svg width="[^"]*" height="[^"]*"', f'<svg width="{w}" height="{h}"',
                  path.read_text(), count=1)
    path.write_text(text)


def wordmark_letters(nm_color: str) -> tuple[list, int, int]:
    """The wordmark with n and m in ``nm_color``, moved to start at (PAD, PAD), and the
    image size."""
    letters = icons.wordmark(icons._WORD, QtCore.QRectF(0, 0, 100 * WORDMARK_H, WORDMARK_H),
                             nm_color=nm_color)
    whole = QtGui.QPainterPath()
    for outline, _ in letters:
        whole.addPath(outline)
    r = whole.boundingRect()
    letters = [(outline.translated(PAD - r.left(), PAD - r.top()), c) for outline, c in letters]
    return letters, round(r.width()) + 2 * PAD, round(r.height()) + 2 * PAD


def _paint_letters(p: QtGui.QPainter, letters: list) -> None:
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.setPen(QtCore.Qt.PenStyle.NoPen)
    for outline, color in letters:
        p.setBrush(QtGui.QColor(color))
        p.drawPath(outline)


def write_wordmark(png: Path, svg: Path, nm_color: str) -> None:
    letters, w, h = wordmark_letters(nm_color)
    img = QtGui.QImage(w, h, QtGui.QImage.Format.Format_ARGB32)
    img.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(img)
    _paint_letters(p, letters)
    p.end()
    img.save(str(png))
    gen = QtSvg.QSvgGenerator()
    gen.setFileName(str(svg))
    gen.setSize(QtCore.QSize(w, h))
    gen.setViewBox(QtCore.QRect(0, 0, w, h))
    gen.setTitle("NMRawr")
    p = QtGui.QPainter(gen)
    _paint_letters(p, letters)
    p.end()
    _svg_px(svg, w, h)


def write_social(path: Path) -> None:
    """The wordmark across the dark tile colour, the subtitle below it, the two centred
    together; `SOCIAL_MARGIN` of the width is left at each side (some sites crop the edges a
    little)."""
    img = QtGui.QImage(SOCIAL_W, SOCIAL_H, QtGui.QImage.Format.Format_ARGB32)
    img.fill(QtGui.QColor(icons._MAIN_FILL))
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    font = QtGui.QFont(icons._WORD_FAMILY)
    font.setPixelSize(SOCIAL_TEXT)
    text_h = QtGui.QFontMetricsF(font).height()
    m = SOCIAL_W * SOCIAL_MARGIN
    letters = icons.wordmark(icons._WORD, QtCore.QRectF(m, 0, SOCIAL_W - 2 * m, SOCIAL_H))
    whole = QtGui.QPainterPath()
    for outline, _ in letters:
        whole.addPath(outline)
    word = whole.boundingRect()
    top = (SOCIAL_H - (word.height() + SOCIAL_GAP + text_h)) / 2  # the block, centred
    p.setPen(QtCore.Qt.PenStyle.NoPen)
    for outline, color in letters:
        p.setBrush(QtGui.QColor(color))
        p.drawPath(outline.translated(0, top - word.top()))
    p.setFont(font)
    p.setPen(QtGui.QColor("#c9d3e0"))
    p.drawText(QtCore.QRectF(0, top + word.height() + SOCIAL_GAP, SOCIAL_W, text_h),
               QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignTop, SUBTITLE)
    p.end()
    img.save(str(path))


def main() -> None:
    app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication(sys.argv)  # noqa: F841
    write_png(HERE / "nmrawr_icon.png")
    write_svg(HERE / "nmrawr_icon.svg")
    write_wordmark(HERE / "nmrawr_wordmark.png", HERE / "nmrawr_wordmark.svg",
                   icons._MAIN_FILL)
    write_wordmark(HERE / "nmrawr_wordmark_dark.png", HERE / "nmrawr_wordmark_dark.svg",
                   icons._WORD_NM)
    write_social(HERE / "nmrawr_social.png")


if __name__ == "__main__":
    main()
