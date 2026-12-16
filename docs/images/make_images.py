# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the icon images for the README and GitHub from the viewer's own drawing code
(`nmrawr.gui.icons`), so they match the program's icon:

- nmrawr_icon.png: the main icon, 256 pixels (README, PyPI page);
- nmrawr_icon.svg: the same as vector outlines (no font needed to view it);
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
SUBTITLE = "NMR peak-list comparison and peak tracking"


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
    # Qt writes the size in millimetres; give it in pixels, as the PNG
    text = re.sub(r'<svg width="[^"]*" height="[^"]*"', f'<svg width="{ICON}" height="{ICON}"',
                  path.read_text(), count=1)
    path.write_text(text)


def write_social(path: Path) -> None:
    """The wordmark across the middle of the dark tile colour, the subtitle below it; GitHub
    crops the edges in some views, so everything stays well inside."""
    img = QtGui.QImage(SOCIAL_W, SOCIAL_H, QtGui.QImage.Format.Format_ARGB32)
    img.fill(QtGui.QColor(icons._MAIN_FILL))
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.setPen(QtCore.Qt.PenStyle.NoPen)
    box = QtCore.QRectF(SOCIAL_W * 0.17, SOCIAL_H * 0.22, SOCIAL_W * 0.66, SOCIAL_H * 0.40)
    for outline, color in icons.wordmark(icons._WORD, box):
        p.setBrush(QtGui.QColor(color))
        p.drawPath(outline)
    font = QtGui.QFont(icons._WORD_FAMILY)
    font.setPixelSize(34)
    p.setFont(font)
    p.setPen(QtGui.QColor("#c9d3e0"))
    p.drawText(QtCore.QRectF(0, SOCIAL_H * 0.70, SOCIAL_W, 60),
               QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignTop, SUBTITLE)
    p.end()
    img.save(str(path))


def main() -> None:
    app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication(sys.argv)  # noqa: F841
    write_png(HERE / "nmrawr_icon.png")
    write_svg(HERE / "nmrawr_icon.svg")
    write_social(HERE / "nmrawr_social.png")


if __name__ == "__main__":
    main()
