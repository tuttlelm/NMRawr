# SPDX-License-Identifier: GPL-3.0-or-later
"""Peak lists in the viewer (docs/GUI.md, "Peak lists", "Peak tables and the peak
inspector"): the marks drawn in a Spectra window (`PeakItem`), the window's Peaks tab
(`PeaksTab`) and a table window per list (`PeakTableWindow`).

Peaks are referred to by list name and peak number, never by row (docs/GUI.md, "Principles"
4): the selection is a set of peak numbers per list, shared by every window and table.
"""

from __future__ import annotations

import itertools
import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from nmrtools.gui.keys import ACTIONS
from nmrtools.gui.listfiles import ChangedOnDisk
from nmrtools.gui.peakview import COLOR_BY, LABELS, MARKS, PeakListView, paler
from nmrtools.peaklists import PeakList

if TYPE_CHECKING:
    from nmrtools.gui.spectra_window import Hub, SpectraWindow

log = logging.getLogger(__name__)

MAX_LABELS = 2000  # labels drawn at most in one view (marks are always drawn)
_SWATCH = ("QPushButton {{ background-color: {c}; border: 1px solid #808080; "
           "border-radius: 2px; }} QPushButton:hover {{ border: 2px solid #404040; }}")  # fmt: skip


@dataclass(eq=False)
class PeakEntry:
    """One peak list in one window: how it is shown, the dimensions it is shown with (None:
    it cannot show on the window's axes), and its drawn item."""

    peaklist: PeakList
    view: PeakListView
    item: PeakItem
    dims: tuple[int, int, int | None] | None = None
    n_shown: int = 0
    counts: dict[str, int] = field(default_factory=dict)  # peaks per colour group in view
    # of the planes (hidden groups counted too)
    numbers: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    # every peak's x, y and z as drawn (aliased or as written; z None without one), and folds
    pos: list = field(default_factory=list)
    folds: list = field(default_factory=list)


class PeakItem(pg.GraphicsObject):
    """The peaks of one list in one window: a cross of fixed size on screen or a box (the
    peak's bounds from the list, else its linewidths; a square of the cross's size where
    neither is known) with lines through its centre, and a label beside it. Drawn
    in screen coordinates, only for the peaks in view; each peak in its group's colour (the
    first group drawn over the others), off-plane peaks (when the groups are not the planes) in
    a paler tint of it, selected peaks heavier, with a ring; peaks drawn aliased (``folded``)
    with dashed marks."""

    def __init__(self) -> None:
        super().__init__()
        self.x = self.y = self.wx = self.wy = np.zeros(0)
        self.text: list[str] = []
        self.selected = np.zeros(0, bool)
        self.group = np.zeros(0, int)
        self.offset = (np.zeros(0), np.zeros(0))
        self.tinted = np.zeros(0, bool)  # drawn in a paler tint of the group's colour
        self.folded = np.zeros(0, bool)  # drawn where they alias: dashed marks
        self.fixed = np.zeros(0, bool)  # kept in place by re-centring: a lock beside the mark
        self.colors: list[str] = ["#000000"]
        self.mark = "cross"
        self.size = 6
        self.label_size = 8.0
        self.labels_hidden = False  # too many in view to label

    def set_peaks(self, x, y, wx, wy, text: list[str], selected, group=None,
                  tinted=None, folded=None, fixed=None) -> None:  # fmt: skip
        """Peaks at ``x``, ``y`` (ppm) with linewidths ``wx``, ``wy``; ``group``: each peak's
        colour group (all the first, by default); ``tinted``: drawn in a paler tint of it (the
        off-plane peaks, when the groups are not the planes)."""
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        self.wx, self.wy = np.asarray(wx, float), np.asarray(wy, float)
        self.text, self.selected = text, np.asarray(selected, bool)
        self.offset = (np.zeros(len(self.x)), np.zeros(len(self.x)))
        self.group = np.zeros(len(self.x), int) if group is None else np.asarray(group, int)
        self.tinted = np.zeros(len(self.x), bool) if tinted is None \
            else np.asarray(tinted, bool)  # fmt: skip
        self.folded = np.zeros(len(self.x), bool) if folded is None \
            else np.asarray(folded, bool)  # fmt: skip
        self.fixed = np.zeros(len(self.x), bool) if fixed is None \
            else np.asarray(fixed, bool)  # fmt: skip
        self.prepareGeometryChange()
        self.update()

    def set_offset(self, mask: np.ndarray | None, dx: float, dy: float) -> None:
        """Draw the peaks in ``mask`` moved by (``dx``, ``dy``) ppm (a drag in progress);
        None or zero: where they are."""
        n = len(self.x)
        ox, oy = np.zeros(n), np.zeros(n)
        if mask is not None and len(mask) == n:
            ox[mask], oy[mask] = dx, dy
        self.offset = (ox, oy)
        self.update()

    def set_style(self, colors: list[str], mark: str, size: int,
                  label_size: float = 8.0) -> None:  # fmt: skip
        """``colors``: one per colour group; ``label_size`` in points."""
        self.colors, self.mark, self.size = list(colors), mark, int(size)
        self.label_size = float(label_size)
        self.update()

    def boundingRect(self) -> QtCore.QRectF:  # noqa: N802 (Qt's name)
        # marks have a size on screen, not in ppm: the whole view, drawn only where peaks are
        vb = self.getViewBox()
        if vb is None or not len(self.x):
            return QtCore.QRectF()
        return vb.viewRect()

    def viewRangeChanged(self) -> None:  # noqa: N802 (pyqtgraph's name)
        self.prepareGeometryChange()

    def paint(self, painter, option, widget=None) -> None:
        if not len(self.x):
            return
        t = painter.transform()
        sx, sy, dx, dy = t.m11(), t.m22(), t.dx(), t.dy()
        ox, oy = self.offset if len(self.offset[0]) == len(self.x) else (0.0, 0.0)
        px, py = sx * (self.x + ox) + dx, sy * (self.y + oy) + dy
        view = self.boundingRect()
        xs = sorted((sx * view.left() + dx, sx * view.right() + dx))
        ys = sorted((sy * view.top() + dy, sy * view.bottom() + dy))
        pad = self.size + 2
        inside = ((px >= xs[0] - pad) & (px <= xs[1] + pad)
                  & (py >= ys[0] - pad) & (py <= ys[1] + pad))  # fmt: skip
        idx = np.flatnonzero(inside)
        painter.save()
        painter.resetTransform()
        colors = {(g, tint): QtGui.QColor(paler(c) if tint else c)
                  for g, c in enumerate(self.colors) for tint in (False, True)}  # fmt: skip
        s = self.size
        hw, hh = np.abs(sx * self.wx) / 2, np.abs(sy * self.wy) / 2
        # tinted (off-plane) first, then the last group first, so the first group on the planes
        # shown (on-plane, assigned...) is drawn over the others
        order = [(g, tint, heavy) for tint in (True, False)
                 for g in reversed(range(len(self.colors))) for heavy in (False, True)]  # fmt: skip
        folded = self.folded if len(self.folded) == len(self.x) else np.zeros(len(self.x), bool)
        fixed = self.fixed if len(self.fixed) == len(self.x) else np.zeros(len(self.x), bool)
        for (g, tint, heavy), dashed in itertools.product(order, (False, True)):
            pen = QtGui.QPen(colors[g, tint], 2.0 if heavy else 1.0)
            pen.setCosmetic(True)
            if dashed:
                pen.setDashPattern([2.0, 2.0])
            painter.setPen(pen)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            pick = (self.selected[idx] == heavy) & (self.group[idx] == g) \
                & (self.tinted[idx] == tint) & (folded[idx] == dashed)  # fmt: skip
            for i in idx[pick]:
                cx, cy = float(px[i]), float(py[i])
                if self.mark == "box":
                    # the bounds (or widths) with lines through the centre across it (owner,
                    # 16 Dec 2026: the centre is seen); a square where neither is known
                    known = np.isfinite(hw[i]) and np.isfinite(hh[i]) and hw[i] > 0 and hh[i] > 0
                    bx, by = (float(hw[i]), float(hh[i])) if known else (s, s)
                    painter.drawRect(QtCore.QRectF(cx - bx, cy - by, 2 * bx, 2 * by))
                    painter.drawLine(QtCore.QLineF(cx - bx, cy, cx + bx, cy))
                    painter.drawLine(QtCore.QLineF(cx, cy - by, cx, cy + by))
                else:
                    painter.drawLine(QtCore.QLineF(cx - s, cy, cx + s, cy))
                    painter.drawLine(QtCore.QLineF(cx, cy - s, cx, cy + s))
                if heavy:
                    painter.drawEllipse(QtCore.QPointF(cx, cy), s + 3, s + 3)
                if fixed[i]:
                    reach = max(s, float(hw[i])) if self.mark == "box" and np.isfinite(hw[i]) \
                        else s  # fmt: skip
                    low = max(s, float(hh[i])) if self.mark == "box" and np.isfinite(hh[i]) \
                        else s  # fmt: skip
                    draw_lock(painter, cx - reach - 2, cy + low + 2)
        self.labels_hidden = len(idx) > MAX_LABELS
        if self.text and not self.labels_hidden:
            font = painter.font()
            font.setPointSizeF(max(4.0, self.label_size))
            painter.setFont(font)
            for i in idx:
                if self.text[i]:
                    painter.setPen(QtGui.QPen(colors[int(self.group[i]), bool(self.tinted[i])]))
                    # beside the mark: right of the cross, or of the box when it is wider
                    reach = max(s, float(hw[i])) if self.mark == "box" and np.isfinite(hw[i]) \
                        else s  # fmt: skip
                    at = QtCore.QPointF(float(px[i]) + reach + 2, float(py[i]) - s / 2)
                    painter.drawText(at, self.text[i])
        painter.restore()


def draw_lock(painter: QtGui.QPainter, right: float, top: float, size: float = 10.0) -> None:
    """A small padlock (fixed peaks; owner, 16 Dec 2026) ``size`` pixels high with its top right
    corner at (``right``, ``top``), in the painter's pen colour: a filled body and a shackle
    (two legs and an arch), drawn as shapes so it looks the same on every system (no font has to
    have the sign)."""
    w, h = size * 0.8, size * 0.5
    body = QtCore.QRectF(right - w, top + size - h, w, h)
    sw = w * 0.56  # the shackle's width
    left = right - w + (w - sw) / 2
    shackle = QtGui.QPainterPath()
    shackle.moveTo(left, body.top())
    shackle.lineTo(left, top + sw / 2)
    shackle.arcTo(QtCore.QRectF(left, top, sw, sw), 180, -180)
    shackle.lineTo(left + sw, body.top())
    painter.save()
    pen = QtGui.QPen(painter.pen().color(), 1.5)
    pen.setCosmetic(True)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    painter.drawPath(shackle)
    painter.setPen(QtCore.Qt.PenStyle.NoPen)
    painter.setBrush(pen.color())
    painter.drawRect(body)
    painter.restore()


def dim_text(pl: PeakList, dim: int) -> str:
    """A list dimension as the dropdowns show it: ``HN (1H, dim 1)``."""
    d = pl.dims[dim]
    return f"{d.name} ({d.nucleus or '?'}, dim {dim + 1})"


class PeaksTab(QtWidgets.QWidget):
    """The Peaks tab of a Spectra window's settings: one row per peak list shown in the window,
    with whether it is the list edited (picked and added peaks go there), what its peaks are
    coloured by and each group's box and colour (as + and - for contours), mark, size, labels,
    which of its dimensions go on x, y and z, and how many planes off-plane peaks reach; above
    them, picking and editing (docs/GUI.md, "Peak lists", step B)."""

    COLUMNS = ("shown", "edit", "list", "peaks", "colour by", "groups", "mark", "size",
               "labels", "label size", "x", "y", "z", "planes ±", "alias")
    TICKS = ("shown", "alias")  # tick-box columns that take Select all and Select none

    @classmethod
    def col(cls, name: str) -> int:
        return cls.COLUMNS.index(name)

    def __init__(self, window: SpectraWindow) -> None:
        super().__init__()
        self.window_ = window
        lay = QtWidgets.QVBoxLayout(self)
        buttons = QtWidgets.QHBoxLayout()
        self.add_button = QtWidgets.QToolButton()
        self.add_button.setText("Add list")
        self.add_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.add_menu = QtWidgets.QMenu(self)
        self.add_menu.aboutToShow.connect(self._fill_add_menu)
        self.add_button.setMenu(self.add_menu)
        buttons.addWidget(self.add_button)
        for text, slot in (("Remove", self._remove), ("Table", self._table),
                           ("Save...", self._save)):  # fmt: skip
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        buttons.addStretch(1)
        lay.addLayout(buttons)

        ed = window.editor
        pick = QtWidgets.QHBoxLayout()
        self.pick_buttons = {}
        for text, tip, slot in (
            ("Pick view", "pick every maximum above the threshold in the view",
             lambda: ed.pick_region(box=False)),
            ("Pick box", "pick every maximum above the threshold between the crosshairs",
             lambda: ed.pick_region(box=True)),
        ):  # fmt: skip
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            pick.addWidget(b)
            self.pick_buttons[text] = b
        pick.addWidget(QtWidgets.QLabel("threshold"))
        self.threshold = QtWidgets.QDoubleSpinBox()
        self.threshold.setRange(1.0, 1000.0)
        self.threshold.setDecimals(1)
        self.threshold.setSuffix(" × noise")
        self.threshold.setValue(ed.pick.threshold)
        self.threshold.valueChanged.connect(lambda v: setattr(ed.pick, "threshold", float(v)))
        pick.addWidget(self.threshold)
        self.sign = QtWidgets.QComboBox()
        self.sign.addItems(["positive", "negative", "both"])
        self.sign.setCurrentText(ed.pick.sign)
        self.sign.currentTextChanged.connect(lambda s: setattr(ed.pick, "sign", s))
        pick.addWidget(self.sign)
        pick.addWidget(QtWidgets.QLabel("leave out 1H"))
        self.exclude = QtWidgets.QLineEdit()
        self.exclude.setPlaceholderText("e.g. 4.6-4.9")
        self.exclude.setToolTip("a 1H range not picked (the water line), in ppm: low-high; "
                                "empty: none")  # fmt: skip
        self.exclude.setMaximumWidth(110)
        self.exclude.editingFinished.connect(self._set_exclude)
        pick.addWidget(self.exclude)
        pick.addStretch(1)
        lay.addLayout(pick)

        edit = QtWidgets.QHBoxLayout()
        for name, text in (("pick_peak", "Pick one"), ("add_peak", "Add at crosshair"),
                           ("delete_peaks", "Delete"), ("recentre_peaks", "Re-centre"),
                           ("fix_peaks", "Fix"), ("undo", "Undo")):  # fmt: skip
            b = QtWidgets.QPushButton(text)
            if name == "fix_peaks":
                b.setToolTip("Fix the selected peaks: re-centring leaves them where they are "
                             "(a lock beside the mark); when all are fixed, free them")  # fmt: skip
            b.clicked.connect(lambda checked=False, n=name: window.do(n))
            self.pick_buttons[name] = b
            edit.addWidget(b)
        edit.addWidget(QtWidgets.QLabel("selection mode (M): click, box or Ctrl to select; "
                                        "Shift + drag moves"))  # fmt: skip
        edit.addStretch(1)
        lay.addLayout(edit)
        self._group_boxes: list[dict[str, QtWidgets.QCheckBox]] = []
        self.grid = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.grid.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.grid.verticalHeader().hide()
        self.grid.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.grid.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        tick_header(self.grid, self.COLUMNS, self.TICKS, self.set_all)
        self.grid.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self._cell_menu)
        lay.addWidget(self.grid)
        self.note = QtWidgets.QLabel()
        lay.addWidget(self.note)

    # ---------------------------------------------------------------- actions

    def _fill_add_menu(self) -> None:
        w = self.window_
        self.add_menu.clear()
        shown = {id(e.peaklist) for e in w.peak_entries}
        for pl in w.hub.workspace.peaklists:
            if id(pl) not in shown:
                act = self.add_menu.addAction(f"{pl.name} ({pl.describe()})")
                act.triggered.connect(lambda checked=False, p=pl: w.add_peaklist(p))
        if self.add_menu.actions():
            self.add_menu.addSeparator()
        self.add_menu.addAction("Open file...", self._open_file)

    def _open_file(self) -> None:
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Open peak lists", "", PEAKLIST_FILTER)  # fmt: skip
        for pl in self.window_.hub.open_peaklists(paths, self):
            self.window_.add_peaklist(pl)

    def _set_exclude(self) -> None:
        text = self.exclude.text().strip()
        ed = self.window_.editor
        if not text:
            ed.pick.exclude_h = None
            return
        try:
            lo, hi = (float(v) for v in text.replace(" ", "").split("-", 1))
        except ValueError:
            self.exclude.setStyleSheet("QLineEdit { color: #b00000; }")
            self.window_.statusBar().showMessage("leave out 1H: low-high in ppm, e.g. 4.6-4.9",
                                                 5000)  # fmt: skip
            return
        self.exclude.setStyleSheet("")
        ed.pick.exclude_h = (min(lo, hi), max(lo, hi))

    def show_tips(self) -> None:
        """The keys of each button, in its tooltip."""
        keymap = self.window_.hub.keymap
        for name, b in self.pick_buttons.items():
            if name in ACTIONS:
                keys = ", ".join(keymap.get(name, ()))
                b.setToolTip(f"{ACTIONS[name]} ({keys})" if keys else ACTIONS[name])

    def show_target(self) -> None:
        """Tick the list edited (its row's box), untick the others."""
        target = self.window_.editor.target
        for row, e in enumerate(self.window_.peak_entries):
            cell = self.grid.cellWidget(row, self.col("edit"))
            if cell is not None:
                box = cell.box
                box.blockSignals(True)
                box.setChecked(e.peaklist is target)
                box.blockSignals(False)

    def _set_target(self, e: PeakEntry, on: bool) -> None:
        self.window_.editor.set_target(e.peaklist if on else None)

    def _save(self) -> None:
        e = self.current() or self.window_.editor.target_entry()
        if e is not None:
            save_dialog(self, self.window_.hub, e.peaklist)

    def current(self):
        row = self.grid.currentRow()
        entries = self.window_.peak_entries
        return entries[row] if 0 <= row < len(entries) else None

    def _remove(self) -> None:
        e = self.current()
        if e is not None:
            self.window_.remove_peaklist(e.peaklist)

    def _table(self) -> None:
        e = self.current()
        if e is not None:
            self.window_.hub.show_table(e.peaklist)

    # ---------------------------------------------------------------- contents

    def rebuild(self) -> None:
        w = self.window_
        # the old cell widgets are deleted by Qt later; hidden now, so none is drawn under the
        # new ones meanwhile
        for r in range(self.grid.rowCount()):
            for c in range(self.grid.columnCount()):
                cell = self.grid.cellWidget(r, c)
                if cell is not None:
                    cell.hide()
        self.grid.clearContents()
        self.grid.setRowCount(len(w.peak_entries))
        self._group_boxes = []
        for row, e in enumerate(w.peak_entries):
            v, pl = e.view, e.peaklist
            box = QtWidgets.QCheckBox()
            box.setChecked(v.shown)
            box.toggled.connect(lambda on, e=e: self._set(e, "shown", on))
            self.grid.setCellWidget(row, self.col("shown"), check_cell(box))
            target = QtWidgets.QCheckBox()
            target.setChecked(pl is w.editor.target)
            target.setToolTip("the list edited: picked and added peaks go here (one per window; "
                              "none: a new list for the dataset picked)")  # fmt: skip
            target.toggled.connect(lambda on, e=e: self._set_target(e, on))
            self.grid.setCellWidget(row, self.col("edit"), check_cell(target))
            name = pl.name + (" *" if w.hub.is_modified(pl) else "")
            item = QtWidgets.QTableWidgetItem(name)
            item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            item.setToolTip(f"{pl.describe()}\n{pl.path or 'not saved yet'}"
                            + ("\n* changed since read or saved" if w.hub.is_modified(pl)
                               else ""))  # fmt: skip
            self.grid.setItem(row, self.col("list"), item)
            by = QtWidgets.QComboBox()
            by.addItems(COLOR_BY)
            by.setCurrentText(v.color_by)
            by.setToolTip("planes: on the planes shown, or off-plane; assigned: a label in any "
                          "dimension, or none; labelled dimensions: a label in every "
                          "dimension, some, or none; sign: positive or negative height")
            by.currentTextChanged.connect(lambda text, e=e: self._color_by(e, text))
            self.grid.setCellWidget(row, self.col("colour by"), by)
            self.grid.setCellWidget(row, self.col("groups"), self._groups(e))
            mark = QtWidgets.QComboBox()
            mark.addItems(MARKS)
            mark.setCurrentText(v.mark)
            mark.setToolTip("cross: a fixed size on screen; box: the peak's bounds from the "
                            "list, else its linewidths (a square of the cross's size where it "
                            "has neither, as in tracker output)")
            mark.currentTextChanged.connect(lambda text, e=e: self._set(e, "mark", text))
            self.grid.setCellWidget(row, self.col("mark"), mark)
            size = QtWidgets.QSpinBox()
            size.setRange(2, 30)
            size.setValue(v.size)
            size.setToolTip("cross size in pixels")
            size.valueChanged.connect(lambda n, e=e: self._set(e, "size", n))
            self.grid.setCellWidget(row, self.col("size"), size)
            labels = QtWidgets.QComboBox()
            labels.addItems(LABELS)
            labels.setCurrentText(v.labels)
            labels.setToolTip("label: the 1H dimension's label, else the first dimension "
                              "labelled; x label, y label: the label of the dimension on that "
                              "axis (in a 13C plane, CA or CB); number: the peak "
                              "number")  # fmt: skip
            labels.currentTextChanged.connect(lambda text, e=e: self._set(e, "labels", text))
            self.grid.setCellWidget(row, self.col("labels"), labels)
            font = QtWidgets.QDoubleSpinBox()
            font.setRange(4.0, 36.0)
            font.setDecimals(1)
            font.setSingleStep(0.5)
            font.setSuffix(" pt")
            font.setValue(v.label_size)
            font.setToolTip("label font size in points")
            font.valueChanged.connect(lambda x, e=e: self._set(e, "label_size", float(x)))
            self.grid.setCellWidget(row, self.col("label size"), font)
            for k, axis in enumerate("xyz"):
                self.grid.setCellWidget(row, self.col(axis), self._dim_box(e, k))
            planes = QtWidgets.QSpinBox()
            planes.setRange(0, 99)
            planes.setValue(v.planes)
            planes.setToolTip("off-plane peaks: shown up to this many planes beyond those "
                              "shown (0: on-plane only)")
            planes.valueChanged.connect(lambda n, e=e: self._set(e, "planes", n))
            self.grid.setCellWidget(row, self.col("planes ±"), planes)
            alias = QtWidgets.QCheckBox()
            alias.setChecked(v.alias)
            alias.setToolTip("Peaks outside the spectrum drawn where they alias into it, dashed, "
                             "with their folds after the label (off: where the list puts "
                             "them)")  # fmt: skip
            alias.toggled.connect(lambda on, e=e: self._set(e, "alias", on))
            self.grid.setCellWidget(row, self.col("alias"), check_cell(alias))
            count = QtWidgets.QTableWidgetItem()
            count.setFlags(count.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.grid.setItem(row, self.col("peaks"), count)
        self.grid.resizeColumnsToContents()
        self._fit_groups()
        self.refresh()

    def _groups(self, e: PeakEntry, row: int | None = None) -> QtWidgets.QWidget:
        """A box (shown or hidden) and a colour per group of the list's colouring; its boxes
        kept for row ``row`` (appended when None)."""
        v = e.view
        cell = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(cell)
        lay.setContentsMargins(2, 0, 2, 0)
        lay.setSpacing(4)
        boxes = {}
        for g in v.groups:
            box = QtWidgets.QCheckBox(g)
            box.setChecked(v.group_shown(g))
            box.setToolTip(f"show the {g} peaks")
            box.toggled.connect(lambda on, e=e, g=g: self._show_group(e, g, on))
            swatch = QtWidgets.QPushButton()
            swatch.setFixedSize(22, 16)
            swatch.setStyleSheet(_SWATCH.format(c=v.group_color(g)))
            swatch.setToolTip(f"colour of the {g} peaks")
            swatch.clicked.connect(lambda checked=False, e=e, g=g: self._pick_color(e, g))
            lay.addWidget(box)
            lay.addWidget(swatch)
            boxes[g] = box
        lay.addStretch(1)
        if row is None:
            self._group_boxes.append(boxes)
        else:
            self._group_boxes[row] = boxes
        return cell

    def _color_by(self, e: PeakEntry, mode: str) -> None:
        """Colour ``e``'s peaks by ``mode``: only its groups cell is made again (the combo box
        that called stays)."""
        e.view.color_by = mode
        row = self.window_.peak_entries.index(e)
        col = self.col("groups")
        old = self.grid.cellWidget(row, col)
        if old is not None:
            old.hide()  # deleted later by Qt; hidden now, so it is not drawn under the new one
        self.grid.removeCellWidget(row, col)
        cell = self._groups(e, row)
        self.grid.setCellWidget(row, col, cell)
        self._fit_groups()
        self.window_.update_peaks([e])

    def _fit_groups(self) -> None:
        """The groups column as wide as its widest cell (cell widgets are not measured by
        resizeColumnsToContents)."""
        col = self.col("groups")
        widths = [self.grid.cellWidget(r, col).sizeHint().width()
                  for r in range(self.grid.rowCount()) if self.grid.cellWidget(r, col)]  # fmt: skip
        if widths:
            self.grid.setColumnWidth(col, max(widths) + 4)

    def _show_group(self, e: PeakEntry, group: str, on: bool) -> None:
        e.view.show_group(group, on)
        self.window_.update_peaks([e])

    def _dim_box(self, e: PeakEntry, k: int) -> QtWidgets.QComboBox:
        """The list dimension on window axis ``k`` (0 x, 1 y, 2 z); z may be none."""
        w, pl = self.window_, e.peaklist
        box = QtWidgets.QComboBox()
        want = (w.axes.x, w.axes.y, w.axes.z)[k] if w.axes is not None else None
        if k == 2:
            box.addItem("none", None)
        for d in range(pl.ndim):
            box.addItem(dim_text(pl, d), d)
        current = e.dims[k] if e.dims is not None else None
        box.setCurrentIndex(max(0, box.findData(current)))
        if current is not None and pl.nuclei[current] != want:
            box.setStyleSheet("QComboBox { color: #b35900; }")
            box.setToolTip(f"{want} window axis, dimension of {pl.nuclei[current]}")
        box.activated.connect(lambda i, e=e, k=k, b=box: self._pick_dim(e, k, b.itemData(i)))
        return box

    def _pick_dim(self, e: PeakEntry, k: int, dim: int | None) -> None:
        dims = list(e.dims) if e.dims is not None else [0, 1 if e.peaklist.ndim > 1 else 0, None]
        if dim is not None and dim in dims and dims.index(dim) != k:
            dims[dims.index(dim)] = dims[k]  # picking one already used swaps them
        dims[k] = dim
        self.window_.set_peak_dims(e, tuple(dims))

    def refresh(self) -> None:
        """The counts of peaks shown."""
        w = self.window_
        hidden = []
        for row, e in enumerate(w.peak_entries):
            name = self.grid.item(row, self.col("list"))
            if name is not None:
                name.setText(e.peaklist.name + (" *" if w.hub.is_modified(e.peaklist) else ""))
            item = self.grid.item(row, self.col("peaks"))
            if item is None:
                continue
            if e.dims is None:
                item.setText("not shown")
                item.setToolTip("its nuclei do not match the window's axes: choose its "
                                "dimensions")  # fmt: skip
            else:
                item.setText(f"{e.n_shown} of {len(e.peaklist.peaks)}")
                item.setToolTip("peaks drawn: on the planes shown and off-plane within the "
                                "planes ± set, less the groups hidden" if e.dims[2] is not None
                                else "peaks drawn: all but the groups hidden "
                                     "(no dimension on z)")  # fmt: skip
            boxes = self._group_boxes[row] if row < len(self._group_boxes) else {}
            for g, box in boxes.items():
                box.setText(f"{g} ({e.counts.get(g, 0)})")
            if e.item.labels_hidden:
                hidden.append(e.peaklist.name)
        self.grid.resizeColumnToContents(self.col("peaks"))
        self._fit_groups()
        self.note.setText(f"labels not drawn (over {MAX_LABELS} peaks in view): "
                          + ", ".join(hidden) if hidden else "")  # fmt: skip

    def _set(self, e: PeakEntry, name: str, value) -> None:
        setattr(e.view, name, value)
        self.window_.update_peaks([e])

    def set_all(self, name: str, on: bool) -> None:
        """Tick (or untick) the column ``name`` (`TICKS`) for every list."""
        for e in self.window_.peak_entries:
            setattr(e.view, name, on)
        self.window_.update_peaks()
        self.rebuild()

    def _cell_menu(self, pos: QtCore.QPoint) -> None:
        col = self.grid.columnAt(pos.x())
        if self.grid.rowAt(pos.y()) < 0 or not 0 <= col < len(self.COLUMNS) \
                or self.COLUMNS[col] not in self.TICKS:  # fmt: skip
            return
        menu = QtWidgets.QMenu(self)
        tick_actions(menu, self.COLUMNS[col], self.set_all, prefix=True)
        menu.exec(self.grid.viewport().mapToGlobal(pos))

    def _pick_color(self, e: PeakEntry, group: str) -> None:
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(e.view.group_color(group)), self,
                                            f"{e.peaklist.name}: {group}")  # fmt: skip
        if c.isValid():
            e.view.set_group_color(group, c.name())
            self.window_.update_peaks([e])
            self.rebuild()


_NUMBER = re.compile(r"(-?\d+)")
_RESIDUE = re.compile(r"^([a-z]*)(-?\d+)(.*)$")


def natural_key(text: str) -> str:
    """A key that sorts labels by their numbers as numbers (``2.HN`` before ``10.HN``,
    ``-5.HN`` before ``0.HN``, ``W103.HE1`` by 103), case aside; empty last."""
    if not text:
        return "\uffff"
    text = text.lower()
    m = _RESIDUE.match(text)
    if m:  # a residue name before the number sorts after it
        text = f"{m[2]}{m[3]} {m[1]}"
    parts = _NUMBER.split(text)
    return "".join(f"{int(p) + 1_000_000_000:011d}" if k % 2 else p
                   for k, p in enumerate(parts))  # fmt: skip


SAVE_FILTERS = {".nef": "NEF, everything kept (*.nef)",
                ".xpk": "NMRViewJ (*.xpk)",
                ".list": "Sparky (*.list)"}  # fmt: skip


def not_kept(pl: PeakList, suffix: str) -> list[str]:
    """What saving ``pl`` as ``suffix`` would leave out, as words ("3 fixed peaks"); NEF keeps
    everything (docs/GUI.md, "Peak lists", "Writing")."""
    from nmrtools import io

    suffix = suffix.lower()
    if suffix == ".nef":
        return []
    if suffix == ".list":
        return io.sparky_not_kept(pl)
    n = int(pl.peaks["fixed"].sum())
    return [f"{n} fixed peak" + ("s" if n != 1 else "")] if n else []


def save_dialog(parent: QtWidgets.QWidget, hub: Hub, pl: PeakList,
                suffix: str | None = None) -> str | None:  # fmt: skip
    """Ask where to save ``pl``: by default a new file beside the one read,
    ``<name>_edited`` in the list's format while it holds nothing that format leaves out, else
    (and for a new list) NEF; ``suffix`` chooses. Choosing a file that exists asks first
    (saying so when another program changed it since it was read or saved here), and a copy of
    the old one is kept. Returns the path saved, or None."""
    from pathlib import Path

    own = Path(pl.path).suffix.lower() if pl.path else ""
    if suffix is None:
        suffix = own if own in SAVE_FILTERS and not not_kept(pl, own) else ".nef"
    if pl.path:
        old = Path(pl.path)
        start = old.with_name(f"{old.stem}_edited{suffix}")
    else:
        start = Path(f"{pl.name.replace(' ', '_')}{suffix}")
    filters = [SAVE_FILTERS[suffix]] + [f for s, f in SAVE_FILTERS.items() if s != suffix]
    chosen, chosen_filter = QtWidgets.QFileDialog.getSaveFileName(
        parent, f"Save {pl.name}", str(start), ";;".join(filters))  # fmt: skip
    if not chosen:
        return None
    target = Path(chosen)
    if target.suffix.lower() not in SAVE_FILTERS:
        by_filter = {f: s for s, f in SAVE_FILTERS.items()}
        target = target.with_name(target.name + by_filter.get(chosen_filter, suffix))
    if target.exists():
        changed = hub.files.state(target) == "changed"
        answer = QtWidgets.QMessageBox.question(
            parent, "Save peak list",
            f"{target} exists"
            + (" and was changed by another program since it was read or saved here"
               if changed else "")
            + f". Overwrite it? A copy is kept as {target.name}.bak.",
            QtWidgets.QMessageBox.StandardButton.Ok | QtWidgets.QMessageBox.StandardButton.Cancel)
        if answer != QtWidgets.QMessageBox.StandardButton.Ok:
            return None
    return save_to(parent, hub, pl, target, overwrite=True)


def save_to(parent: QtWidgets.QWidget, hub: Hub, pl: PeakList, path,
            overwrite: bool = False) -> str | None:  # fmt: skip
    """Save ``pl`` to ``path``. When its format leaves out something the list holds (fixed
    peaks in ``.xpk``), ask first (`ask_not_kept`): save as NEF instead, save without it, or
    not save. When another program changed the file since it was read or saved here (and not
    ``overwrite``), ask (`ask_changed_on_disk`): save to another file, overwrite (a copy of
    the other version kept), or not save. Returns the path saved, or None."""
    from pathlib import Path

    lost = not_kept(pl, Path(path).suffix)
    if lost:
        answer = ask_not_kept(parent, pl, path, lost)
        if answer == "nef":
            return save_dialog(parent, hub, pl, suffix=".nef")
        if answer != "without":
            return None
    try:
        return str(hub.save_peaklist(pl, path, overwrite=overwrite))
    except ChangedOnDisk:
        answer = ask_changed_on_disk(parent, pl, path)
        if answer == "save as":
            return save_dialog(parent, hub, pl)
        if answer == "overwrite":
            return _save_over(parent, hub, pl, path)
        return None
    except OSError as exc:
        QtWidgets.QMessageBox.warning(parent, "Save peak list", f"{path}\n\n{exc}")
        return None


def _save_over(parent, hub: Hub, pl: PeakList, path) -> str | None:
    try:
        return str(hub.save_peaklist(pl, path, overwrite=True))
    except OSError as exc:
        QtWidgets.QMessageBox.warning(parent, "Save peak list", f"{path}\n\n{exc}")
        return None


def ask_not_kept(parent: QtWidgets.QWidget, pl: PeakList, path, lost: list[str]) -> str | None:
    """Saving ``pl`` as ``path``, whose format leaves out ``lost``: "nef" (Save as NEF...),
    "without" (save, leaving them out) or None (cancel)."""
    from pathlib import Path

    suffix = Path(path).suffix
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Icon.Question)
    box.setWindowTitle("Save peak list")
    box.setText(f"Saving {pl.name} as {suffix} leaves out:")
    box.setInformativeText("\n".join(f"\u2022 {w}" for w in lost)
                           + "\n\nNEF, nmrtools' own list format, keeps everything.")  # fmt: skip
    nef = box.addButton("Save as NEF...", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
    without = box.addButton(f"Save {suffix} without them",
                            QtWidgets.QMessageBox.ButtonRole.DestructiveRole)  # fmt: skip
    box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(nef)
    box.exec()
    return {id(nef): "nef", id(without): "without"}.get(id(box.clickedButton()))


def ask_changed_on_disk(parent: QtWidgets.QWidget, pl: PeakList, path) -> str | None:
    """Saving ``pl`` to ``path``, changed by another program since it was read or saved here:
    "save as", "overwrite" or None (cancel)."""
    from pathlib import Path

    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
    box.setWindowTitle("Save peak list")
    box.setText(f"{Path(path).name} was changed by another program since it was read or "
                "saved here.")  # fmt: skip
    box.setInformativeText(f"Saving {pl.name} over it replaces that version (a copy of it is "
                           f"kept as {Path(path).name}.bak).")  # fmt: skip
    save_as = box.addButton("Save as...", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
    over = box.addButton("Overwrite", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
    box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(save_as)
    box.exec()
    return {id(save_as): "save as", id(over): "overwrite"}.get(id(box.clickedButton()))


def check_cell(box: QtWidgets.QCheckBox) -> QtWidgets.QWidget:
    """``box`` centred in a table cell: a holder to set as the cell widget, with the box as
    ``holder.box``."""
    holder = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(holder)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(box, 0, QtCore.Qt.AlignmentFlag.AlignCenter)
    holder.box = box
    return holder


def tick_actions(menu: QtWidgets.QMenu, column: str, set_all, prefix: bool = False) -> None:
    """Add "Select all" and "Select none" for the tick-box column ``column`` to ``menu``
    (``set_all(column, on)``); with ``prefix``, named after the column."""
    lead = f"{column}: " if prefix else ""
    menu.addAction(f"{lead}Select all", lambda: set_all(column, True))
    menu.addAction(f"{lead}Select none", lambda: set_all(column, False))


def tick_header(grid: QtWidgets.QTableWidget, columns, ticks, set_all) -> None:
    """A right click on the header of a tick-box column of ``grid`` (``ticks``, by name in
    ``columns``): Select all, Select none."""
    header = grid.horizontalHeader()
    header.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)

    def menu_at(pos: QtCore.QPoint) -> None:
        col = header.logicalIndexAt(pos)
        if not 0 <= col < len(columns) or columns[col] not in ticks:
            return
        menu = QtWidgets.QMenu(grid)
        tick_actions(menu, columns[col], set_all)
        menu.exec(header.mapToGlobal(pos))

    header.customContextMenuRequested.connect(menu_at)
    for name in ticks:
        item = grid.horizontalHeaderItem(columns.index(name))
        tip = item.toolTip()
        item.setToolTip((tip + "\n" if tip else "") + "Right click: select all or none")


PEAKLIST_FILTER = ("Peak lists (*.xpk *.list *.str *.nef);;NMRViewJ (*.xpk);;Sparky (*.list);;"
                   "NMR-STAR (*.str);;NEF (*.nef);;All files (*)")  # fmt: skip


class PeakTableModel(QtCore.QAbstractTableModel):
    """The peaks of one list: number, per dimension its label, shift and width, then
    intensity, volume and comment. Sorting uses the values, not their text. Labels and comments
    can be edited in place (through ``hub``, so they can be undone)."""

    EDITABLE = ("label_", "comment")

    def __init__(self, pl: PeakList, hub: Hub | None = None) -> None:
        super().__init__()
        self.pl, self.hub = pl, hub
        self.columns: list[tuple[str, str]] = [("peak", "peak")]
        for i, d in enumerate(pl.dims):
            for part in ("label", "ppm", "width"):
                self.columns.append((f"{part}_{i}", f"{d.name} {part}"))
        self.columns += [("intensity", "intensity"), ("volume", "volume"),
                         ("comment", "comment"), ("fixed", "fixed")]  # fmt: skip

    def rowCount(self, parent=QtCore.QModelIndex()) -> int:  # noqa: N802, B008
        return 0 if parent.isValid() else len(self.pl.peaks)

    def columnCount(self, parent=QtCore.QModelIndex()) -> int:  # noqa: N802, B008
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role=QtCore.Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role == QtCore.Qt.ItemDataRole.DisplayRole \
                and orientation == QtCore.Qt.Orientation.Horizontal:  # fmt: skip
            return self.columns[section][1]
        return None

    def data(self, index, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        col = self.columns[index.column()][0]
        value = self.pl.peaks[col].iat[index.row()]
        missing = value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value))
        if col == "fixed":  # a tick box
            if role == QtCore.Qt.ItemDataRole.CheckStateRole:
                return QtCore.Qt.CheckState.Checked if value else QtCore.Qt.CheckState.Unchecked
            if role == QtCore.Qt.ItemDataRole.UserRole:
                return float(bool(value))
            return None
        if role == QtCore.Qt.ItemDataRole.UserRole:  # for sorting
            if isinstance(value, str) or col.startswith("label_") or col == "comment":
                return natural_key("" if missing else str(value))
            return float("inf") if missing else float(value)
        if role != QtCore.Qt.ItemDataRole.DisplayRole:
            return None
        if missing:
            return ""
        if col.startswith(("ppm_", "width_")):
            return f"{value:.3f}"
        if col in ("intensity", "volume"):
            return f"{value:.4g}"
        return str(value)

    def peak_number(self, row: int) -> int:
        return int(self.pl.peaks["peak"].iat[row])

    def flags(self, index):
        f = super().flags(index)
        if index.isValid() and self.columns[index.column()][0] == "fixed":
            if self.hub is not None:
                f |= QtCore.Qt.ItemFlag.ItemIsUserCheckable
            return f
        if index.isValid() and self.hub is not None \
                and self.columns[index.column()][0].startswith(self.EDITABLE):  # fmt: skip
            f |= QtCore.Qt.ItemFlag.ItemIsEditable
        return f

    def setData(self, index, value, role=QtCore.Qt.ItemDataRole.EditRole) -> bool:  # noqa: N802
        if not index.isValid() or self.hub is None:
            return False
        if role == QtCore.Qt.ItemDataRole.CheckStateRole \
                and self.columns[index.column()][0] == "fixed":  # fmt: skip
            n = self.peak_number(index.row())
            on = QtCore.Qt.CheckState(value) == QtCore.Qt.CheckState.Checked
            self.hub.edit(self.pl, f"{'fixed' if on else 'freed'} peak {n}",
                          lambda: self.pl.update(n, fixed=on))  # fmt: skip
            return True
        if role != QtCore.Qt.ItemDataRole.EditRole:
            return False
        col, title = self.columns[index.column()]
        if not col.startswith(self.EDITABLE):
            return False
        n, text = self.peak_number(index.row()), str(value).strip()
        if self.pl.peaks[col].iat[index.row()] == text:
            return False
        self.hub.edit(self.pl, f"peak {n}: {title} {text!r}",
                      lambda: self.pl.update(n, **{col: text}))  # fmt: skip
        return True

    def reload(self) -> None:
        """After the list changed: everything again."""
        self.beginResetModel()
        self.endResetModel()


class PeakTableWindow(QtWidgets.QMainWindow):
    """All peaks of one list, in a window of its own (owner, 15 Dec 2026): sortable and
    filtered by text; selecting rows selects those peaks in every Spectra window, and a
    double click centres the windows showing the list on the peak. Labels and comments can be
    edited in place (double click or F2 on the cell); Ctrl+Z undoes."""

    def __init__(self, hub: Hub, pl: PeakList) -> None:
        super().__init__()
        self.hub, self.pl = hub, pl
        self.setWindowTitle(f"Peaks: {pl.name}")
        self.resize(760, 480)
        self.model = PeakTableModel(pl, hub)
        self.proxy = QtCore.QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setSortRole(QtCore.Qt.ItemDataRole.UserRole)
        self.proxy.setFilterKeyColumn(-1)
        self.proxy.setFilterCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
        self.view = QtWidgets.QTableView()
        self.view.setModel(self.proxy)
        self.view.setSortingEnabled(True)
        self.view.sortByColumn(-1, QtCore.Qt.SortOrder.AscendingOrder)  # the list's order
        self.view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.view.verticalHeader().hide()
        self.view.doubleClicked.connect(self._centre)
        undo = QtGui.QShortcut(QtGui.QKeySequence.StandardKey.Undo, self)
        undo.activated.connect(self.hub.undo)
        self.view.selectionModel().selectionChanged.connect(self._selected)
        self.filter = QtWidgets.QLineEdit()
        self.filter.setPlaceholderText("filter: any text in a row (a label, a number...)")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self.proxy.setFilterFixedString)
        self.count = QtWidgets.QLabel()
        self.proxy.layoutChanged.connect(self._show_count)
        self.proxy.rowsInserted.connect(self._show_count)
        self.proxy.rowsRemoved.connect(self._show_count)
        self.filter.textChanged.connect(self._show_count)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.filter, 1)
        top.addWidget(self.count)
        for arrow, step, tip in ((QtCore.Qt.ArrowType.UpArrow, -1, "previous peak"),
                                 (QtCore.Qt.ArrowType.DownArrow, 1, "next peak")):  # fmt: skip
            b = QtWidgets.QToolButton()
            b.setArrowType(arrow)
            b.setAutoRepeat(True)
            b.setToolTip(f"go to the {tip} in the table's order: select it and centre the "
                         "windows showing the list on it")  # fmt: skip
            b.clicked.connect(lambda checked=False, s=step: self.go(s))
            top.addWidget(b)
        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.addLayout(top)
        lay.addWidget(self.view)
        self.setCentralWidget(central)
        self.view.resizeColumnsToContents()
        self._syncing = False
        hub.peaks_selected.connect(self.show_selection)
        hub.peaklist_edited.connect(self._edited)
        self._show_count()
        self.show_selection()

    def _edited(self, pl: PeakList) -> None:
        if pl is not self.pl:
            return
        self.model.reload()
        self.setWindowTitle(f"Peaks: {pl.name}" + (" *" if self.hub.is_modified(pl) else ""))
        self._show_count()
        self.show_selection()

    def _show_count(self, *args) -> None:
        self.count.setText(f"{self.proxy.rowCount()} of {self.model.rowCount()} peaks")

    def _numbers(self) -> set[int]:
        rows = {self.proxy.mapToSource(i).row() for i in self.view.selectionModel().selectedRows()}
        return {self.model.peak_number(r) for r in rows}

    def _selected(self, *args) -> None:
        if not self._syncing:
            self.hub.select_peaks(self.pl, self._numbers())

    def show_selection(self) -> None:
        """Select the rows of the peaks selected elsewhere."""
        wanted = self.hub.selection.get(self.pl.name, set())
        if wanted == self._numbers():
            return
        self._syncing = True
        try:
            sel = QtCore.QItemSelection()
            numbers = self.pl.peaks["peak"].to_numpy()
            for row in np.flatnonzero(np.isin(numbers, list(wanted))):
                index = self.proxy.mapFromSource(self.model.index(int(row), 0))
                if index.isValid():
                    sel.select(index, index)
            flags = (QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect
                     | QtCore.QItemSelectionModel.SelectionFlag.Rows)  # fmt: skip
            self.view.selectionModel().select(sel, flags)
        finally:
            self._syncing = False

    def go(self, step: int) -> int | None:
        """Select the peak ``step`` rows on from the current one (in the order and filter
        shown; the first or last when none is current) and centre the windows on it; its
        number, or None."""
        n = self.proxy.rowCount()
        if not n:
            return None
        current = self.view.currentIndex()
        row = (0 if step > 0 else n - 1) if not current.isValid() \
            else min(max(current.row() + step, 0), n - 1)  # fmt: skip
        index = self.proxy.index(row, 0)
        self.view.setCurrentIndex(index)
        self.view.selectRow(row)
        self.view.scrollTo(index)
        self._centre(index)
        return self.model.peak_number(self.proxy.mapToSource(index).row())

    def _centre(self, index: QtCore.QModelIndex) -> None:
        row = self.proxy.mapToSource(index).row()
        self.hub.centre_on_peak(self.pl, self.model.peak_number(row))

    def closeEvent(self, ev) -> None:  # noqa: N802
        self.hub.forget_table(self)
        super().closeEvent(ev)


def peak_text(pl: PeakList, mode: str, dims: tuple[int, int, int | None]) -> list[str]:
    """The labels drawn beside the peaks: the list's display label, the label of the dimension
    on x or y, the peak number, or none. A peak without a label shows its number as ``#37``
    (owner, 15 Dec 2026), so it is not read as residue 37."""
    numbers = [f"#{n}" for n in pl.peaks["peak"]]
    if mode == "number":
        return [n[1:] for n in numbers]
    if mode == "label":
        labels = pl.label().tolist()
    elif mode in ("x label", "y label"):
        labels = pl.labels(dims[0 if mode == "x label" else 1]).tolist()
    else:
        return []
    return [lab or n for lab, n in zip(labels, numbers, strict=True)]


__all__ = ["PeakEntry", "PeakItem", "PeakTableWindow", "PeaksTab", "peak_text"]
