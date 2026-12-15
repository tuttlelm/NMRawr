# SPDX-License-Identifier: GPL-3.0-or-later
"""Peak lists in the viewer (docs/GUI.md, "Peak lists", "Peak tables and the peak
inspector"): the marks drawn in a Spectra window (`PeakItem`), the window's Peaks tab
(`PeaksTab`) and a table window per list (`PeakTableWindow`).

Peaks are referred to by list name and peak number, never by row (docs/GUI.md, "Principles"
4): the selection is a set of peak numbers per list, shared by every window and table.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from nmrtools.gui.peakview import COLOR_BY, LABELS, MARKS, PeakListView, paler
from nmrtools.peaklists import PeakList

if TYPE_CHECKING:
    from nmrtools.gui.spectrum_window import Hub, SpectrumWindow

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


class PeakItem(pg.GraphicsObject):
    """The peaks of one list in one window: a cross of fixed size on screen or a box as wide
    as each peak's linewidths (a cross where they are not known), and a label beside it. Drawn
    in screen coordinates, only for the peaks in view; each peak in its group's colour (the
    first group drawn over the others), off-plane peaks (when the groups are not the planes) in
    a paler tint of it, selected peaks heavier, with a ring."""

    def __init__(self) -> None:
        super().__init__()
        self.x = self.y = self.wx = self.wy = np.zeros(0)
        self.text: list[str] = []
        self.selected = np.zeros(0, bool)
        self.group = np.zeros(0, int)
        self.tinted = np.zeros(0, bool)  # drawn in a paler tint of the group's colour
        self.colors: list[str] = ["#000000"]
        self.mark = "cross"
        self.size = 6
        self.labels_hidden = False  # too many in view to label

    def set_peaks(self, x, y, wx, wy, text: list[str], selected, group=None,
                  tinted=None) -> None:  # fmt: skip
        """Peaks at ``x``, ``y`` (ppm) with linewidths ``wx``, ``wy``; ``group``: each peak's
        colour group (all the first, by default); ``tinted``: drawn in a paler tint of it (the
        off-plane peaks, when the groups are not the planes)."""
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        self.wx, self.wy = np.asarray(wx, float), np.asarray(wy, float)
        self.text, self.selected = text, np.asarray(selected, bool)
        self.group = np.zeros(len(self.x), int) if group is None else np.asarray(group, int)
        self.tinted = np.zeros(len(self.x), bool) if tinted is None \
            else np.asarray(tinted, bool)  # fmt: skip
        self.prepareGeometryChange()
        self.update()

    def set_style(self, colors: list[str], mark: str, size: int) -> None:
        """``colors``: one per colour group."""
        self.colors, self.mark, self.size = list(colors), mark, int(size)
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
        px, py = sx * self.x + dx, sy * self.y + dy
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
        for g, tint, heavy in order:
            pen = QtGui.QPen(colors[g, tint], 2.0 if heavy else 1.0)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            pick = (self.selected[idx] == heavy) & (self.group[idx] == g) \
                & (self.tinted[idx] == tint)  # fmt: skip
            for i in idx[pick]:
                cx, cy = float(px[i]), float(py[i])
                if self.mark == "box" and np.isfinite(hw[i]) and np.isfinite(hh[i]) \
                        and hw[i] > 0 and hh[i] > 0:  # fmt: skip
                    painter.drawRect(QtCore.QRectF(cx - hw[i], cy - hh[i], 2 * hw[i], 2 * hh[i]))
                else:
                    painter.drawLine(QtCore.QLineF(cx - s, cy, cx + s, cy))
                    painter.drawLine(QtCore.QLineF(cx, cy - s, cx, cy + s))
                if heavy:
                    painter.drawEllipse(QtCore.QPointF(cx, cy), s + 3, s + 3)
        self.labels_hidden = len(idx) > MAX_LABELS
        if self.text and not self.labels_hidden:
            font = painter.font()
            font.setPointSizeF(max(6.0, s + 1.0))
            painter.setFont(font)
            for i in idx:
                if self.text[i]:
                    painter.setPen(QtGui.QPen(colors[int(self.group[i]), bool(self.tinted[i])]))
                    at = QtCore.QPointF(float(px[i]) + s + 2, float(py[i]) - s / 2)
                    painter.drawText(at, self.text[i])
        painter.restore()


def dim_text(pl: PeakList, dim: int) -> str:
    """A list dimension as the dropdowns show it: ``HN (1H, dim 1)``."""
    d = pl.dims[dim]
    return f"{d.name} ({d.nucleus or '?'}, dim {dim + 1})"


class PeaksTab(QtWidgets.QWidget):
    """The Peaks tab of a Spectra window's settings: one row per peak list shown in the window,
    with what its peaks are coloured by and each group's box and colour (as + and - for
    contours), mark, size, labels, which of its dimensions go on x, y and z, and how many
    planes off-plane peaks reach."""

    COLUMNS = ("shown", "list", "peaks", "colour by", "groups", "mark", "size", "labels",
               "x", "y", "z", "planes ±")

    @classmethod
    def col(cls, name: str) -> int:
        return cls.COLUMNS.index(name)

    def __init__(self, window: SpectrumWindow) -> None:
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
        for text, slot in (("Remove", self._remove), ("Table", self._table)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        buttons.addStretch(1)
        lay.addLayout(buttons)
        self._group_boxes: list[dict[str, QtWidgets.QCheckBox]] = []
        self.grid = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.grid.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.grid.verticalHeader().hide()
        self.grid.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.grid.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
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
        self.grid.setRowCount(len(w.peak_entries))
        self._group_boxes = []
        for row, e in enumerate(w.peak_entries):
            v, pl = e.view, e.peaklist
            box = QtWidgets.QCheckBox()
            box.setChecked(v.shown)
            box.toggled.connect(lambda on, e=e: self._set(e, "shown", on))
            self.grid.setCellWidget(row, self.col("shown"), box)
            item = QtWidgets.QTableWidgetItem(pl.name)
            item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            item.setToolTip(f"{pl.describe()}\n{pl.path}")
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
            mark.setToolTip("cross: a fixed size on screen; box: the peak's linewidths (a cross "
                            "where the list has none)")  # fmt: skip
            mark.currentTextChanged.connect(lambda text, e=e: self._set(e, "mark", text))
            self.grid.setCellWidget(row, self.col("mark"), mark)
            size = QtWidgets.QSpinBox()
            size.setRange(2, 30)
            size.setValue(v.size)
            size.setToolTip("cross size in pixels (labels follow)")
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
            for k, axis in enumerate("xyz"):
                self.grid.setCellWidget(row, self.col(axis), self._dim_box(e, k))
            planes = QtWidgets.QSpinBox()
            planes.setRange(0, 99)
            planes.setValue(v.planes)
            planes.setToolTip("off-plane peaks: shown up to this many planes beyond those "
                              "shown (0: on-plane only)")
            planes.valueChanged.connect(lambda n, e=e: self._set(e, "planes", n))
            self.grid.setCellWidget(row, self.col("planes ±"), planes)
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

    def _pick_color(self, e: PeakEntry, group: str) -> None:
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(e.view.group_color(group)), self,
                                            f"{e.peaklist.name}: {group}")  # fmt: skip
        if c.isValid():
            e.view.set_group_color(group, c.name())
            self.window_.update_peaks([e])
            self.rebuild()


PEAKLIST_FILTER = ("Peak lists (*.xpk *.list *.str *.nef);;NMRViewJ (*.xpk);;Sparky (*.list);;"
                   "NMR-STAR (*.str);;NEF (*.nef);;All files (*)")  # fmt: skip


class PeakTableModel(QtCore.QAbstractTableModel):
    """The peaks of one list: number, per dimension its label, shift and width, then
    intensity, volume and comment. Sorting uses the values, not their text."""

    def __init__(self, pl: PeakList) -> None:
        super().__init__()
        self.pl = pl
        self.columns: list[tuple[str, str]] = [("peak", "peak")]
        for i, d in enumerate(pl.dims):
            for part in ("label", "ppm", "width"):
                self.columns.append((f"{part}_{i}", f"{d.name} {part}"))
        self.columns += [("intensity", "intensity"), ("volume", "volume"),
                         ("comment", "comment")]  # fmt: skip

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
        if role == QtCore.Qt.ItemDataRole.UserRole:  # for sorting
            if missing:
                return float("inf")
            return value if isinstance(value, str) else float(value)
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


class PeakTableWindow(QtWidgets.QMainWindow):
    """All peaks of one list, in a window of its own (owner, 15 Dec 2026): sortable and
    filtered by text; selecting rows selects those peaks in every Spectra window, and a
    double click centres the windows showing the list on the peak."""

    def __init__(self, hub: Hub, pl: PeakList) -> None:
        super().__init__()
        self.hub, self.pl = hub, pl
        self.setWindowTitle(f"Peaks: {pl.name}")
        self.resize(760, 480)
        self.model = PeakTableModel(pl)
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
        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.addLayout(top)
        lay.addWidget(self.view)
        self.setCentralWidget(central)
        self.view.resizeColumnsToContents()
        self._syncing = False
        hub.peaks_selected.connect(self.show_selection)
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
