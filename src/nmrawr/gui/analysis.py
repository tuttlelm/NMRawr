# SPDX-License-Identifier: GPL-3.0-or-later
"""The analysis flyout of a Spectra window (docs/GUI.md, "analysis" and "Series: the part track
review needs first"): a panel at the window's right that can be widened, floated as its own
window and docked again, with tabs for the window's data. The first tab is the series.

A window is the starting point of a series, but holds none until the user starts one (owner,
16 Dec 2026). Once started, the window's datasets, in the window's order, are the series'
points: datasets added to or taken out of the window are added to or taken out of the series,
and ordering the series (Sort, Up, Down) orders the window. Which points are drawn is the
"shown" column (the datasets' contour settings), set by hand or as a sample of N points spaced
on a log or linear scale (owner: HDX series of hundreds of spectra are viewed that way). The
series itself is `nmrawr.series`, without Qt, saved as its own file.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import math
import os
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from nmrawr import series as S
from nmrawr.gui.peaks import PEAKLIST_FILTER
from nmrawr.plots import palette_colors
from nmrawr.series import Point, Series, Suggestion

log = logging.getLogger(__name__)

__all__ = [
    "SERIES_FILTER",
    "ask_time_table",
    "AnalysisPanel",
    "SeriesModel",
    "SeriesTab",
    "ask_unsaved_series",
    "parse_value",
]

SERIES_FILTER = f"NMRawr series (*{S.SUFFIX});;All files (*)"
TABLE_FILTER = "Tables (*.csv *.tsv *.txt);;All files (*)"
LEFT_OUT_COLOR = "#9a9a9a"  # points left out of the track
_PALETTE = {"ratio": "titration", "concentration": "titration"}  # else "temperature"
COLUMNS = ("shown", "point", "dataset", "peak list", "hand list", "value", "suggestion",
           "in track")  # fmt: skip
_SHOWN, _NAME, _DATASET, _LIST, _HAND, _VALUE, _SUGGEST, _TRACK = range(8)
_FILE_COLUMNS = {_DATASET: "dataset", _LIST: "peaklist", _HAND: "hand"}
_MISSING = QtGui.QColor("#c0392b")
_ROOT = QtCore.QModelIndex()


def _key(path: str | None) -> str | None:
    return _realpath(path) if path else None


@functools.lru_cache(maxsize=1 << 16)
def _realpath(path: str) -> str:
    """A file's real path, worked out once (a series of hundreds of points asks often)."""
    return os.path.realpath(path)


def _snapshot(s: Series) -> tuple:
    return (s.name, s.sample, s.factor, s.unit, s.t0,
            tuple(dataclasses.astuple(p) for p in s.points))  # fmt: skip


def _value_text(v: float | None) -> str:
    if v is None:
        return ""
    return "Inf" if v == math.inf else f"{v:.6g}"


def parse_value(text: str) -> float | None:
    """A typed value: empty for none, ``inf``/``Inf`` for infinity; ValueError otherwise."""
    text = text.strip()
    if not text:
        return None
    return float(text)  # float() reads "inf", "Inf", "1e3"


def ask_time_table(parent, start: str = "") -> tuple[str, str, str, str] | None:
    """A table of times: (file, key column, time column, unit), or None. The columns are
    chosen from the file's, starting from `series.guess_time_columns`."""
    path, _ = QtWidgets.QFileDialog.getOpenFileName(parent, "Times from a table", start,
                                                    TABLE_FILTER)  # fmt: skip
    if not path:
        return None
    try:
        columns = S.table_columns(path)
    except Exception as exc:  # noqa: BLE001 (any reader error is shown)
        QtWidgets.QMessageBox.warning(parent, "Times from a table", f"{path}\n\n{exc}")
        return None
    key, col, unit = S.guess_time_columns(columns)
    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Times from a table")
    form = QtWidgets.QFormLayout(dlg)
    form.addRow(QtWidgets.QLabel(Path(path).name))
    boxes = {}
    for label, current, tip in (
        ("point", key, "The column naming each point: an expno (a column called expno, "
         "matched with the dataset's _N), else a dataset's file name or a point's name"),
        ("time", col, "The column of times"),
    ):  # fmt: skip
        box = QtWidgets.QComboBox()
        box.addItems(columns)
        if current is not None:
            box.setCurrentText(current)
        box.setToolTip(tip)
        form.addRow(label, box)
        boxes[label] = box
    units = QtWidgets.QComboBox()
    units.addItems(list(S.TIME_UNITS))
    units.setCurrentText(unit)
    units.setToolTip("The unit of the time column")
    form.addRow("unit", units)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                         | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return path, boxes["point"].currentText(), boxes["time"].currentText(), units.currentText()


def ask_unsaved_series(parent, name: str) -> str | None:
    """What to do with the unsaved series ``name`` when its window closes or it is closed:
    ``"save"``, ``"discard"``, or None (cancel)."""
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Icon.Question)
    box.setWindowTitle("Unsaved series")
    box.setText(f"Series {name} has changes not saved. Save them?")
    save = box.addButton("Save...", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
    discard = box.addButton("Discard", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
    box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(save)
    box.exec()
    return {save: "save", discard: "discard"}.get(box.clickedButton())


class SeriesModel(QtCore.QAbstractTableModel):
    """The points of the window's series as a table. Edits go to the series (and the shown
    column to the window's datasets) and emit ``edited`` (with whether the track changed)."""

    edited = QtCore.Signal(bool)

    def __init__(self, tab: SeriesTab) -> None:
        super().__init__()
        self.tab = tab
        self.suggestions: dict[int, Suggestion | None] = {}  # id(point): suggestion

    @property
    def series(self) -> Series | None:
        return self.tab.series

    def reset(self) -> None:
        self.beginResetModel()
        self.endResetModel()

    def suggestion(self, p: Point) -> Suggestion | None:
        return self.suggestions.get(id(p))

    def rowCount(self, parent=_ROOT) -> int:  # noqa: N802
        return 0 if parent.isValid() or self.series is None else len(self.series.points)

    def columnCount(self, parent=_ROOT) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(COLUMNS)

    def headerData(self, section, orientation, role=QtCore.Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role == QtCore.Qt.ItemDataRole.DisplayRole:
            if orientation == QtCore.Qt.Orientation.Horizontal:
                if section == _VALUE and self.series is not None and self.series.unit:
                    return f"value ({self.series.unit})"
                return COLUMNS[section]
            return str(section + 1)
        return None

    def flags(self, index):
        f = QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
        c = index.column()
        if c == _TRACK:
            return f | QtCore.Qt.ItemFlag.ItemIsUserCheckable
        if c == _SHOWN and self.tab.entry(self.series.points[index.row()]) is not None:
            return f | QtCore.Qt.ItemFlag.ItemIsUserCheckable
        if c in (_NAME, _VALUE, _LIST, _HAND):
            return f | QtCore.Qt.ItemFlag.ItemIsEditable
        return f

    def data(self, index, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if self.series is None or not index.isValid():
            return None
        p = self.series.points[index.row()]
        c = index.column()
        R = QtCore.Qt.ItemDataRole  # noqa: N806
        if c in _FILE_COLUMNS:
            path = getattr(p, _FILE_COLUMNS[c])
            if role == R.DisplayRole:
                return Path(path).name if path else ""
            if role == R.ToolTipRole and path:
                return path + ("" if Path(path).exists() else "\nnot found")
            if role == R.ForegroundRole and path and not Path(path).exists():
                return _MISSING
            if role == R.EditRole:
                return path or ""
            return None
        if c == _SHOWN:
            e = self.tab.entry(p)
            if role == R.DisplayRole and e is not None and e.settings.pinned:
                return "pinned"
            if role == R.CheckStateRole and e is not None:
                return (QtCore.Qt.CheckState.Checked if e.settings.shown
                        else QtCore.Qt.CheckState.Unchecked)  # fmt: skip
            if role == R.ToolTipRole and e is None:
                return "not in the window (its dataset was not found or not read)"
        elif c == _NAME:
            if role in (R.DisplayRole, R.EditRole):
                return p.name
            if role == R.ToolTipRole:
                return p.note or None
        elif c == _VALUE:
            if role in (R.DisplayRole, R.EditRole):
                return _value_text(p.value)
            if role == R.ToolTipRole:
                return f"from {p.source}" if p.source else ("typed" if p.value is not None
                                                            else None)  # fmt: skip
        elif c == _SUGGEST:
            g = self.suggestion(p)
            if g is None:
                return None
            if role == R.DisplayRole:
                return _value_text(g.value) + (" !" if g.conflict else "") + (
                    f" ({g.extra})" if g.extra else "")
            if role == R.ToolTipRole:
                return g.describe()
            if role == R.ForegroundRole and g.conflict:
                return _MISSING
        elif c == _TRACK and role == R.CheckStateRole:
            return QtCore.Qt.CheckState.Checked if p.track else QtCore.Qt.CheckState.Unchecked
        return None

    def setData(self, index, value, role=QtCore.Qt.ItemDataRole.EditRole) -> bool:  # noqa: N802
        if self.series is None or not index.isValid():
            return False
        p = self.series.points[index.row()]
        c = index.column()
        checked = None
        if role == QtCore.Qt.ItemDataRole.CheckStateRole:
            checked = QtCore.Qt.CheckState(value) == QtCore.Qt.CheckState.Checked
        if c == _SHOWN and checked is not None:
            e = self.tab.entry(p)
            if e is None:
                return False
            self.tab.set_shown({id(e): checked})
            return True
        if c == _TRACK and checked is not None:
            p.track = checked
            self.dataChanged.emit(index, index)
            self.edited.emit(True)
            return True
        if role != QtCore.Qt.ItemDataRole.EditRole:
            return False
        if c == _NAME:
            name = str(value).strip()
            if not name:
                return False
            p.name = name
        elif c == _VALUE:
            try:
                new = parse_value(str(value))
            except ValueError:
                log.warning("value %r: not a number", value)
                return False
            if new != p.value:
                p.value, p.source = new, ""
        elif c in (_LIST, _HAND):
            setattr(p, _FILE_COLUMNS[c], str(value) or None)
        else:
            return False
        self.dataChanged.emit(index, index)
        self.edited.emit(False)
        return True


class ListDelegate(QtWidgets.QStyledItemDelegate):
    """The peak list and hand list cells: a choice of the open peak lists that have a file
    (and none)."""

    def __init__(self, tab: SeriesTab) -> None:
        super().__init__(tab)
        self.tab = tab

    def createEditor(self, parent, option, index):  # noqa: N802
        box = QtWidgets.QComboBox(parent)
        box.addItem("(none)", "")
        for pl in self.tab.sw.hub.workspace.peaklists:
            if pl.path:
                box.addItem(pl.name, str(Path(pl.path).resolve()))
        return box

    def setEditorData(self, editor, index):  # noqa: N802
        current = index.data(QtCore.Qt.ItemDataRole.EditRole) or ""
        i = editor.findData(str(Path(current).resolve()) if current else "")
        editor.setCurrentIndex(max(i, 0))

    def setModelData(self, editor, model, index):  # noqa: N802
        model.setData(index, editor.currentData())


class SeriesTab(QtWidgets.QWidget):
    """The window's series: before one is started, Start (the window's datasets in order) and
    Open (a series file, whose datasets join the window); then the series as a table, what
    stops it being tracked, and the actions."""

    def __init__(self, window) -> None:
        super().__init__()
        self.sw = window
        self._by_key: tuple[int, dict] | None = None  # (entries, {path: entry})
        self.series: Series | None = None
        self._saved: tuple | None = None  # snapshot when read or saved
        self._window_keys: set[str] = set()  # the window's datasets at the last follow
        self.time_table: S.TimeTable | None = None  # times chosen for Suggest (not saved)

        self.pages = QtWidgets.QStackedLayout(self)
        start = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(start)
        note = QtWidgets.QLabel(
            "No series yet. Start one to give this window's datasets, in the window's order, "
            "values (temperature, ratio, time...), peak lists and hand lists, and to analyse "
            "them together; or open a series file, whose datasets join the window.")
        note.setWordWrap(True)
        lay.addWidget(note)
        row = QtWidgets.QHBoxLayout()
        for text, slot, tip in (
            ("Start series", self.start, "A series of this window's datasets, in order"),
            ("Open series...", self.open_dialog, "Open a series file in this window"),
        ):  # fmt: skip
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addStretch(1)
        self.pages.addWidget(start)

        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(4, 4, 4, 4)
        form = QtWidgets.QFormLayout()
        self.name = QtWidgets.QLineEdit()
        self.name.editingFinished.connect(self._set_name)
        self.sample = QtWidgets.QLineEdit()
        self.sample.setPlaceholderText("FimH L34K")
        self.sample.setToolTip("The sample label (docs/GUI.md, \"Names\")")
        self.sample.editingFinished.connect(self._set_sample)
        self.factor = QtWidgets.QComboBox()
        for f, unit in S.FACTORS.items():
            self.factor.addItem(f"{f} ({unit})" if unit else f, f)
        self.factor.setToolTip(
            "What changes along the series; the tracker's progress follows the values for "
            "temperature, pH and time, is estimated for ratio and concentration, and goes in "
            "equal steps for none")  # fmt: skip
        self.factor.currentIndexChanged.connect(self._set_factor)
        self.unit = QtWidgets.QComboBox()
        self.unit.addItems(list(S.TIME_UNITS))
        self.unit.setToolTip("The unit of the times (changing it converts the values)")
        self.unit.activated.connect(lambda i: self._set_unit(self.unit.itemText(i)))
        factor_row = QtWidgets.QHBoxLayout()
        factor_row.addWidget(self.factor, 1)
        factor_row.addWidget(self.unit)
        # time: the start time, and a table of times
        self.t0 = QtWidgets.QLineEdit()
        self.t0.setPlaceholderText("2026-10-19 09:19:42 -0700")
        self.t0.setToolTip(
            "When the exchange started (mixing, or resuspension in D2O). The Bruker "
            "acquisition times are measured from it: the middle of each experiment's recorded "
            "scans (acqus and the audit trail). Without a zone, the spectrometer's (from the "
            "first experiment's audit trail).")  # fmt: skip
        self.t0.editingFinished.connect(self._set_t0)
        table = QtWidgets.QPushButton("Times from table...")
        table.setToolTip("Times from a table (CSV or tab separated), by expno, file name or "
                         "point name; suggested before the Bruker times, and named where "
                         "they differ")  # fmt: skip
        table.clicked.connect(self.choose_time_table)
        self.table_label = QtWidgets.QLabel()
        self.table_clear = QtWidgets.QToolButton()
        self.table_clear.setText("x")
        self.table_clear.setToolTip("Forget the table of times")
        self.table_clear.clicked.connect(lambda: self.set_time_table(None))
        self.time_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.time_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.t0, 1)
        row.addWidget(table)
        row.addWidget(self.table_label)
        row.addWidget(self.table_clear)
        self.form = form
        form.addRow("series", self.name)
        form.addRow("sample", self.sample)
        form.addRow("factor", factor_row)
        form.addRow("t0", self.time_row)
        lay.addLayout(form)

        self.model = SeriesModel(self)
        self.model.edited.connect(self._edited)
        self.table = QtWidgets.QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setItemDelegateForColumn(_LIST, ListDelegate(self))
        self.table.setItemDelegateForColumn(_HAND, ListDelegate(self))
        self.table.verticalHeader().setDefaultSectionSize(20)
        lay.addWidget(self.table, 1)
        self.problems = QtWidgets.QLabel()
        self.problems.setWordWrap(True)
        self.problems.setStyleSheet("color: #c0392b")
        lay.addWidget(self.problems)

        # which points are drawn
        shown = QtWidgets.QHBoxLayout()
        shown.addWidget(QtWidgets.QLabel("show"))
        for text, slot, tip in (
            ("All", self.show_all, "Draw every point"),
            ("In track", self.show_tracked, "Draw the points in the track only"),
        ):  # fmt: skip
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            shown.addWidget(b)
        self.sample_n = QtWidgets.QSpinBox()
        self.sample_n.setRange(2, 100000)
        self.sample_n.setValue(10)
        self.sample_n.setToolTip("How many points to draw")
        self.spacing = QtWidgets.QComboBox()
        self.spacing.addItem("log", "log")
        self.spacing.addItem("linear", "linear")
        self.spacing.setToolTip("Spaced on a log or linear scale of the values (of the order "
                                "when the factor is none or a value is missing)")  # fmt: skip
        b = QtWidgets.QPushButton("Sample")
        b.setToolTip("Draw N points in the track, spaced log or linear, the first and last "
                     "among them")  # fmt: skip
        b.clicked.connect(lambda: self.show_sample(self.sample_n.value(),
                                                   self.spacing.currentData()))  # fmt: skip
        shown.addWidget(self.sample_n)
        shown.addWidget(self.spacing)
        shown.addWidget(b)
        shown.addStretch(1)
        lay.addLayout(shown)
        # one point at a time (the window's keys: comma and full stop)
        shown = QtWidgets.QHBoxLayout()
        shown.addWidget(QtWidgets.QLabel("step"))
        for text, n, action in (("<", -1, "dataset_prev"), (">", 1, "dataset_next")):
            b = QtWidgets.QToolButton()
            b.setText(text)
            b.setToolTip(f"Draw the {'previous' if n < 0 else 'next'} point alone, with the "
                         f"points pinned (right click) as references; the window's keys: "
                         f"{', '.join(window.hub.keymap.get(action, ()))}")
            b.clicked.connect(lambda checked=False, n=n: self.sw.step_datasets(n))
            shown.addWidget(b)
        self.step_count = QtWidgets.QSpinBox()
        self.step_count.setRange(1, 1000)
        self.step_count.setValue(window.step_count)
        self.step_count.setPrefix("step shows ")
        self.step_count.setToolTip("How many points in a row a step draws")
        self.step_count.valueChanged.connect(lambda v: setattr(self.sw, "step_count", v))
        shown.addWidget(self.step_count)
        shown.addStretch(1)
        lay.addLayout(shown)

        self.actions = (
            ("Suggest", self.suggest, "Suggest values from the files (acqus TE, the file name, "
             ".par concentrations; for time, the table of times and the Bruker times from "
             "t0); nothing changes until accepted"),
            ("Accept", self.accept, "Take the suggestions of the points selected (all points "
             "when none is)"),
            ("Sort", self.sort, "Order the points (and the window's datasets) by value"),
            ("Name", self.name_points, "Name the points from their values (283K, 2, pH 6.5)"),
            ("Up", lambda: self.move(-1), "Move the points selected up"),
            ("Down", lambda: self.move(1), "Move the points selected down"),
            None,
            ("Peak list...", lambda: self.assign("peaklist"),
             "The peak list the tracker links at the point selected, from a file"),
            ("Hand list...", lambda: self.assign("hand"),
             "The hand list kept with the point selected, from a file"),
            ("Save", lambda: self.save(), "Save the series to its file (asks where when new)"),
            ("Save as...", lambda: self.save(ask=True), "Save the series to a new file"),
            ("Close series", self.close_series, "End the series; the window's datasets stay"),
        )  # fmt: skip
        self.buttons: dict[str, QtWidgets.QPushButton] = {}
        row = QtWidgets.QHBoxLayout()
        for action in self.actions:
            if action is None:
                row.addStretch(1)
                lay.addLayout(row)
                row = QtWidgets.QHBoxLayout()
                continue
            text, slot, tip = action
            btn = QtWidgets.QPushButton(text)
            btn.setToolTip(tip)
            btn.clicked.connect(slot)
            row.addWidget(btn)
            self.buttons[text] = btn
        row.addStretch(1)
        lay.addLayout(row)
        self.table.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._menu)
        self.pages.addWidget(page)
        self.pages.setCurrentIndex(0)

    # ------------------------------------------------------------------ state

    def is_modified(self) -> bool:
        return self.series is not None and self._saved != _snapshot(self.series)

    def entry(self, p: Point):
        """The window's dataset entry of point ``p``, or None."""
        k = _key(p.dataset)
        if k is None:
            return None
        entries = self.sw.entries
        if self._by_key is None or self._by_key[0] != len(entries):
            self._by_key = (len(entries), {_key(e.dataset.path): e for e in reversed(entries)
                                           if e.dataset.path})  # fmt: skip
        return self._by_key[1].get(k)

    def _status(self, text: str, ms: int = 4000) -> None:
        self.sw.statusBar().showMessage(text, ms)

    def _rows(self) -> list[int]:
        return sorted({i.row() for i in self.table.selectionModel().selectedRows()})

    def _bind(self, s: Series, saved: tuple | None, colour: bool = True) -> None:
        self.series = s
        self._saved = saved
        self.time_table = None  # a table belongs to the series it was chosen for
        self._window_keys = {_key(e.dataset.path) for e in self.sw.entries if e.dataset.path}
        self.model.suggestions = {}
        self.pages.setCurrentIndex(1)
        self.follow_window()
        self.apply_order()
        if colour:
            self.colour(set_palette=True)
        self._show_fields()

    def _show_fields(self) -> None:
        s = self.series
        if s is None:
            return
        self.name.setText(s.name)
        self.sample.setText(s.sample)
        self.factor.blockSignals(True)
        self.factor.setCurrentIndex(self.factor.findData(s.factor))
        self.factor.blockSignals(False)
        timed = s.factor == "time"
        self.unit.setVisible(timed)
        if timed:
            self.unit.setCurrentText(s.unit)
        self.form.setRowVisible(self.time_row, timed)
        self.t0.setText(s.t0)
        self._show_table()
        self.model.reset()
        self._show_problems()
        self.table.resizeColumnsToContents()

    def _show_problems(self) -> None:
        s = self.series
        lines = s.problems() if s else []
        if s:
            lines += [f"{name}: {what} not found ({path})" for name, what, path in s.missing()]
        self.problems.setText("\n".join(lines))
        self.problems.setVisible(bool(lines))
        self.sw.series_changed()

    def _edited(self, track: bool = False) -> None:
        if track:
            self.colour()
        self._show_problems()

    def _set_name(self) -> None:
        text = self.name.text().strip()
        if self.series and text and text != self.series.name:
            self.series.name = text
            self._edited()

    def _set_sample(self) -> None:
        if self.series and self.sample.text().strip() != self.series.sample:
            self.series.sample = self.sample.text().strip()
            self._edited()

    def _set_factor(self) -> None:
        s = self.series
        f = self.factor.currentData()
        if s is None or f == s.factor:
            return
        s.factor, s.unit = f, S.FACTORS[f]
        if any(self.model.suggestions.values()) or f == "time":
            self.suggest(quiet=True)
        self.colour(set_palette=True)
        self._show_fields()
        self._edited()

    def _set_unit(self, unit: str) -> None:
        s = self.series
        if s is None or s.factor != "time" or unit == s.unit:
            return
        s.set_time_unit(unit)
        self.suggest(quiet=True)
        self._show_fields()
        self._edited()

    def _set_t0(self) -> None:
        """The start time typed: checked, a zone added when none was given, and the times
        suggested again."""
        s = self.series
        if s is None:
            return
        text = self.t0.text().strip()
        if text == s.t0:
            return
        if not text:
            s.t0 = ""
        else:
            zone = None
            try:
                S.parse_t0(text)
            except ValueError:
                zone = S.bruker_zone([p.file for p in s.points if p.file])
            try:
                s.t0 = S.format_t0(S.parse_t0(text, zone))
            except ValueError as exc:
                self._status(f"{exc}", 8000)
                self.t0.setStyleSheet("color: #c0392b")
                return
            if zone is not None:
                self._status(f"t0 {s.t0}: the zone of the first experiment's audit trail")
        self.t0.setStyleSheet("")
        self.t0.setText(s.t0)
        self._edited()
        self.suggest()

    def choose_time_table(self) -> None:
        s = self.series
        if s is None:
            return
        start = str(s.path.parent) if s.path else ""
        got = ask_time_table(self, start)
        if got is None:
            return
        path, key, column, unit = got
        try:
            table = S.read_time_table(path, key, column, unit)
        except Exception as exc:  # noqa: BLE001 (any reader error is shown)
            log.error("%s: no times read: %s", path, exc)
            QtWidgets.QMessageBox.warning(self, "Times from a table", f"{path}\n\n{exc}")
            return
        self.set_time_table(table)

    def set_time_table(self, table: S.TimeTable | None) -> None:
        """Use ``table`` for the suggested times (None: no table)."""
        self.time_table = table
        self._show_table()
        if self.series is not None and self.series.factor == "time":
            self.suggest()

    def _show_table(self) -> None:
        t = self.time_table
        self.table_label.setText("" if t is None else f"{len(t.times)} times")
        self.table_label.setToolTip("" if t is None else t.source)
        self.table_clear.setVisible(t is not None)

    # ------------------------------------------------------------------ the window

    def follow_window(self) -> None:
        """The window's datasets changed (added, taken out, moved): the series follows. A
        point whose dataset was taken out of the window goes; one whose dataset was never in
        it (not found, not read) stays, after the others."""
        self._by_key = None  # entries by path (`entry`): made again when next needed
        s = self.series
        if s is None:
            return
        keys = [_key(e.dataset.path) for e in self.sw.entries if e.dataset.path]
        by_key = {_key(p.dataset): p for p in s.points if p.dataset}
        points = []
        for e, k in zip([e for e in self.sw.entries if e.dataset.path], keys, strict=True):
            p = by_key.get(k)
            if p is None:
                p = Point(self._unique(Path(e.dataset.path).stem), dataset=e.dataset.path)
                if any(self.model.suggestions.values()):
                    self.model.suggestions[id(p)] = S.suggest(p.dataset, s.factor)
            points.append(p)
        now = set(keys)
        gone = self._window_keys - now
        points += [p for p in s.points
                   if _key(p.dataset) not in now and _key(p.dataset) not in gone]  # fmt: skip
        self._window_keys = now
        if [id(p) for p in points] != [id(p) for p in s.points]:
            s.points = points
            self.model.reset()
            self._show_problems()
        else:
            last = max(len(points) - 1, 0)
            self.model.dataChanged.emit(self.model.index(0, _SHOWN),
                                        self.model.index(last, _SHOWN))

    def _unique(self, name: str) -> str:
        used = {p.name for p in self.series.points}
        out, n = name, 2
        while out in used:
            out, n = f"{name} ({n})", n + 1
        return out

    def apply_order(self) -> None:
        """Order the window's datasets as the series' points."""
        s = self.series
        if s is None:
            return
        rank = {_key(p.dataset): i for i, p in enumerate(s.points) if p.dataset}
        order = sorted(self.sw.entries,
                       key=lambda e: rank.get(_key(e.dataset.path), len(rank)))  # fmt: skip
        if order != self.sw.entries:
            self.sw.entries[:] = order
            self.sw._datasets_changed()

    def colour(self, redraw: bool = True, set_palette: bool = False) -> None:
        """The window's datasets coloured in series order: the points in the track from the
        window's palette, the others grey. ``set_palette``: the palette chosen for the factor
        first (temperature; titration for ratio and concentration)."""
        s = self.series
        if s is None or len(self.sw.entries) < 2:
            return
        if set_palette:
            self.sw.palette = _PALETTE.get(s.factor, "temperature")
        track = {_key(p.dataset): p.track for p in s.points if p.dataset}
        tracked = [e for e in self.sw.entries if track.get(_key(e.dataset.path), True)]
        colors = palette_colors(self.sw.palette, max(len(tracked), 1))
        for e in self.sw.entries:
            c = colors[tracked.index(e)] if e in tracked else LEFT_OUT_COLOR
            e.settings.pos_color = e.settings.neg_color = c
        if redraw:
            self.sw.redraw_contours()
            self.sw.table.refresh()

    def set_shown(self, shown: dict[int, bool]) -> None:
        """Show or hide the window's datasets (``id(entry)``: shown)."""
        changed = []
        for e in self.sw.entries:
            if id(e) in shown and e.settings.shown != shown[id(e)]:
                e.settings.shown = shown[id(e)]
                changed.append(e)
        if changed:
            self.sw.redraw_contours(changed)
            self.sw.shown_changed()
        self.model.dataChanged.emit(self.model.index(0, _SHOWN),
                                    self.model.index(max(self.model.rowCount() - 1, 0),
                                                     _SHOWN))  # fmt: skip
        n = sum(e.settings.shown for e in self.sw.entries)
        self._status(f"{n} of {len(self.sw.entries)} datasets shown")

    def show_all(self) -> None:
        self.set_shown({id(e): True for e in self.sw.entries})

    def show_tracked(self) -> None:
        if self.series is None:
            return
        on = {id(e): p.track for p in self.series.points if (e := self.entry(p)) is not None}
        self.set_shown(on)

    def point_of(self, e) -> Point | None:
        """The point of the window's dataset entry ``e``, or None."""
        if self.series is None:
            return None
        return next((p for p in self.series.points if self.entry(p) is e), None)

    def point_text(self, e) -> str:
        """The point of entry ``e`` for the status bar: its name when not the dataset's, and
        its value ("283K", "20.4 min"); empty without a series."""
        p = self.point_of(e)
        if p is None:
            return ""
        parts = [p.name] if p.name != e.dataset.name else []
        if p.value is not None:
            unit = self.series.unit
            parts.append(_value_text(p.value) + (f" {unit}" if unit else ""))
        return ", ".join(parts)

    def stepped(self, at: int, k: int) -> None:
        """The window stepped to its datasets ``at`` to ``at + k - 1``: their points are
        selected in the table and scrolled to."""
        if self.series is None:
            return
        index = {id(e): i for i, e in enumerate(self.sw.entries)}
        rows = [r for r, p in enumerate(self.series.points)
                if (e := self.entry(p)) is not None and at <= index[id(e)] < at + k]
        sel = self.table.selectionModel()
        sel.clearSelection()
        flags = (QtCore.QItemSelectionModel.SelectionFlag.Select
                 | QtCore.QItemSelectionModel.SelectionFlag.Rows)  # fmt: skip
        for r in rows:
            sel.select(self.model.index(r, 0), flags)
        if rows:
            self.table.scrollTo(self.model.index(rows[0], 0))

    def show_sample(self, n: int, spacing: str = "log") -> None:
        """Draw ``n`` points of the track spaced ``spacing`` (`Series.sample_points`); the rest are
        hidden."""
        if self.series is None:
            return
        chosen = set(self.series.sample_points(n, spacing))
        on = {id(e): i in chosen for i, p in enumerate(self.series.points)
              if (e := self.entry(p)) is not None}  # fmt: skip
        self.set_shown(on)

    # ------------------------------------------------------------------ actions

    def start(self) -> Series | None:
        """A series of the window's datasets in order, its factor the one most files suggest
        a value for, with the suggested values shown, not taken."""
        if self.series is not None:
            return self.series
        files = [e.dataset.path for e in self.sw.entries]
        if not files:
            self._status("add datasets to the window first")
            return None
        if not all(files):
            self._status("datasets not read from a file cannot be in a series")
            return None
        s = S.from_files(files, name=self.sw.title)
        s.factor = S.guess_factor(s)
        s.unit = S.FACTORS[s.factor]
        self._bind(s, None)
        self.suggest(quiet=s.factor != "time")
        log.info("%s: series started, %d points, factor %s", self.sw.title, len(s.points),
                 s.factor)  # fmt: skip
        return s

    def suggest(self, quiet: bool = False) -> None:
        s = self.series
        if s is None:
            return
        table = self.time_table if s.factor == "time" else None
        self.model.suggestions = {id(p): g for p, g in zip(s.points, s.suggestions(table),
                                                            strict=True)}  # fmt: skip
        self.model.reset()
        self.table.resizeColumnsToContents()
        n = sum(g is not None for g in self.model.suggestions.values())
        if quiet:
            return
        if s.factor == "time" and not s.t0 and table is None:
            self._status("time: give t0 (when the exchange started) or a table of times, then "
                         "Suggest", 10000)  # fmt: skip
        else:
            self._status(f"{n} of {len(s.points)} values suggested; Accept takes them")

    def accept(self) -> None:
        s = self.series
        if s is None:
            return
        rows = self._rows() or range(len(s.points))
        taken = 0
        for i in rows:
            g = self.model.suggestion(s.points[i])
            if g is not None:
                s.accept(i, g)
                taken += 1
        self.model.reset()
        self._edited()
        self._status(f"{taken} suggested values taken")

    def sort(self) -> None:
        if self.series is not None:
            self.series.sort()
            self._reordered(colour=True)

    def name_points(self) -> None:
        if self.series is not None:
            self.series.name_points()
            self.model.reset()
            self._edited()

    def move(self, step: int) -> None:
        s = self.series
        rows = self._rows()
        if s is None or not rows:
            return
        n = len(s.points)
        order = list(range(n))
        for r in rows if step < 0 else list(reversed(rows)):
            t = r + step
            if 0 <= t < n and t not in rows:
                order[r], order[t] = order[t], order[r]
                rows = [t if x == r else x for x in rows]
        s.points = [s.points[i] for i in order]
        self._reordered()
        sel = self.table.selectionModel()
        for r in rows:
            sel.select(self.model.index(r, 0), QtCore.QItemSelectionModel.SelectionFlag.Select
                       | QtCore.QItemSelectionModel.SelectionFlag.Rows)  # fmt: skip

    def _reordered(self, colour: bool = False) -> None:
        self.model.reset()
        self.apply_order()
        if colour:
            self.colour()
        self._edited()

    def assign(self, field: str) -> None:
        rows = self._rows()
        if self.series is None or len(rows) != 1:
            self._status("select one point first")
            return
        p = self.series.points[rows[0]]
        path = self.ask_file(f"{'Hand list' if field == 'hand' else 'Peak list'} for {p.name}")
        if path:
            setattr(p, field, str(Path(path).resolve()))
            self.model.reset()
            self._edited()

    def ask_file(self, title: str) -> str | None:
        start = self.series.path.parent if self.series and self.series.path else Path()
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, title, str(start), PEAKLIST_FILTER)
        return path or None

    # ------------------------------------------------------------------ files

    def open_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open series", "", SERIES_FILTER)
        if path:
            self.open(path)

    def open(self, path: str | Path, restore: bool = False) -> Series | None:
        """Read the series in ``path`` into this window: its datasets are opened and join the
        window in the series' order; the window's other datasets are added after them as
        points without values. Datasets not found or not read stay as points, marked. With
        ``restore`` (a session opening) the window keeps its colours and name."""
        if self.series is not None and not self.close_series():
            return None
        try:
            s = S.read_series(path)
        except (OSError, ValueError) as exc:
            log.error("%s: cannot be opened as a series: %s", path, exc)
            QtWidgets.QMessageBox.warning(self, "Open series", f"{path}\n\n{exc}")
            return None
        saved = _snapshot(s)
        have = {_key(e.dataset.path) for e in self.sw.entries if e.dataset.path}
        new = []
        for p in s.points:
            if not p.dataset or _key(p.dataset) in have or not Path(p.dataset).exists():
                continue
            try:
                new.append(self.sw.hub.workspace.open(p.dataset))
            except Exception as exc:  # noqa: BLE001 (any reader error is shown, not fatal)
                log.error("series %s: %s cannot be read: %s", s.name, p.dataset, exc)
                continue
            have.add(_key(p.dataset))
        self.sw.add_datasets(new)
        self.sw.hub.datasets_changed.emit()
        self._bind(s, saved, colour=not restore)
        if not self.sw.name and not restore:
            self.sw.rename(s.name)
        log.info("%s: series %s opened (%d points)", self.sw.title, s.name, len(s.points))
        return s

    def save(self, ask: bool = False) -> Path | None:
        """Save the series to its file, else (or with ``ask``) to one chosen."""
        s = self.series
        if s is None:
            return None
        path = s.path
        if ask or path is None:
            path = self.ask_save_path(s)
            if not path:
                return None
        try:
            path = S.write_series(s, path)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Save series", f"{path}\n\n{exc}")
            return None
        self._saved = _snapshot(s)
        self.sw.series_changed()
        self._status(f"series saved: {path}")
        return path

    def ask_save_path(self, s: Series) -> str | None:
        first = next((p.file for p in s.points if p.file), None)
        folder = s.path.parent if s.path else Path(first).parent if first else Path()
        start = folder / (s.name.replace(" ", "_").replace(":", "") + S.SUFFIX)
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Save series {s.name}", str(start), SERIES_FILTER)  # fmt: skip
        if chosen and not Path(chosen).suffix:
            chosen += S.SUFFIX
        return chosen or None

    def forget_changes(self) -> None:
        """Take the series as saved (its changes were discarded elsewhere: the main window's
        question on quitting), so closing the window does not ask again."""
        if self.series is not None:
            self._saved = _snapshot(self.series)

    def may_close(self) -> bool:
        """Whether the series may go (its window closing, or Close series): asks to save it
        when it has unsaved changes."""
        if not self.is_modified():
            return True
        answer = ask_unsaved_series(self, self.series.name)
        if answer == "save":
            return self.save() is not None
        return answer == "discard"

    def close_series(self) -> bool:
        """End the series (asking first when it has unsaved changes); the window's datasets
        stay."""
        if self.series is None:
            return True
        if not self.may_close():
            return False
        self.series = None
        self._saved = None
        self.model.suggestions = {}
        self.model.reset()
        self.pages.setCurrentIndex(0)
        self.sw.series_changed()
        return True

    def pin(self, on: bool) -> None:
        """Pin the points selected (drawn at every step, as references), or unpin them."""
        if self.series is None:
            return
        entries = [e for r in self._rows() if (e := self.entry(self.series.points[r]))]
        if not entries:
            self._status("select the points to pin first")
            return
        self.sw.set_pinned(entries, on)

    def _menu(self, pos: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self)
        menu.addAction("Pin", lambda: self.pin(True)).setToolTip(
            "Draw the points selected at every step through the points, as references")
        menu.addAction("Unpin", lambda: self.pin(False))
        menu.addSeparator()
        for action in self.actions:
            if action is None:
                menu.addSeparator()
                continue
            text, slot, tip = action
            menu.addAction(text, slot).setToolTip(tip)
        menu.exec(self.table.viewport().mapToGlobal(pos))


class AnalysisPanel(QtWidgets.QTabWidget):
    """The flyout's tabs: Series first; the peak table and others as they are built."""

    def __init__(self, window) -> None:
        super().__init__()
        self.series_tab = SeriesTab(window)
        self.addTab(self.series_tab, "Series")
