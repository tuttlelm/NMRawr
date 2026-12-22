# SPDX-License-Identifier: GPL-3.0-or-later
"""A Spectra window: datasets overlaid as contours, two crosshairs, the keys and toolbar,
3D planes, and the redraw times (docs/GUI.md, "Windows", "Mouse and keys", "Crosshairs",
"Drawing").

Each dataset is drawn as one path per sign (`ContourItem`), from lines computed once per plane
and level setting (`nmrawr.gui.contours`), so panning and zooming only move the view. Drawing
is Qt's own painter on the CPU, without OpenGL, so the window works over a remote desktop.
"""

from __future__ import annotations

import copy
import logging
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from nmrawr import io
from nmrawr.gui import icons
from nmrawr.gui.analysis import AnalysisPanel
from nmrawr.gui.contours import (
    ContourCache,
    Lines,
    contour_lines_by_level,
    estimate_vertices,
    level_key,
)
from nmrawr.gui.keys import ACTIONS, KEY_SETS, PLANE_ACTIONS, action_for
from nmrawr.gui.listfiles import ChangedOnDisk, ListFiles, file_stamp
from nmrawr.gui.model import (
    AUTO_CLIMB,
    AUTO_LEVEL,
    CROSSHAIRS,
    MAX_LINES,
    ContourSettings,
    Dataset,
    DatasetView,
    PlotSettings,
    UnreadableDataset,
    WindowAxes,
    Workspace,
    axis_name,
    dataset_dims,
    default_axes,
    dim_number,
    level_exponent,
    power_of_ten,
)
from nmrawr.gui.peak_edit import PeakEditor
from nmrawr.gui.peaks import (
    PeakEntry,
    PeakItem,
    PeaksTab,
    PeakTableWindow,
    check_cell,
    peak_text,
    tick_actions,
    tick_header,
)
from nmrawr.gui.peakview import (
    LIST_COLORS,
    PeakListView,
    fold_text,
    peak_groups,
    plane_classes,
    resolve_dims,
    shown_positions,
)
from nmrawr.gui.readout import CROSSHAIR_COLORS, CrosshairBar
from nmrawr.gui.session import DatasetRef, EntryState, PeakListState, Session, WindowState
from nmrawr.gui.timing import RedrawLog
from nmrawr.peaklists import ListDim, PeakList
from nmrawr.plots import PALETTES, palette_colors
from nmrawr.series import sample_indices

log = logging.getLogger(__name__)

pg.setConfigOptions(useOpenGL=False, antialias=False, background="w", foreground="k")

_NUCLEI = {"1H": "¹H", "15N": "¹⁵N", "13C": "¹³C", "19F": "¹⁹F", "31P": "³¹P"}
SINGLE_COLORS = ("#000000", "#d40000")  # positive, negative: a window with one dataset
ZOOM_STEP = 1.5
STACK_WARN_VERTICES = 3_000_000  # a stack this big may redraw slowly: the window says so
MAX_DRAWN_VERTICES = 5_000_000  # contour drawing stops here and says why: drawing this many
# takes about 170 ms a redraw in software (the FimH overlay, 590,000, about 20 ms)
LIST_ALL = 40  # more datasets than this in a window: its tables list only those shown
SHOW_AT_START = 10  # datasets shown when more than LIST_ALL open a window at once
INLINE_MS = 150  # contour work done at once; the rest goes on between window events
TICK_MS = 40  # contour work per slice in the background
SHOW_EVERY_MS = 200  # partial results drawn at most this often, and at most a fifth of the
# time (the interval grows with how long drawing them takes)
PAN_STEP = 0.1  # of the view, per key press or wheel notch
LEVELS_WAIT_MS = 10  # a level change is drawn after the input waiting (docs/GUI.md, "Drawing")


class Hub(QtCore.QObject):
    """What the windows share: the workspace (datasets, peak lists, crosshairs), the contour
    cache, the key map, the windows and peak tables open, the peaks selected (a set of peak
    numbers per list name), and peak-list edits: each made through `edit`, so it can be undone
    (`undo`, the latest first, whichever list it changed), and each list changed since it was
    read or saved marked (`modified`)."""

    crosshairs_changed = QtCore.Signal()
    keymap_changed = QtCore.Signal()
    windows_changed = QtCore.Signal()
    peaklists_changed = QtCore.Signal()
    datasets_changed = QtCore.Signal()  # datasets opened outside the main window (a series)
    dataset_read = QtCore.Signal(object)  # a Dataset's data were read (its noise is known)
    peaks_selected = QtCore.Signal()
    peaklist_edited = QtCore.Signal(object)  # the PeakList changed

    UNDO_DEPTH = 200

    def __init__(self, workspace: Workspace | None = None, keys: str = "Set 1") -> None:
        super().__init__()
        self.workspace = workspace or Workspace()
        self.workspace.on_read = self._dataset_read
        self.cache = ContourCache()
        self.keys = keys
        self.keymap = dict(KEY_SETS[keys])
        self.windows: list[SpectraWindow] = []
        self.tables: list[PeakTableWindow] = []
        self.selection: dict[str, set[int]] = {}
        self.undo_stack: list[tuple[PeakList, pd.DataFrame, str]] = []
        self.modified: set[int] = set()  # ids of the peak lists changed since read or saved
        self.files = ListFiles()  # the lists' files as read or saved here
        self.copied_view: dict | None = None  # a window's x and y ranges, for "Paste view"
        self._count = 0

    def set_keys(self, name: str) -> None:
        self.keys = name
        self.keymap = dict(KEY_SETS[name])
        self.keymap_changed.emit()

    def place_crosshair(self, color: str, shifts: dict[str, float]) -> None:
        self.workspace.crosshairs.place(color, shifts)
        self.crosshairs_changed.emit()

    def new_window(self, datasets: list[Dataset] = ()) -> SpectraWindow:
        self._count += 1
        w = SpectraWindow(self, self._count)
        if datasets:
            w.add_datasets(list(datasets))
        w.full()
        self.windows.append(w)
        self.windows_changed.emit()
        return w

    def _dataset_read(self, dataset: Dataset) -> None:
        """A dataset's data were read: keep the data in memory within the workspace's limit,
        dropping first those of datasets no window shows."""
        shown = [e.dataset for w in self.windows for e in w.entries if e.settings.shown]
        self.workspace.trim(shown + [dataset])
        self.dataset_read.emit(dataset)

    def forget(self, window: SpectraWindow) -> None:
        if window in self.windows:
            self.windows.remove(window)
            self.windows_changed.emit()

    # ---------------------------------------------------------------- peak lists

    def open_peaklists(self, paths, parent: QtWidgets.QWidget | None = None) -> list[PeakList]:
        """The peak lists of ``paths``, each file read once; a file that cannot be read is
        logged (and shown, with ``parent``) and skipped."""
        out = []
        for p in paths:
            try:
                out.extend(self.read_peaklists(p))
            except Exception as exc:  # noqa: BLE001 (any reader error is shown, not fatal)
                log.error("%s: cannot be read as a peak list: %s", p, exc)
                if parent is not None:
                    QtWidgets.QMessageBox.warning(parent, "Open peak lists",
                                                  f"{p}\n\ncannot be read: {exc}")  # fmt: skip
        self.peaklists_changed.emit()
        return out

    def read_peaklists(self, path: str | Path) -> list[PeakList]:
        """`Workspace.open_peaklists`, with the file as read kept in `files` (taken before
        reading: a change while it is read shows as a change on disk)."""
        stamp = None if self.files.tracked(path) else file_stamp(path)
        found = self.workspace.open_peaklists(path)
        if stamp is not None and found:
            self.files.track(path, stamp)
        return found

    def lists_of_file(self, path: str | Path) -> list[PeakList]:
        """The open lists read from or saved to ``path``, in the order opened."""
        key = self.files.key(path)
        return [pl for pl in self.workspace.peaklists
                if pl.path and self.files.key(pl.path) == key]  # fmt: skip

    def _forget_file(self, path: str | Path | None, keep: PeakList | None = None) -> None:
        """Stop following ``path`` unless an open list other than ``keep`` refers to it."""
        if path and not [pl for pl in self.lists_of_file(path) if pl is not keep]:
            self.files.forget(path)

    def reload_peaklists(self, path: str | Path) -> list[PeakList]:
        """Read ``path`` again into the lists open from it (their names stay): the peaks
        replaced, the unsaved changes lost (Undo brings back each list's peaks as they were).
        A file holding another number of lists than are open from it raises ValueError."""
        lists = self.lists_of_file(path)
        stamp = file_stamp(path)
        new = io.read_peaklists_nd(path)
        if len(new) != len(lists):
            raise ValueError(f"{path} now holds {len(new)} peak lists, {len(lists)} are open "
                             "from it: close them and open the file again")  # fmt: skip
        for pl, fresh in zip(lists, new, strict=True):
            before = pl.peaks.copy()
            same_dims = fresh.dims == pl.dims
            pl.dims, pl.peaks, pl.source = fresh.dims, fresh.peaks, fresh.source
            pl.refresh_table()
            if same_dims:
                self.undo_stack.append((pl, before, "reloaded from file"))
                del self.undo_stack[:-self.UNDO_DEPTH]
            else:  # the peaks before do not fit the list now
                self.undo_stack = [u for u in self.undo_stack if u[0] is not pl]
            self.modified.discard(id(pl))
            self._prune_selection(pl)
            log.info("%s: reloaded from %s (%d peaks)", pl.name, path, len(pl.peaks))
            self.peaklist_edited.emit(pl)
        if stamp is not None:
            self.files.track(path, stamp)
        self.peaklists_changed.emit()
        return lists

    # ---------------------------------------------------------------- peak-list edits

    def edit(self, pl: PeakList, what: str, change: Callable[[], object]) -> object:
        """Make a change to ``pl`` (``change`` edits it in place) that can be undone; ``what``
        says what it was (for the log and Undo). Returns what ``change`` returns."""
        before = pl.peaks.copy()
        result = change()
        if pl.peaks.equals(before):
            return result
        self.undo_stack.append((pl, before, what))
        del self.undo_stack[:-self.UNDO_DEPTH]
        self.modified.add(id(pl))
        self._prune_selection(pl)
        log.info("%s: %s", pl.name, what)
        self.peaklist_edited.emit(pl)
        return result

    def _prune_selection(self, pl: PeakList) -> None:
        """Peaks no longer in ``pl`` are no longer selected."""
        if pl.name in self.selection:
            self.selection[pl.name] &= set(pl.peaks["peak"].dropna().astype(int))
            if not self.selection[pl.name]:
                del self.selection[pl.name]

    def undo(self) -> str | None:
        """Undo the latest peak-list edit; returns what it was (None: nothing to undo)."""
        if not self.undo_stack:
            return None
        pl, before, what = self.undo_stack.pop()
        pl.peaks = before
        pl.refresh_table()
        self.modified.add(id(pl))
        log.info("%s: undone: %s", pl.name, what)
        self.peaklist_edited.emit(pl)
        return f"{pl.name}: {what}"

    def is_modified(self, pl: PeakList) -> bool:
        return id(pl) in self.modified

    SAVE_SUFFIXES = (".nef", ".xpk", ".list")

    def save_peaklist(self, pl: PeakList, path: str | Path, overwrite: bool = False) -> Path:
        """Write ``pl`` to ``path``: NEF (NMRawr's own format, everything kept), ``.xpk`` or
        Sparky ``.list`` by its suffix (another suffix: NEF; what ``.xpk`` and Sparky leave out
        is asked about before, `peaks.not_kept`); the list refers to that file from then on.
        Overwriting a file keeps a copy of it first (``<name>.bak``, numbered when one
        exists). A file another program changed since it was read or saved here raises
        `ChangedOnDisk`, unless ``overwrite``."""
        path = Path(path)
        if path.suffix.lower() not in self.SAVE_SUFFIXES:
            path = path.with_suffix(".nef")
        if not overwrite and self.files.state(path) == "changed":
            raise ChangedOnDisk(path)
        if path.exists():
            backup = path.with_name(path.name + ".bak")
            n = 1
            while backup.exists():
                n += 1
                backup = path.with_name(f"{path.name}.bak{n}")
            shutil.copy2(path, backup)
            log.info("%s: kept a copy as %s", path.name, backup.name)
        if path.suffix.lower() == ".xpk":
            io.write_xpk_peaklist(pl, path)
        elif path.suffix.lower() == ".list":
            io.write_sparky_peaklist(pl, path)
        else:
            io.write_nef_peaklist(pl, path)
        old, pl.path = pl.path, str(path)
        self.files.track(path)
        if old and self.files.key(old) != self.files.key(path):
            self._forget_file(old, keep=pl)
        self.modified.discard(id(pl))
        self.peaklists_changed.emit()
        self.peaklist_edited.emit(pl)
        return path

    def new_peaklist(self, dataset: Dataset) -> PeakList:
        """An empty list for peaks picked in ``dataset``, named "<dataset> picked", with the
        dataset's dimensions (the direct one first, as ``.xpk`` lists them)."""
        axes = dataset.spectrum.axes
        dims = tuple(ListDim(ax.label, ax.nucleus, ax.sf, ax.sw) for ax in reversed(axes))
        pl = PeakList(f"{dataset.name} picked", dims, pd.DataFrame())
        self.workspace.add_peaklist(pl)
        self.modified.add(id(pl))
        self.peaklists_changed.emit()
        return pl

    def close_peaklist(self, pl: PeakList) -> None:
        """Take ``pl`` out of every window, close its table and forget it."""
        for w in self.windows:
            w.remove_peaklist(pl)
        for t in [t for t in self.tables if t.pl is pl]:
            t.close()
        self.selection.pop(pl.name, None)
        self._forget_file(pl.path, keep=pl)
        self.workspace.close_peaklist(pl)
        self.peaklists_changed.emit()

    def set_selection(self, selection: dict[str, set[int]]) -> None:
        """Replace the whole selection (peak numbers per list name)."""
        selection = {k: {int(n) for n in v} for k, v in selection.items() if v}
        if selection != self.selection:
            self.selection = selection
            self.peaks_selected.emit()

    def select_peaks(self, pl: PeakList, numbers) -> None:
        """Select the peaks ``numbers`` of ``pl`` (replacing its selection) in every window and
        table."""
        numbers = {int(n) for n in numbers}
        if self.selection.get(pl.name, set()) == numbers:
            return
        if numbers:
            self.selection[pl.name] = numbers
        else:
            self.selection.pop(pl.name, None)
        self.peaks_selected.emit()

    def centre_on_peak(self, pl: PeakList, number: int) -> None:
        """Centre each window showing ``pl`` on its peak ``number`` (and its plane)."""
        for w in self.windows:
            w.centre_on(pl, number)

    def show_table(self, pl: PeakList) -> PeakTableWindow:
        """The table window of ``pl``, opened unless it is open, and raised."""
        t = next((t for t in self.tables if t.pl is pl), None)
        if t is None:
            t = PeakTableWindow(self, pl)
            self.tables.append(t)
        t.show()
        t.raise_()
        return t

    def forget_table(self, table: PeakTableWindow) -> None:
        if table in self.tables:
            self.tables.remove(table)

    # ---------------------------------------------------------------- sessions

    def session(self, windows: list[SpectraWindow] | None = None) -> Session:
        """The open windows (or ``windows`` of them, for one saved on its own) as a session
        (`nmrawr.gui.session`). Datasets not read from a file cannot be kept, so they
        raise."""
        windows = self.windows if windows is None else windows
        used = [e.dataset for w in windows for e in w.entries]
        datasets = list(dict.fromkeys(d for d in self.workspace.datasets if d in used))
        nofile = [d.name for d in datasets if not d.path]
        if nofile:
            raise ValueError(f"not read from a file, cannot go in a session: {nofile}")
        index = {id(d): i for i, d in enumerate(datasets)}
        shown = [e.peaklist for w in windows for e in w.peak_entries]
        lists = list(dict.fromkeys(pl for pl in self.workspace.peaklists if pl in shown))
        nofile = [pl.name for pl in lists if not pl.path]
        if nofile:
            raise ValueError(f"peak lists not read from a file, cannot go in a session: {nofile}")
        list_index = {id(pl): i for i, pl in enumerate(lists)}
        return Session(
            datasets=[DatasetRef(d.name, d.path) for d in datasets],
            windows=[w.state(index, list_index) for w in windows],
            crosshairs=copy.deepcopy(self.workspace.crosshairs.positions),
            peaklists=[DatasetRef(pl.name, pl.path) for pl in lists],
        )

    def restore(self, session: Session, add: bool = False) -> list[SpectraWindow]:
        """Open the windows of ``session``: its datasets and peak lists read (or taken from
        those open: one copy each, edits included), each window as saved. Datasets whose files
        are missing (``path`` None) or cannot be read are left out, and said so. With ``add``
        the windows join those open: the crosshairs stay where they are, and a window number
        or name already used is given another (the next number; a name with " (2)")."""
        datasets: list[Dataset | None] = []
        for ref in session.datasets:
            if ref.path is None:
                datasets.append(None)
                continue
            try:
                datasets.append(self.workspace.open(ref.path))
            except Exception as exc:  # noqa: BLE001 (any reader error: left out, not fatal)
                log.error("session: %s (%s) cannot be read: %s", ref.name, ref.path, exc)
                datasets.append(None)
        lists: list[PeakList | None] = []
        for ref in session.peaklists:
            lists.append(None)
            if ref.path is None:
                continue
            try:
                found = self.read_peaklists(ref.path)
            except Exception as exc:  # noqa: BLE001 (any reader error: left out, not fatal)
                log.error("session: peak list %s (%s) cannot be read: %s", ref.name, ref.path,
                          exc)  # fmt: skip
                continue
            named = [pl for pl in found if pl.name == ref.name]
            lists[-1] = named[0] if named else found[0] if len(found) == 1 else None
            if lists[-1] is None:
                log.error("session: no peak list %s in %s", ref.name, ref.path)
        if session.peaklists:
            self.peaklists_changed.emit()
        for c, shifts in session.crosshairs.items():
            if add:
                break
            if c in CROSSHAIRS and isinstance(shifts, dict):
                self.workspace.crosshairs.positions[c] = {
                    str(n): float(v) for n, v in shifts.items()}  # fmt: skip
        opened = []
        numbers = {w.number for w in self.windows}
        names = {w.name for w in self.windows if w.name}
        for st in session.windows:
            # a default name ("Spectrum N" before 15 Dec 2026) keeps its number; a window
            # renamed gets the next number, used if its name is cleared
            m = re.fullmatch(r"(?:Spectra|Spectrum) (\d+)", st.title.strip())
            if m and int(m[1]) not in numbers:
                number, name = int(m[1]), ""
                self._count = max(self._count, number)
            else:
                self._count = max([self._count, *numbers]) + 1
                number, name = self._count, "" if m else st.title.strip()
            if name and name in names:
                n = 2
                while f"{name} ({n})" in names:
                    n += 1
                name = f"{name} ({n})"
            numbers.add(number)
            if name:
                names.add(name)
            w = SpectraWindow(self, number, name)
            self.windows.append(w)
            w.apply_state(st, datasets, lists)
            opened.append(w)
        self.windows_changed.emit()
        self.crosshairs_changed.emit()
        return opened


class ContourItem(pg.GraphicsObject):
    """Contour lines of one dataset and sign: one path per plane and level, so that a level
    step builds the path of the level that changed only (building paths was most of a level
    step's time: 70% on the FimH overlay, 16 Dec 2026). Paths of levels just left are kept
    (`SPARE_VERTICES`) for stepping back.

    No kept image (Qt's device-coordinate cache): it made repaints that change nothing cheap,
    but for layers larger than the view Qt shifts the kept image when panning and redraws only
    the strip uncovered, which left stale and shifted contours on screen after wheel pans and
    level steps (owner, 14 Dec 2026; reproduced offscreen on the FimH overlay).
    """

    SPARE_VERTICES = 2_000_000

    def __init__(self, color: str, width: float = 1.0) -> None:
        super().__init__()
        # (plane, level) -> (its lines, path, n_vertices): shown, and kept for stepping back
        self._paths: dict[tuple, tuple[Lines, QtGui.QPainterPath, int]] = {}
        self._spare: dict[tuple, tuple[Lines, QtGui.QPainterPath, int]] = {}
        self._rect = QtCore.QRectF()
        self.key: tuple | None = None
        self.n_vertices = 0
        self.level_vertices: dict[float, int] = {}  # drawn vertices per level (all planes)
        self.planes_drawn = 0
        self.built = 0  # paths built by the last set_parts (for tests)
        self.set_pen(color, width)

    def set_pen(self, color: str, width: float = 1.0, dashed: bool = False) -> None:
        self._pen = pg.mkPen(color, width=width)  # cosmetic: the width is in pixels
        if dashed:
            self._pen.setStyle(QtCore.Qt.PenStyle.DashLine)
        self.update()

    def set_parts(self, parts: dict[tuple, Lines], key: tuple | None = None) -> None:
        """Draw ``parts``, lines by (plane, level); a path is built only for lines not drawn
        (or kept) already. ``key`` names what is drawn when it is complete."""
        self.key = key
        old, self._paths, self.built = self._paths, {}, 0
        self.level_vertices = {}
        for (_, lv), lines in parts.items():
            self.level_vertices[lv] = self.level_vertices.get(lv, 0) + lines.n_vertices
        self.planes_drawn = len({pk for pk, _ in parts})
        for k, lines in parts.items():
            if lines.empty:
                continue
            have = old.pop(k, None) or self._spare.pop(k, None)
            if have is None or have[0] is not lines:
                path = pg.arrayToQPath(lines.x, lines.y, connect="finite")
                have = (lines, path, lines.n_vertices)
                self.built += 1
            self._paths[k] = have
        # what is no longer shown is kept, newest first, up to SPARE_VERTICES
        spare, n = {}, 0
        for k, v in [*old.items(), *self._spare.items()]:
            if n + v[2] > self.SPARE_VERTICES:
                break
            spare[k], n = v, n + v[2]
        self._spare = spare
        self.n_vertices = sum(v[2] for v in self._paths.values())
        rect = QtCore.QRectF()
        for _, path, _ in self._paths.values():
            rect = rect.united(path.boundingRect())
        if rect != self._rect:
            self.prepareGeometryChange()
            self._rect = rect
        self.update()

    def boundingRect(self) -> QtCore.QRectF:  # noqa: N802 (Qt's name)
        return self._rect

    def paint(self, painter, option, widget=None) -> None:
        painter.setPen(self._pen)
        for _, path, _ in self._paths.values():
            painter.drawPath(path)


class SpectrumViewBox(pg.ViewBox):
    """The plot area: ppm axes running right to left and top to bottom, crosshairs on the
    mouse. Scrolling moves the lowest contour level (away from you: up, out of the noise),
    Shift + scroll pans, Ctrl + scroll zooms about the mouse and Alt (Option) + scroll steps
    planes."""

    def __init__(self, window: SpectraWindow) -> None:
        super().__init__(invertX=True, invertY=True, enableMenu=False)
        self._window = window
        self._drag_color: str | None = None
        self._drag_peaks: str | None = None  # "box" or "move", in selection mode
        self._drag_start: QtCore.QPointF | None = None
        self._notches = {"levels": 0, "planes": 0}
        self.band = QtWidgets.QGraphicsRectItem()
        pen = QtGui.QPen(QtGui.QColor("#404040"), 1, QtCore.Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        self.band.setPen(pen)
        self.band.setZValue(1100)
        self.band.hide()
        self.addItem(self.band, ignoreBounds=True)

    def _color(self, button, modifiers) -> str | None:
        if button == QtCore.Qt.MouseButton.MiddleButton:
            return "red"
        if button == QtCore.Qt.MouseButton.LeftButton:
            alt = modifiers & QtCore.Qt.KeyboardModifier.AltModifier
            return "red" if alt else "black"
        return None

    def _select_mode_left(self, ev) -> bool:
        return self._window.mode == "select" and ev.button() == QtCore.Qt.MouseButton.LeftButton

    def mouseClickEvent(self, ev) -> None:  # noqa: N802
        """Cursor mode: crosshairs. Selection mode: a left click selects the nearest peak
        (Ctrl: adds or removes it); the middle button still places the red crosshair."""
        if self._select_mode_left(ev):
            ev.accept()
            p = self.mapSceneToView(ev.scenePos())
            ctrl = bool(ev.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier)
            self._window.editor.select_at(p.x(), p.y(), toggle=ctrl)
            return
        color = self._color(ev.button(), ev.modifiers())
        if color is None or (self._window.mode != "cursor"
                             and ev.button() != QtCore.Qt.MouseButton.MiddleButton):  # fmt: skip
            ev.ignore()
            return
        ev.accept()
        self._window.place_crosshair(color, self.mapSceneToView(ev.scenePos()))

    def mouseDragEvent(self, ev, axis=None) -> None:  # noqa: N802
        """Cursor mode: drag a crosshair. Selection mode: a box selects the peaks in it (Ctrl:
        adds them); Shift + drag moves the selected peaks."""
        if ev.isStart():
            self._drag_color = self._color(ev.button(), ev.modifiers())
            self._drag_peaks = None
            if self._select_mode_left(ev):
                shift = ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier
                self._drag_peaks = "move" if shift else "box"
                self._drag_start = self.mapSceneToView(ev.buttonDownScenePos())
        ev.accept()
        if self._drag_peaks is not None:
            self._drag_in_selection_mode(ev)
            return
        if self._drag_color is None or (self._window.mode != "cursor"
                                        and ev.button() != QtCore.Qt.MouseButton.MiddleButton):
            return
        self._window.place_crosshair(self._drag_color, self.mapSceneToView(ev.scenePos()))
        if ev.isFinish():
            self._drag_color = None

    def _drag_in_selection_mode(self, ev) -> None:
        w, start = self._window, self._drag_start
        here = self.mapSceneToView(ev.scenePos())
        dx, dy = here.x() - start.x(), here.y() - start.y()
        if self._drag_peaks == "move":
            w.preview_move(dx, dy)
            if ev.isFinish():
                w.preview_move(0.0, 0.0)
                self._drag_peaks = None
                w.editor.move_selected(dx, dy)
            return
        rect = QtCore.QRectF(start, here).normalized()
        self.band.setRect(rect)
        self.band.show()
        if ev.isFinish():
            self.band.hide()
            self._drag_peaks = None
            add = bool(ev.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier)
            w.editor.select_box(start.x(), here.x(), start.y(), here.y(), add=add)

    def _whole_notches(self, what: str, delta: int) -> int:
        """Whole wheel notches (120 each) turned for ``what``, keeping the rest for the next
        event, so that a trackpad's small steps add up."""
        self._notches[what] += delta
        n = int(self._notches[what] / 120)
        self._notches[what] -= n * 120
        return n

    def wheelEvent(self, ev, axis=None) -> None:  # noqa: N802
        mods = ev.modifiers()
        Mod = QtCore.Qt.KeyboardModifier  # noqa: N806
        # On Linux Qt turns Alt + scroll, and macOS Shift + scroll, into sideways scrolling;
        # delta() is the amount either way.
        delta = ev.delta()
        ev.accept()
        if mods & Mod.ControlModifier:
            s = 1.02 ** (-delta / 8)
            self._window.cause = "zoom"
            self.scaleBy((s, s), self.mapToView(ev.pos()))
        elif mods & Mod.AltModifier:
            if steps := self._whole_notches("planes", delta):
                self._window.step_planes(steps)
        elif mods & Mod.ShiftModifier:
            pd = ev.pixelDelta()
            if not pd.isNull():
                dx, dy = -pd.x(), -pd.y()
            else:
                w, h = self.width(), self.height()
                step = -delta / 120 * PAN_STEP
                horizontal = ev.orientation() == QtCore.Qt.Orientation.Horizontal
                dx, dy = (step * w, 0.0) if horizontal else (0.0, step * h)
            self._window.cause = "pan"
            self.move_view(dx, dy)
        else:
            n = self._whole_notches("levels", delta)
            for _ in range(abs(n)):
                self._window.do("levels_up" if n > 0 else "levels_down")

    def move_view(self, dx: float, dy: float) -> None:
        """Move what is shown by (dx, dy) pixels on the screen (right and down positive)."""
        a = self.mapToView(QtCore.QPointF(0.0, 0.0))
        b = self.mapToView(QtCore.QPointF(dx, dy))
        self.translateBy(x=b.x() - a.x(), y=b.y() - a.y())


class TimedPlotWidget(pg.PlotWidget):
    """The plot, timing each repaint (Qt paints the whole view in paintEvent)."""

    painted = QtCore.Signal(float)

    def __init__(self, window: SpectraWindow, view_box: SpectrumViewBox) -> None:
        super().__init__(viewBox=view_box)
        self._window = window
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    def paintEvent(self, ev) -> None:  # noqa: N802
        t0 = time.perf_counter()
        super().paintEvent(ev)
        self.painted.emit((time.perf_counter() - t0) * 1000)

    def viewportEvent(self, ev) -> bool:  # noqa: N802
        # The view passes the window's activation on to the scene, whose graphics widgets
        # (pyqtgraph's plot, axes and view box) then repaint everything, although nothing in
        # the plot looks different in an inactive window: every switch between windows redrew
        # the whole spectrum. The scene is not told.
        if ev.type() in (QtCore.QEvent.Type.WindowActivate, QtCore.QEvent.Type.WindowDeactivate):
            return False
        return super().viewportEvent(ev)

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if not self._window.handle_key(ev):
            super().keyPressEvent(ev)


@dataclass(eq=False)
class Entry:
    """One dataset in one window: its view, its contour settings and its drawn items."""

    dataset: Dataset
    view: DatasetView | None  # None: the dataset lacks one of the window's nuclei
    settings: ContourSettings
    items: dict[int, ContourItem] = field(default_factory=dict)
    dims: tuple[int, int, int | None] | None = None  # a chosen mapping (a repeated nucleus)


def key_text(ev: QtGui.QKeyEvent) -> str:
    """A key press as the key map writes it (``"Ctrl+Up"``, ``"Num+8"``); macOS's Command key
    comes as Ctrl."""
    return QtGui.QKeySequence(ev.keyCombination()).toString(
        QtGui.QKeySequence.SequenceFormat.PortableText
    )


def _swatch(color: str) -> str:
    """Style sheet for a colour button drawn flat in exactly ``color``. With a border set, Qt
    drops the native button look, whose gradient and hover highlight change the colour."""
    flat = f"background-color: {color}; border: 1px solid #808080; border-radius: 2px;"
    return (f"QPushButton {{ {flat} }} QPushButton:hover {{ border: 2px solid #404040; }} "
            f"QPushButton:pressed {{ {flat} }}")


def _on_screen(rect: QtCore.QRect) -> QtCore.QRect:
    """``rect`` as saved, unless no screen shows its top left corner (a session from another
    machine or display): then the same size, on the primary screen."""
    screens = QtGui.QGuiApplication.screens()
    if any(s.availableGeometry().contains(rect.topLeft()) for s in screens) or not screens:
        return rect
    avail = QtGui.QGuiApplication.primaryScreen().availableGeometry()
    w, h = min(rect.width(), avail.width()), min(rect.height(), avail.height())
    return QtCore.QRect(avail.x() + 40, avail.y() + 40, w, h)


def _tint(color: str, amount: float = 0.55) -> str:
    """``color`` mixed with white (for negative contours)."""
    c = QtGui.QColor(color)
    r, g, b = (int(v + (255 - v) * amount) for v in (c.red(), c.green(), c.blue()))
    return QtGui.QColor(r, g, b).name()


class Panel(QtWidgets.QDockWidget):
    """A Spectra window's panel (settings, analysis): closing it with its own close button
    shrinks the window again, as the toolbar's toggle does (`SpectraWindow.set_panel_shown`)."""

    def __init__(self, title: str, window: SpectraWindow) -> None:
        super().__init__(title, window)
        self._window = window

    def closeEvent(self, ev) -> None:  # noqa: N802
        if self.isFloating():
            super().closeEvent(ev)
            return
        ev.ignore()
        self._window.set_panel_shown(self, False)


class SpectraWindow(QtWidgets.QMainWindow):
    """A Spectra window: a separate top-level window with its own datasets, contour settings
    and view. It is "Spectra N" (``number``) until renamed (``name``)."""

    def __init__(self, hub: Hub, number: int, name: str = "") -> None:
        super().__init__()
        self.hub = hub
        self.number = number
        self.name = name.strip()
        self._icon_colors: tuple[str, ...] | None = None
        title = self.title
        self.entries: list[Entry] = []
        self.axes: WindowAxes | None = None  # set by the first dataset
        # crosshair positions of the axes not linked to the other windows ("x", "y")
        self.local_crosshairs: dict[str, dict[str, float]] = {c: {} for c in CROSSHAIRS}
        # levels are shown in units of 10**level_exponent (still raw intensities); set from the
        # first datasets and then kept, so the numbers stay comparable while stepping
        self.level_exponent: int | None = None
        self.list_all = False  # a large window's tables list every dataset (`listed`)
        self.step_count = 1  # datasets a step shows (`step_datasets`)
        # where the last step went (the next starts there) and what it drew, not pinned
        self._stepped: tuple[Entry, list[Entry]] | None = None
        self._settled = False  # levels set in this redraw for datasets drawn the first time
        self.palette = "temperature"  # overlay colours (nmrawr.plots.PALETTES)
        self.mode = "cursor"
        self.cause = "other"
        self.timing = RedrawLog(title)
        self.resize(1000, 700)  # the status bar's crosshair fields fit

        self.vb = SpectrumViewBox(self)
        self.plot = TimedPlotWidget(self, self.vb)
        self.plot.getPlotItem().showGrid(False, False)
        self.plot.hideButtons()  # pyqtgraph's auto-range "A": Full (F) does this
        self.plot_settings = PlotSettings()
        self.apply_plot_settings()
        for side in ("left", "bottom", "right", "top"):  # axis titles: no repaint on hover
            self.plot.getPlotItem().getAxis(side).label.setAcceptHoverEvents(False)
        self.vb.disableAutoRange()
        self.setCentralWidget(self.plot)
        self.plot.painted.connect(self._painted)
        self._flush = QtCore.QTimer(self, singleShot=True, interval=400)
        self._flush.timeout.connect(self.timing.flush)

        self.lines: dict[str, tuple[pg.InfiniteLine, pg.InfiniteLine]] = {}
        for c in CROSSHAIRS:
            pen = pg.mkPen(CROSSHAIR_COLORS[c], width=1)
            v = pg.InfiniteLine(angle=90, movable=False, pen=pen)
            h = pg.InfiniteLine(angle=0, movable=False, pen=pen)
            for line in (v, h):
                line.setZValue(1000)
                line.hide()
                self.vb.addItem(line, ignoreBounds=True)
            self.lines[c] = (v, h)

        self._make_toolbar()
        # the settings panel: tabs (docs/GUI.md, "Axes across windows")
        self.table = ContourTable(self)
        self.view_tab = ViewTab(self)
        self.tabs = QtWidgets.QTabWidget()
        self.peak_entries: list[PeakEntry] = []
        self.editor = PeakEditor(self)
        self.mouse: QtCore.QPointF | None = None  # the mouse in ppm, while over the spectrum
        self.peaks_tab = PeaksTab(self)
        self.tabs.addTab(self.table, "Contours")
        self.tabs.addTab(self.view_tab, "View")
        self.tabs.addTab(self.peaks_tab, "Peaks")
        # panels (objectName): their width or height when last closed, and the window's x or
        # y before and after opening one moved it (`set_panel_shown`)
        self._panel_size: dict[str, int] = {}
        self._panel_moved: dict[str, tuple[int, int] | None] = {}
        dock = Panel("Settings", self)
        dock.setObjectName("settings")
        dock.setWidget(self.tabs)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.settings_dock = dock
        # the border between the spectrum and the panel, drawn so it is seen to be draggable
        # (owner, 16 Dec 2026: it could not be told from the background)
        self.setStyleSheet("QMainWindow::separator { background: #c4c9cf; width: 6px; "
                           "height: 6px; } QMainWindow::separator:hover { background: #7f8a96; }")
        # panels at the right end of the toolbar, apart from the spectrum operations; a toggle,
        # pressed while the panel is open (and bringing it back after it is closed)
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                             QtWidgets.QSizePolicy.Policy.Preferred)  # fmt: skip
        self.toolbar.addWidget(spacer)
        # opening and closing it makes the window taller and shorter, keeping the spectrum
        show = self.settings_action = QtGui.QAction("Settings", self, checkable=True)
        show.setChecked(True)
        show.triggered.connect(self.set_settings_shown)
        dock.visibilityChanged.connect(lambda: self.settings_action.setChecked(
            not self.settings_dock.isHidden()))
        show.setToolTip("Show or hide the settings (contours, view)")
        self.toolbar.addAction(show)
        # the analysis flyout (docs/GUI.md, "analysis"): at the right, widened by its edge,
        # floated as its own window and docked again; hidden until asked for
        self.analysis = AnalysisPanel(self)
        flyout = Panel("Analysis", self)
        flyout.setObjectName("analysis")
        flyout.setWidget(self.analysis)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, flyout)
        # the whole height of the window, the settings panel beside it (tall tables)
        self.setCorner(QtCore.Qt.Corner.BottomRightCorner,
                       QtCore.Qt.DockWidgetArea.RightDockWidgetArea)  # fmt: skip
        flyout.hide()
        self.analysis_dock = flyout
        # opening and closing it widens and narrows the window, so the spectrum keeps its size
        show = self.analysis_action = QtGui.QAction("Analysis", self, checkable=True)
        show.triggered.connect(self.set_analysis_shown)
        flyout.visibilityChanged.connect(lambda: show.setChecked(not flyout.isHidden()))
        show.setToolTip("Show or hide the analysis panel (the series of this window's "
                        "datasets)")  # fmt: skip
        self.toolbar.addAction(show)
        # the crosshair fields (owner's layout, 16 Dec 2026): positions typed in move them
        self.readout = CrosshairBar(self.set_crosshair)
        self.statusBar().addWidget(self.readout, 1)
        # contour work: planes still to compute (dataset, plane), done a slice at a time
        self._queue: list[tuple[Entry, int]] = []
        self._ready: dict[tuple, list[Lines]] = {}  # per level
        self._done = self._total = 0
        self._show_after = 0.0
        # datasets with planes computed since they were last drawn: kept across slices, since
        # a slice that ends before the next drawing is due leaves them to a later one
        self._touched: list[Entry] = []
        self._job = QtCore.QTimer(self, singleShot=True, interval=0)
        self._job.timeout.connect(lambda: self._work(TICK_MS))
        # level changes (wheel, keys, the contour panel) take effect at once and are drawn once
        # the input waiting is read: steps that come while a redraw runs are drawn together
        self._levels_pending: list[Entry] = []
        self._levels_timer = QtCore.QTimer(self, singleShot=True, interval=LEVELS_WAIT_MS)
        self._levels_timer.timeout.connect(self._redraw_levels)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setFormat("drawing %v of %m planes")
        self.stop_button = QtWidgets.QPushButton("Stop")
        self.stop_button.setToolTip("Stop drawing contours (Esc); what is drawn stays")
        self.stop_button.clicked.connect(lambda: self.stop_contours())
        for widget in (self.progress, self.stop_button):
            widget.hide()
            self.statusBar().addPermanentWidget(widget)
        # the last repaint's time and, after contour work, its computing time per plane
        self.timing_label = QtWidgets.QLabel()
        self.timing_label.setToolTip(
            "draw: the last repaint of the plot (every dataset and plane shown)\n"
            "contours: the time to compute the contours of one plane of one dataset, on "
            "average, in the last contour work (until the next view change without any)")
        self.statusBar().addPermanentWidget(self.timing_label)
        self._computed: dict[tuple[int, int], float] = {}  # (dataset entry, plane): ms
        self._computed_new = False
        self._contour_note = ""
        self._ms_per_plane: float | None = None  # recent contour time per plane and sign
        self._from_levels = False  # the pending contour work comes from a level change
        self._complete_levels: dict[int, float] = {}  # id(entry): level last drawn complete

        hub.crosshairs_changed.connect(self.update_crosshairs)
        hub.peaks_selected.connect(lambda: self.update_peaks())
        hub.peaklist_edited.connect(self._peaklist_edited)
        self.plot.scene().sigMouseMoved.connect(self._mouse_moved)
        hub.keymap_changed.connect(self._update_tooltips)
        self.vb.sigRangeChanged.connect(lambda *_: self.view_tab.show_ranges())
        self._update_tooltips()
        self._update_title()
        self._update_icon()

    def apply_plot_settings(self) -> None:
        """Draw the frame, ticks and padding as `plot_settings` says."""
        s, item = self.plot_settings, self.plot.getPlotItem()
        both = s.frame or s.ticks_all
        item.showAxes((True, both, both, True), showValues=(True, False, False, True))
        for side in ("top", "right"):
            ax = item.getAxis(side)
            ax.setStyle(tickLength=-5 if s.ticks_all else 0)
        item.layout.setContentsMargins(*(4 + s.padding,) * 4)

    # ------------------------------------------------------------------ name and icon

    @property
    def title(self) -> str:
        """The window's name: "Spectra N" unless renamed."""
        return self.name or f"Spectra {self.number}"

    def rename(self, name: str) -> None:
        """Call the window ``name``; an empty name goes back to "Spectra N"."""
        name = name.strip()
        if name == self.name:
            return
        old = self.title
        self.name = name
        self.timing.name = self.title
        log.info("%s renamed %s", old, self.title)
        self._update_title()

    def _update_title(self) -> None:
        names = ", ".join(e.dataset.name for e in self.entries)
        self.setWindowTitle(f"{self.title}: {names}" if names else self.title)
        self.view_tab.show_name()
        self.hub.windows_changed.emit()

    def _update_icon(self) -> None:
        """The icon in the colours of the window's spectra (positive contours), redrawn only
        when they change, for the main window's list (``list_icon``). The window itself keeps
        the program's icon (owner, 16 Dec 2026): desktops that group a program's windows
        (GNOME's dock and Alt+Tab) show one icon for them all, taken from the window that set
        it last, so an icon per window made it flip."""
        colors = tuple(e.settings.pos_color for e in self.entries)
        if colors != self._icon_colors:
            self._icon_colors = colors
            self.list_icon = icons.spectra_icon(colors)
            self.hub.windows_changed.emit()

    # ------------------------------------------------------------------ toolbar and keys

    def _make_toolbar(self) -> None:
        tb = self.toolbar = self.addToolBar("View")
        tb.setObjectName("view")
        self.actions_: dict[str, QtGui.QAction] = {}
        labels = {"mode": "Cursor", "zoom_in": "Zoom +", "zoom_out": "Zoom -", "full": "Full",
                  "expand": "Expand", "plane_prev": "Plane -", "plane_next": "Plane +",
                  "dataset_prev": "Dataset -", "dataset_next": "Dataset +",
                  "levels_down": "Levels -", "levels_up": "Levels +"}  # fmt: skip
        for name, text in labels.items():
            act = QtGui.QAction(text, self)
            act.triggered.connect(lambda checked=False, n=name: self.do(n))
            tb.addAction(act)
            self.actions_[name] = act
            if name == "mode":
                act.setCheckable(True)
                tb.addSeparator()
        self.plane_label = QtWidgets.QLabel()
        tb.addWidget(self.plane_label)
        self._update_plane_controls()

    def set_analysis_shown(self, on: bool) -> None:
        """Open or close the analysis flyout (`set_panel_shown`)."""
        self.set_panel_shown(self.analysis_dock, on)

    def set_settings_shown(self, on: bool) -> None:
        """Open or close the settings panel (`set_panel_shown`)."""
        self.set_panel_shown(self.settings_dock, on)

    def set_panel_shown(self, dock: QtWidgets.QDockWidget, on: bool) -> None:
        """Open or close a docked panel. It grows the window by its width (at the left or
        right) or height (at the top or bottom) when opened and shrinks it again when closed,
        so the spectrum keeps its size and shape (owner, 22 Dec 2026: the spectrum changed
        size on each open and close; its aspect ratio matters for figures). Where the screen
        has no room, the window moves left or up first, and back when the panel closes; a
        maximised window cannot grow, so there the spectrum gives way. A floating panel
        does not change the window."""
        if on == (not dock.isHidden()):
            return
        if dock.isFloating():
            dock.setVisible(on)
            return
        area = self.dockWidgetArea(dock)
        across = area in (QtCore.Qt.DockWidgetArea.LeftDockWidgetArea,
                          QtCore.Qt.DockWidgetArea.RightDockWidgetArea)  # fmt: skip
        orient = QtCore.Qt.Orientation.Horizontal if across else QtCore.Qt.Orientation.Vertical

        def extent(w: QtWidgets.QWidget) -> int:
            return w.width() if across else w.height()

        def corner() -> int:
            return self.frameGeometry().x() if across else self.frameGeometry().y()

        plot = extent(self.centralWidget())
        name = dock.objectName()
        before = corner()
        if on:
            # room first (the panel's size when closed, else what it asks for), so that the
            # panel gets it; then whatever the spectrum still lost
            hint = dock.sizeHint()
            size = self._panel_size.get(name) or (hint.width() if across else hint.height())
            self._grow(size, across)
            dock.show()
            self.resizeDocks([dock], [size], orient)
        else:
            self._panel_size[name] = extent(dock)
            dock.hide()
        self.layout().activate()
        self._grow(plot - extent(self.centralWidget()), across)
        if on:
            after = corner()
            self._panel_moved[name] = (before, after) if after != before else None
        else:
            # moved to open: back, if the window has not been moved since
            moved = self._panel_moved.pop(name, None)
            if moved and moved[1] == before:
                frame = self.frameGeometry()
                if across:
                    self.move(moved[0], frame.y())
                else:
                    self.move(frame.x(), moved[0])

    def _grow(self, d: int, across: bool) -> None:
        """Make the window ``d`` pixels wider (``across``) or taller (smaller when negative),
        moving it left or up when the screen's edge is in the way, as far as the screen
        allows."""
        if d == 0 or self.isMaximized() or self.isFullScreen():
            return
        frame = self.frameGeometry()
        x, y = frame.x(), frame.y()
        if d > 0:
            avail = self.available_geometry()
            if across:
                over = frame.right() + d - avail.right()
                if over > 0:
                    x = max(avail.left(), frame.x() - over)
                    d = min(d, avail.right() - frame.right() + frame.x() - x)
            else:
                over = frame.bottom() + d - avail.bottom()
                if over > 0:
                    y = max(avail.top(), frame.y() - over)
                    d = min(d, avail.bottom() - frame.bottom() + frame.y() - y)
        self.move(x, y)
        if across:
            self.resize(self.width() + d, self.height())
        else:
            self.resize(self.width(), self.height() + d)
        self.layout().activate()

    def available_geometry(self) -> QtCore.QRect:
        """The part of the window's screen it may use."""
        screen = self.screen() or QtGui.QGuiApplication.primaryScreen()
        return screen.availableGeometry()

    def _update_tooltips(self) -> None:
        for name, act in self.actions_.items():
            keys = ", ".join(self.hub.keymap.get(name, ()))
            act.setToolTip(f"{ACTIONS[name]} ({keys})" if keys else ACTIONS[name])
        if hasattr(self, "peaks_tab"):
            self.peaks_tab.show_tips()

    def handle_key(self, ev: QtGui.QKeyEvent) -> bool:
        if ev.key() == QtCore.Qt.Key.Key_Escape and self._queue:
            self.stop_contours()
            ev.accept()
            return True
        action = action_for(self.hub.keymap, key_text(ev), self._applies)
        if action is None:
            return False
        self.do(action)
        ev.accept()
        return True

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if not self.handle_key(ev):
            super().keyPressEvent(ev)

    def _applies(self, action: str) -> bool:
        return action not in PLANE_ACTIONS or self.has_planes

    def selected(self) -> list[Entry]:
        """The datasets ticked "selected" among those listed (`listed`): what the contour
        panel's buttons and the window's level and plane actions change."""
        chosen = [e for e in self.listed() if e.settings.selected]
        if self.entries and not chosen:
            self.statusBar().showMessage("no datasets selected (contour panel)", 3000)
        return chosen

    @property
    def has_planes(self) -> bool:
        return any(e.view is not None and e.view.plane_axis is not None for e in self.entries)

    def do(self, action: str) -> None:
        """Carry out a key-map action (a key or a toolbar button)."""
        pan = {"pan_left": (-1, 0), "pan_right": (1, 0), "pan_up": (0, -1), "pan_down": (0, 1)}
        planes = {"plane_next": 1, "plane_prev": -1, "plane_next_10": 10, "plane_prev_10": -10}
        steps = {"dataset_next": 1, "dataset_prev": -1, "dataset_next_10": 10,
                 "dataset_prev_10": -10}  # fmt: skip
        if action in pan:
            dx, dy = pan[action]
            self.cause = "pan"
            self.vb.move_view(dx * PAN_STEP * self.vb.width(), dy * PAN_STEP * self.vb.height())
        elif action in planes:
            self.step_planes(planes[action])
        elif action in steps:
            self.step_datasets(steps[action])
        elif action in ("zoom_in", "zoom_out"):
            s = 1 / ZOOM_STEP if action == "zoom_in" else ZOOM_STEP
            self.cause = "zoom"
            self.vb.scaleBy((s, s))
        elif action == "full":
            self.full()
        elif action == "expand":
            self.expand()
        elif action in ("levels_up", "levels_down"):
            chosen = self.selected()
            if action == "levels_down" and (why := self._too_many_below(chosen)):
                log.info("%s: %s", self.title, why)
                self.statusBar().showMessage(why, 6000)
                return
            for e in chosen:
                e.settings.step(1 if action == "levels_up" else -1)
            self.levels_changed(chosen)
            self.table.refresh()
        elif action == "mode":
            self.set_mode("select" if self.mode == "cursor" else "cursor")
        elif action == "pick_peak":
            at = self.mouse
            if at is None:
                x, y = self.crosshair("black")
                if x is None or y is None:
                    self.statusBar().showMessage("point at a peak, or place the black "
                                                 "crosshair", 4000)  # fmt: skip
                    return
                at = QtCore.QPointF(x, y)
            self.editor.pick_one(at.x(), at.y())
        elif action == "add_peak":
            x, y = self.crosshair("black")
            if x is None or y is None:
                self.statusBar().showMessage("place the black crosshair first", 4000)
                return
            self.editor.add_at(x, y)
        elif action == "delete_peaks":
            self.editor.delete_selected()
        elif action == "recentre_peaks":
            self.editor.recentre_selected()
        elif action == "fix_peaks":
            self.editor.fix_selected()
        elif action == "undo":
            what = self.hub.undo()
            self.statusBar().showMessage(f"undone: {what}" if what else "nothing to undo", 4000)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        act = self.actions_["mode"]
        act.setChecked(mode == "select")
        act.setText("Select" if mode == "select" else "Cursor")
        self.plot.setCursor(QtCore.Qt.CursorShape.CrossCursor if mode == "cursor"
                            else QtCore.Qt.CursorShape.ArrowCursor)  # fmt: skip

    # ------------------------------------------------------------------ datasets

    def add_dataset(self, dataset: Dataset) -> Entry:
        return self.add_datasets([dataset])[0]

    def add_datasets(self, datasets: list[Dataset]) -> list[Entry]:
        """Add ``datasets`` at the end, in order. A window given more than `LIST_ALL` at once,
        when it has none, shows `SHOW_AT_START` of them spaced on a log scale along the order
        (owner, 16 Dec 2026: hundreds of HDX spectra, usually viewed as a log-time sample);
        otherwise every one added is shown. A dataset not shown is not read (its axes are
        known): its levels are set when it is first drawn (`ContourSettings.pending`)."""
        if not datasets:
            return []
        shown = set(range(len(datasets)))
        if not self.entries and len(datasets) > LIST_ALL:
            shown = set(sample_indices(range(len(datasets)), SHOW_AT_START, "log"))
            msg = (f"{len(datasets)} datasets: {len(shown)} shown, spaced on a log scale along "
                   "the order; the others are listed with List all (Contours) or in the "
                   "series (Analysis)")  # fmt: skip
            log.info("%s: %s", self.title, msg)
            self.statusBar().showMessage(msg, 10000)
        if self.level_exponent is None:
            self.level_exponent = level_exponent(
                [d for i, d in enumerate(datasets) if i in shown])  # fmt: skip
        added = []
        for i, dataset in enumerate(datasets):
            if self.axes is None:
                self.axes = WindowAxes.for_dataset(dataset)
            elif dataset.ndim == 3 and self.axes.z is None:
                # the window's first 3D: planes through the axis left after x and y
                options = dataset_dims(dataset, self.axes)
                if options:
                    self.axes.add_z(dataset.axes[options[0][2]])
            if i in shown or dataset.noise_known:
                settings = ContourSettings.for_dataset(dataset, shown=i in shown)
            else:
                settings = ContourSettings(shown=False, pending=True)
            entry = Entry(dataset, DatasetView.for_axes(dataset, self.axes), settings)
            if entry.view is None:
                self._not_shown(entry)
            self.entries.append(entry)
            added.append(entry)
        self._recolor()
        self._update_axes()
        self.redraw_contours()
        self.table.rebuild()
        self.view_tab.rebuild()
        self._update_plane_controls()
        self.update_crosshairs()
        self._update_title()
        self.update_peaks()
        self.peaks_tab.rebuild()
        self.analysis.series_tab.follow_window()
        return added

    @property
    def large(self) -> bool:
        """Whether the window has more datasets than its tables list (`LIST_ALL`)."""
        return len(self.entries) > LIST_ALL

    def listed(self) -> list[Entry]:
        """The datasets the Contours and View tabs list, and what the panel's buttons and the
        window's level and plane actions can change: all of them, or in a `large` window only
        those shown (unless List all is ticked)."""
        if not self.large or self.list_all:
            return list(self.entries)
        return [e for e in self.entries if e.settings.shown]

    def shown_changed(self) -> None:
        """Datasets were shown or hidden from outside the Contours tab (the series): its rows
        follow in a large window."""
        if self.large and not self.list_all:
            self.table.rebuild()
            self.view_tab.rebuild()
            self._update_plane_controls()
        else:
            self.table.refresh()

    def set_list_all(self, on: bool) -> None:
        self.list_all = on
        self.table.rebuild()
        self.view_tab.rebuild()
        self._update_plane_controls()

    def _datasets_changed(self) -> None:
        """Everything that follows the window's datasets and their order."""
        self._update_axes()
        self.redraw_contours()  # the drawing order: later rows over earlier ones
        self.table.rebuild()
        self.view_tab.rebuild()
        self._update_plane_controls()
        self.update_crosshairs()
        self._update_title()
        self.update_peaks()
        self.peaks_tab.rebuild()
        self.analysis.series_tab.follow_window()

    @property
    def series(self):
        """The window's series (`nmrawr.series.Series`), None until one is started."""
        return self.analysis.series_tab.series

    def series_changed(self) -> None:
        """The series changed (started, edited, saved, ended): the flyout's title says so."""
        tab = self.analysis.series_tab
        s = tab.series
        self.analysis_dock.setWindowTitle(
            "Analysis" if s is None
            else f"Analysis: {s.name}" + (" *" if tab.is_modified() else ""))  # fmt: skip
        self.analysis_action.setText("Analysis")  # the toolbar button keeps its name

    def move_dataset(self, e: Entry, step: int) -> None:
        """Move ``e`` ``step`` rows down (negative: up) in the window's list. Later rows are
        drawn over earlier ones; each spectrum keeps its colours (the palette menu colours
        them again in the new order)."""
        i = self.entries.index(e)
        j = max(0, min(len(self.entries) - 1, i + step))
        if i == j:
            return
        self.entries.insert(j, self.entries.pop(i))
        log.info("%s: %s moved to row %d", self.title, e.dataset.name, j + 1)
        self._datasets_changed()

    def remove_dataset(self, e: Entry) -> None:
        """Take ``e``'s dataset out of the window (it stays open, for other windows). The
        others keep their colours; one left alone is black and red."""
        self._queue = [t for t in self._queue if t[0] is not e]
        for item in e.items.values():
            self.vb.removeItem(item)
        self.entries.remove(e)
        self._ready = {k: v for k, v in self._ready.items() if k[0] != id(e)}
        if len(self.entries) == 1:
            self._recolor()
        log.info("%s: %s removed", self.title, e.dataset.name)
        self._datasets_changed()

    def _not_shown(self, e: Entry) -> None:
        a = self.axes
        wanted = " x ".join(n for n in (a.x, a.y, a.z) if n)
        msg = f"{e.dataset.name} ({e.dataset.describe()}) has no axes matching {wanted}: not shown"
        log.warning("%s: %s", self.title, msg)
        self.statusBar().showMessage(msg, 6000)

    def set_axes(self, x: str, y: str, z: str | None = None) -> None:
        """Show ``x`` across, ``y`` up and planes through ``z`` (nuclei); each dataset follows
        by its own nuclei. A new z starts at the middle plane of the first 3D."""
        old = self.axes
        for e in self.entries:  # mapped again by nucleus
            e.dims = None
        self.axes = WindowAxes(x, y, None, None)
        if z is not None and old is not None and old.z == z:
            self.axes.z, self.axes.z_range = z, old.z_range
        elif z is not None:
            for e in self.entries:
                if e.dataset.ndim != 3:
                    continue
                names = [n for n in e.dataset.nuclei]
                if z in names and x in names and y in names:
                    self.axes.add_z(e.dataset.axes[names.index(z)])
                    break
        self._remap()
        self.local_crosshairs = {c: {} for c in CROSSHAIRS}
        self.cause = "plane"
        self._update_axes()
        self.redraw_contours()
        self.full()
        self.update_crosshairs()
        self._update_plane_controls()
        self.view_tab.rebuild()
        for e in self.peak_entries:  # mapped again by nucleus
            e.view.dims = None
        self.update_peaks()
        self.peaks_tab.rebuild()

    def set_linked(self, axis: str, on: bool) -> None:
        """Whether ``axis``'s crosshair position is shared with the other windows. An axis
        unlinked keeps where its crosshair was; one linked moves to the shared position (and
        follows it from then on)."""
        before = {c: self.crosshair(c) for c in CROSSHAIRS}
        was = {a: self.axes.linked(a) for a in ("x", "y")}
        self.axes.set_linked(axis, on)
        for a, i in (("x", 0), ("y", 1)):
            if was[a] and not self.axes.linked(a):
                for c in CROSSHAIRS:
                    if before[c][i] is not None:
                        self.local_crosshairs[c][a] = before[c][i]
        self.update_crosshairs()
        self.view_tab.show_links()

    def _remap(self) -> None:
        for e in self.entries:
            e.view = DatasetView.for_axes(e.dataset, self.axes, e.dims)
            if e.view is None:
                self._not_shown(e)

    def set_dims(self, e: Entry, dims: tuple[int, int, int | None]) -> None:
        """Which array axes of ``e``'s dataset go on x, y and z: any, chosen in the view tab
        (two of one nucleus, or a dimension labelled wrongly)."""
        e.dims = tuple(dims)
        e.view = DatasetView.for_axes(e.dataset, self.axes, e.dims)
        self.cause = "plane"
        self._update_axes()
        self.redraw_contours([e])
        self._update_plane_controls()
        self.update_crosshairs()
        self.update_peaks()

    def set_z_range(self, low: float, high: float) -> None:
        """Show the planes with shifts in [low, high] ppm (one plane: the plane view; more: a
        stack), in every 3D of the window."""
        if self.axes is None or self.axes.z is None:
            return
        self.axes.set_z_range(low, high)
        changed = []
        for e in self.entries:
            if e.view is not None and e.view.plane_axis is not None:
                before = e.view.planes
                e.view.set_z(e.dataset, *self.axes.z_range)
                if e.view.planes != before:
                    changed.append(e)
        if changed:
            self.cause = "plane"
            self.redraw_contours(changed)
            self._warn_big_stack()
        self._update_plane_controls()
        self.view_tab.show_ranges()
        self.update_peaks()

    def view_ranges(self) -> dict:
        """The shown x and y ranges with their nuclei, {"x": (nucleus, (low, high)), "y": ...}
        (ppm, low first), and the window's title as "from"."""
        (x0, x1), (y0, y1) = self.vb.viewRange()
        return {"x": (self.axes.x, (min(x0, x1), max(x0, x1))),
                "y": (self.axes.y, (min(y0, y1), max(y0, y1))), "from": self.title}  # fmt: skip

    def apply_view(self, view: dict) -> list[str]:
        """Show the ranges of ``view`` (`view_ranges` of a window) on the axes of the same
        nucleus, whichever way round they are here (a 1H range on y here when it was on x
        there); an axis whose nucleus ``view`` lacks keeps its range. The nuclei set."""
        if self.axes is None:
            return []
        given = [view[a] for a in ("x", "y")]
        rng, done = {}, []
        # an axis of the same name first, so that two of one nucleus (a COSY) stay the same way
        for axis in ("x", "y"):
            nuc = self.axes.nucleus(axis)
            source = {"x": 0, "y": 1}[axis]
            order = (source, 1 - source)
            for i in order:
                if given[i] is not None and given[i][0] == nuc:
                    rng[f"{axis}Range"] = given[i][1]
                    done.append(nuc)
                    given[i] = None
                    break
        if rng:
            self.cause = "zoom"
            self.vb.setRange(**rng, padding=0)
        return done

    def paste_view(self, view: dict | None = None) -> None:
        """`apply_view` of ``view`` (default: the one copied, `Hub.copied_view`), saying in
        the status bar what was set."""
        view = view or self.hub.copied_view
        if view is None:
            self.statusBar().showMessage("no view copied (View tab: Copy view)", 5000)
            return
        done = self.apply_view(view)
        if done:
            msg = f"view of {view['from']}: {', '.join(done)}"
        else:
            msg = f"view of {view['from']}: no nucleus in common ({view['x'][0]}, {view['y'][0]})"
        self.statusBar().showMessage(msg, 5000)

    def copy_view(self) -> None:
        """Keep this window's x and y ranges for `paste_view` in any window."""
        self.hub.copied_view = self.view_ranges()
        x, y = self.hub.copied_view["x"], self.hub.copied_view["y"]
        self.statusBar().showMessage(
            f"view copied: {x[0]} {x[1][0]:.2f}-{x[1][1]:.2f}, {y[0]} {y[1][0]:.2f}-{y[1][1]:.2f} "
            f"ppm", 5000)  # fmt: skip
        for w in self.hub.windows:
            w.view_tab.show_paste()

    def _warn_big_stack(self) -> None:
        n = self.n_vertices
        if n > STACK_WARN_VERTICES:
            msg = (f"{n:,} contour vertices in this stack: redrawing may be slow (fewer planes "
                   f"or a higher level helps)")  # fmt: skip
            log.warning("%s: %s", self.title, msg)
            self.statusBar().showMessage(msg, 8000)

    def first_3d(self) -> Entry | None:
        """The 3D whose planes the window steps by: the first selected, else the first."""
        threes = [e for e in self.entries if e.view is not None and e.view.plane_axis is not None]
        return next((e for e in threes if e.settings.selected), threes[0] if threes else None)

    def _recolor(self) -> None:
        """One dataset: positive black, negative red. An overlay: the window's palette in list
        order, negatives a paler tint of each; with a series, its points left out of the track
        grey."""
        if len(self.entries) == 1:
            s = self.entries[0].settings
            s.pos_color, s.neg_color = SINGLE_COLORS
            return
        if self.series is not None:
            self.analysis.series_tab.colour(redraw=False)
            return
        for e, c in zip(self.entries, palette_colors(self.palette, len(self.entries)),
                        strict=True):  # fmt: skip
            e.settings.pos_color = c
            e.settings.neg_color = _tint(c)

    def set_palette(self, name: str) -> None:
        """Colour the window's spectra from the palette ``name`` (`nmrawr.plots.PALETTES`),
        replacing colours set by hand."""
        if name not in PALETTES:
            raise ValueError(f"palette {name!r}: one of {sorted(PALETTES)}")
        self.palette = name
        self._recolor()
        self.redraw_contours()
        self.table.refresh()

    def _update_axes(self) -> None:
        self._update_limits()
        if not self.entries:
            return
        shown = next((e for e in self.entries if e.view is not None), None)
        repeated = self.axes.x == self.axes.y
        for side, axis in (("bottom", "x"), ("left", "y")):
            nucleus = self.axes.nucleus(axis)
            title = _NUCLEI.get(nucleus, nucleus)
            if repeated and shown is not None:  # which 1H: its label, else its dimension
                dim = shown.view.x if axis == "x" else shown.view.y
                label = shown.dataset.axes[dim].label
                plain = label.strip().lstrip("0123456789").upper() in ("H", "C", "N", "F", "P")
                n = dim_number(shown.dataset.ndim, dim)
                title += f" (dim {n})" if plain else f" ({label})"
            self.plot.setLabel(side, f"{title}, ppm")

    def redraw_contours(self, entries: list[Entry] | None = None) -> None:
        """Bring the drawn contours up to date with each dataset's view and settings. Planes
        whose lines are cached are drawn at once; the others are computed for up to
        `INLINE_MS` here and then a slice at a time between window events, drawn as they
        come, with progress and Stop in the status bar. A newer request for a dataset replaces
        its pending work."""
        self._update_icon()
        self._settled = False
        for z, e in enumerate(self.entries):
            if entries is not None and e not in entries:
                continue
            self._queue = [t for t in self._queue if t[0] is not e]
            signs = self._signs(e)
            for sign in (1, -1):
                item = e.items.get(sign)
                if sign not in signs:
                    if item is not None:
                        item.hide()
                    continue
                if item is None:
                    item = e.items[sign] = ContourItem(e.settings.pos_color)
                    self.vb.addItem(item, ignoreBounds=True)
                item.setZValue(z)
                item.set_pen(e.settings.pos_color if sign > 0 else e.settings.neg_color,
                             e.settings.width, dashed=False)  # fmt: skip
            if not signs:
                continue
            levels = e.settings.levels(e.dataset)
            for plane in e.view.plane_list():
                missing = False
                for sign in signs:
                    k = self._ready_key(e, plane, sign, levels)
                    if k in self._ready:
                        continue
                    found = self.hub.cache.cached_level_lines(
                        (id(e.dataset), e.view.key(plane), sign), levels)  # fmt: skip
                    if found is None:
                        missing = True
                    else:
                        self._ready[k] = found
                if missing:
                    self._queue.append((e, plane))
            self._assemble(e)
        if self._queue:
            self._computed = {}  # the status bar's "contours" is about this request
            self._computed_new = False
            self._from_levels = self.cause == "levels"
            # what would take longer than INLINE_MS (by the recent time per plane) goes to the
            # background from the start, so that input (the next wheel step, Stop) is read
            budget = INLINE_MS
            if self._ms_per_plane is not None:
                calls = sum(len(self._signs(e)) for e, _ in self._queue)
                if calls * self._ms_per_plane > INLINE_MS:
                    budget = 0
            if not self._job.isActive():
                self._done, self._total = 0, len(self._queue)
                self._work(budget)
            else:  # a newer request: the count starts again for it
                self._done, self._total = 0, len(self._queue)
                self._show_progress()
        if self._settled:  # levels set for datasets drawn for the first time
            self.table.refresh()
        self.update_readout()

    def _signs(self, e: Entry) -> list[int]:
        if e.view is None or not e.settings.shown or e.dataset.error:
            return []
        if e.settings.pending and not self._settle(e):
            return []
        return [s for s, on in ((1, e.settings.positive), (-1, e.settings.negative)) if on]

    def _settle(self, e: Entry) -> bool:
        """Set the levels of a dataset added hidden, now that it is drawn (reading it)."""
        try:
            e.settings.settle(e.dataset)
        except UnreadableDataset as exc:
            self.statusBar().showMessage(f"cannot be read: {exc}", 10000)
            return False
        self._settled = True
        return True

    @staticmethod
    def _ready_key(e: Entry, plane: int, sign: int, levels: np.ndarray) -> tuple:
        return (id(e), e.view.key(plane), sign, tuple(level_key(v) for v in levels))

    def _assemble(self, e: Entry) -> None:
        """Draw what is ready of ``e``'s planes (all of them, or a part while computing)."""
        levels = e.settings.levels(e.dataset)
        lk = tuple(level_key(v) for v in levels)
        for sign in self._signs(e):
            key = (id(e.dataset), e.view.key(), e.view.planes, sign, lk)
            item = e.items[sign]
            if item.key == key:
                item.show()
                continue
            parts, complete = {}, True
            for p in e.view.plane_list():
                found = self._ready.get(self._ready_key(e, p, sign, levels))
                if found is None:
                    complete = False
                    continue
                pk = e.view.key(p)
                parts.update(((pk, lv), lines) for lv, lines in zip(lk, found, strict=True))
            item.set_parts(parts, key if complete else None)
            item.show()

    def _work(self, budget_ms: float) -> None:
        """Compute queued planes for up to ``budget_ms``, then draw and go on later."""
        if not self._queue:  # a slice left over from work already finished
            return
        t0 = time.perf_counter()
        touched = self._touched
        computed = 0
        while self._queue and (computed == 0 or (time.perf_counter() - t0) * 1000 < budget_ms):
            computed += 1  # at least one plane per slice, so the work always moves on
            e, plane = self._queue.pop(0)
            if e not in self.entries or e.view is None:
                continue
            levels = e.settings.levels(e.dataset)
            for sign in self._signs(e):
                k = self._ready_key(e, plane, sign, levels)
                if k not in self._ready:
                    try:
                        self._ready[k] = self._plane_lines(e, levels, sign, plane)
                    except UnreadableDataset as exc:  # the file went since it was opened
                        self.statusBar().showMessage(f"cannot be read: {exc}", 10000)
                        break
            self._done += 1
            if e not in touched:
                touched.append(e)
        over = self._ready_vertices() > MAX_DRAWN_VERTICES
        # a level change past the limit goes back even when its last plane took it there
        if over and self._from_levels and self._levels_back():
            return
        if over and self._queue:
            n = self._ready_vertices()
            self.stop_contours(
                f"contours stopped at {self._done} of {self._total} planes: {n:,} vertices "
                f"(limit {MAX_DRAWN_VERTICES:,}); raise the level or narrow the z "
                f"range")  # fmt: skip
            return
        now = time.perf_counter()
        if not self._queue or now >= self._show_after:
            self.cause = "drawing"  # partial results (not "contours", the computing time)
            self._assemble_touched()
            took = time.perf_counter() - now
            self._show_after = time.perf_counter() + max(SHOW_EVERY_MS / 1000, 4 * took)
        if self._queue:
            self._show_progress()
            self._job.start()
        else:
            self._finish()
            if not self._levels_timer.isActive():  # else the settings are ahead of the drawing
                self._complete_levels = {id(e): e.settings.level for e in self.entries}

    def _assemble_touched(self) -> None:
        """Draw the datasets with planes computed since they were last drawn."""
        touched, self._touched = self._touched, []
        for e in touched:
            if e in self.entries and e.view is not None:
                self._assemble(e)

    def _ready_vertices(self) -> int:
        """Vertices of the lines computed for what is to be shown now."""
        n = 0
        for e in self.entries:
            if e.view is None:
                continue
            levels = e.settings.levels(e.dataset)
            for p in e.view.plane_list():
                for sign in self._signs(e):
                    found = self._ready.get(self._ready_key(e, p, sign, levels))
                    if found is not None:
                        n += sum(lines.n_vertices for lines in found)
        return n

    def _levels_back(self) -> bool:
        """A level change ran into `MAX_DRAWN_VERTICES`: the levels go back to the last complete
        drawing (cached: drawn at once) instead of leaving part of a stack. False when there is
        none to go back to."""
        back = [(e, self._complete_levels[id(e)]) for e in self.entries
                if id(e) in self._complete_levels
                and e.settings.level != self._complete_levels[id(e)]]  # fmt: skip
        if not back:
            return False
        e0, lv = back[0]
        msg = (f"contours past the limit ({MAX_DRAWN_VERTICES:,} points) at "
               f"{e0.settings.level / e0.dataset.noise:.2f} x noise: levels back to "
               f"{lv / e0.dataset.noise:.2f} x noise")  # fmt: skip
        self._queue.clear()
        self._job.stop()
        for e, level in back:
            e.settings.level = level
        self.cause = "levels"
        self.redraw_contours([e for e, _ in back])
        self.table.refresh()
        log.info("%s: %s", self.title, msg)
        self.statusBar().showMessage(msg, 8000)
        return True

    def _show_progress(self) -> None:
        self.progress.setRange(0, max(1, self._total))
        self.progress.setValue(self._done)
        self.progress.show()
        self.stop_button.show()

    def _finish(self) -> None:
        self.progress.hide()
        self.stop_button.hide()
        # keep only what is shown now
        wanted = {self._ready_key(e, p, s, e.settings.levels(e.dataset))
                  for e in self.entries if e.view is not None
                  for p in e.view.plane_list() for s in self._signs(e)}  # fmt: skip
        self._ready = {k: v for k, v in self._ready.items() if k in wanted}

    def stop_contours(self, message: str | None = None) -> None:
        """Stop computing contours; what is drawn stays."""
        if not self._queue and message is None:
            return
        message = message or f"contours stopped: {self._done} of {self._total} planes drawn"
        self._queue.clear()
        self._job.stop()
        for e in self.entries:
            if e.view is not None:
                self._assemble(e)
        self._touched = []
        self._finish()
        log.info("%s: %s", self.title, message)
        self.statusBar().showMessage(message, 10000)

    def _too_many_below(self, chosen: list[Entry]) -> str:
        """Why ``chosen`` should not go one level step down: the contours drawn then would pass
        `MAX_DRAWN_VERTICES` (estimated from those drawn now, `estimate_vertices`); "" when
        they would not, or nothing is drawn to estimate from. A typed level is not held back
        (drawing then stops at the limit)."""
        total = now = 0.0
        for e in self.entries:
            if e.view is None:
                continue
            for sign in self._signs(e):
                item = e.items.get(sign)
                if item is None:
                    continue
                now += item.n_vertices
                if e not in chosen:
                    total += item.n_vertices
                    continue
                levels = e.settings.levels(e.dataset) / e.settings.climb
                scale = len(e.view.plane_list()) / max(1, item.planes_drawn)
                total += estimate_vertices(item.level_vertices, levels) * scale
        # a margin: the estimate runs a little low near the noise (on the nAD + ABD1 CBCANH,
        # within 7% a step) and is rougher for several steps from a part-drawn stack
        if 1.1 * total <= MAX_DRAWN_VERTICES or total <= now:
            return ""
        return (f"levels not lowered: about {total:,.0f} contour points (limit "
                f"{MAX_DRAWN_VERTICES:,}); show fewer planes or datasets, or type a level")

    def levels_changed(self, entries: list[Entry]) -> None:
        """Redraw ``entries`` for their new contour settings once the input waiting has been
        read (`LEVELS_WAIT_MS`): as fast as drawing keeps up, every step is drawn (a 2D overlay
        at usual levels); when a redraw takes longer than the steps come, those that came
        meanwhile are drawn together, at the last level."""
        for e in entries:
            if e not in self._levels_pending:
                self._levels_pending.append(e)
        if not self._levels_timer.isActive():
            self._levels_timer.start()

    def _redraw_levels(self) -> None:
        pending, self._levels_pending = self._levels_pending, []
        pending = [e for e in pending if e in self.entries]
        if pending:
            self.cause = "levels"
            self.redraw_contours(pending)

    def finish_contours(self) -> None:
        """Compute everything pending now (for the bench and tests)."""
        if self._levels_timer.isActive():
            self._levels_timer.stop()
            self._redraw_levels()
        while self._queue:
            self._work(1e9)
        self._job.stop()

    @property
    def drawing(self) -> bool:
        """Whether contour work is pending (a level change not drawn yet included)."""
        return bool(self._queue) or self._levels_timer.isActive()

    def _plane_lines(self, e: Entry, levels: np.ndarray, sign: int, plane: int) -> list[Lines]:
        """One plane's lines at each of ``levels``: from the cache, computing only the levels it
        does not hold."""

        def compute(missing: np.ndarray) -> list[Lines]:
            xa, ya = e.view.x_axis(e.dataset), e.view.y_axis(e.dataset)
            z = e.view.plane_data(e.dataset, plane)
            out = contour_lines_by_level(sign * z, missing, (float(xa.ppm(0)), -xa.ppm_per_point),
                                         (float(ya.ppm(0)), -ya.ppm_per_point))  # fmt: skip
            ms = sum(p.seconds for p in out) * 1000
            n = sum(p.n_vertices for p in out)
            self.timing.record("contours", ms, n)
            self._ms_per_plane = ms if self._ms_per_plane is None \
                else 0.7 * self._ms_per_plane + 0.3 * ms  # fmt: skip
            key = (id(e), plane)
            self._computed[key] = self._computed.get(key, 0.0) + ms
            self._computed_new = True
            log.debug("%s: contours %s, %.1f ms, %d levels, %d vertices", self.title,
                      e.dataset.name, ms, len(missing), n)  # fmt: skip
            return out

        if not len(levels):
            return []
        return self.hub.cache.level_lines((id(e.dataset), e.view.key(plane), sign), levels,
                                          compute)  # fmt: skip

    @property
    def n_vertices(self) -> int:
        return sum(i.n_vertices for e in self.entries for i in e.items.values() if i.isVisible())

    # ------------------------------------------------------------------ view

    def limits(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """(x, y) ranges covering every dataset shown."""
        if not self.entries:
            return None
        xs, ys = [], []
        for e in self.entries:
            if e.view is not None:
                xs.extend(e.view.x_axis(e.dataset).limits)
                ys.extend(e.view.y_axis(e.dataset).limits)
        if not xs:
            return None
        return (min(xs), max(xs)), (min(ys), max(ys))

    def _update_limits(self) -> None:
        """Zooming out and panning stop at the spectral widths of the window's datasets and
        the peaks of the lists shown, where they are drawn (owner, 16 Dec 2026: no space beyond
        them; a list wider than the spectra can be seen whole)."""
        lim = self.limits()
        xs = [lim[0]] if lim is not None else []
        ys = [lim[1]] if lim is not None else []
        for e in self.peak_entries:
            if e.view.shown and e.dims is not None and e.pos:
                ok = np.isfinite(e.pos[0]) & np.isfinite(e.pos[1])
                xs.append(e.pos[0][ok])
                ys.append(e.pos[1][ok])
        x, y = np.concatenate([np.ravel(v) for v in xs] or [np.zeros(0)]), \
            np.concatenate([np.ravel(v) for v in ys] or [np.zeros(0)])  # fmt: skip
        new = None if not x.size else (float(x.min()), float(x.max()), float(y.min()),
                                       float(y.max()))  # fmt: skip
        if new == getattr(self, "_limits", "unset"):
            return
        self._limits = new
        if new is None:
            self.vb.setLimits(xMin=None, xMax=None, yMin=None, yMax=None, maxXRange=None,
                              maxYRange=None)  # fmt: skip
            return
        x0, x1, y0, y1 = new
        self.vb.setLimits(xMin=x0, xMax=x1, yMin=y0, yMax=y1, maxXRange=x1 - x0,
                          maxYRange=y1 - y0)  # fmt: skip

    def fold_axes(self) -> tuple:
        """The spectrum axes peaks are aliased into (`PeakListView.alias`): x and y of the
        first dataset shown, z of the 3D the window steps by; None where there is none."""
        shown = [e for e in self.entries if e.view is not None]
        e = next((e for e in shown if e.settings.shown), shown[0] if shown else None)
        if e is None:
            return None, None, None
        t = self.first_3d()
        z = t.view.plane_axis_obj(t.dataset) if t is not None else None
        return e.view.x_axis(e.dataset), e.view.y_axis(e.dataset), z

    def drawn_positions(self, e: PeakEntry) -> tuple[list, list]:
        """Where the peaks of ``e`` are drawn now, and their folds (`shown_positions`),
        computed afresh (the list may have changed since it was drawn)."""
        return shown_positions(e.peaklist, e.dims, self.fold_axes(), e.view.alias)

    def z_limits(self) -> tuple[float, float] | None:
        """The z range covering every 3D shown."""
        zs = [v for e in self.entries if e.view is not None and e.view.plane_axis is not None
              for v in e.view.plane_axis_obj(e.dataset).limits]  # fmt: skip
        return (min(zs), max(zs)) if zs else None

    def full(self) -> None:
        lim = self.limits()
        if lim is not None:
            self.cause = "full"
            self.vb.setRange(xRange=lim[0], yRange=lim[1], padding=0)

    def expand(self) -> None:
        """Zoom to the box between the black and red crosshairs."""
        pts = [self.crosshair(c) for c in CROSSHAIRS]
        if any(v is None for p in pts for v in p):
            self.statusBar().showMessage("place both crosshairs first", 3000)
            return
        (x0, y0), (x1, y1) = pts
        if x0 == x1 or y0 == y1:
            return
        self.cause = "zoom"
        self.vb.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)

    def nuclei(self) -> tuple[str | None, str | None]:
        if self.axes is None:
            return None, None
        return self.axes.x, self.axes.y

    def step_planes(self, n: int) -> None:
        """Move the window's z range ``n`` planes (of `first_3d`), keeping its width: every 3D
        follows, by ppm."""
        ref = self.first_3d()
        if ref is None:
            return
        if self.axes.step_z(ref.view.plane_axis_obj(ref.dataset), n):
            self.set_z_range(*self.axes.z_range)

    def step_datasets(self, n: int) -> None:
        """Show `step_count` datasets, ``n`` rows on (negative: back) from the first the last
        step showed, and the pinned datasets (`ContourSettings.pinned`, references) with them;
        nothing else. When the datasets shown were changed since (by hand, a sample), from the
        first shown that is not pinned. The series follows the window's order, so this steps
        through its points; stops at either end."""
        if len(self.entries) < 2:
            return
        k = max(1, min(self.step_count, len(self.entries)))
        pinned = {id(x) for x in self.entries if x.settings.pinned}
        shown = [x for x in self.entries if x.settings.shown]
        drawn = [x for x in shown if id(x) not in pinned]
        if self._stepped and self._stepped[0] in self.entries and drawn == self._stepped[1]:
            e = self._stepped[0]
        else:
            e = (drawn or shown or self.entries)[0]
        at = max(0, min(len(self.entries) - k, self.entries.index(e) + n))
        block = {i for i, x in enumerate(self.entries) if at <= i < at + k or id(x) in pinned}
        self._stepped = (self.entries[at],
                         [x for x in self.entries[at:at + k] if id(x) not in pinned])
        if shown == [x for i, x in enumerate(self.entries) if i in block]:
            end = "first" if n < 0 else "last"
            self.statusBar().showMessage(f"at the {end} dataset", 3000)
            return
        self.analysis.series_tab.set_shown(
            {id(x): i in block for i, x in enumerate(self.entries)})
        self.analysis.series_tab.stepped(at, k)
        first = self.entries[at].dataset.name
        rows = f"{at + 1}" if k == 1 else f"{at + 1}-{at + k}"
        text = f"{'dataset' if k == 1 else 'datasets'} {rows} of {len(self.entries)}: {first}"
        point = self.analysis.series_tab.point_text(self.entries[at])
        self.statusBar().showMessage(text + (f" ({point})" if point else ""), 10000)

    def set_pinned(self, entries: list[Entry], on: bool) -> None:
        """Pin ``entries`` (drawn at every step, as references; shown now) or unpin them."""
        for e in entries:
            e.settings.pinned = on
        if on:
            self.analysis.series_tab.set_shown({id(e): True for e in entries})
        else:
            self.table.refresh()
            self.analysis.series_tab.model.layoutChanged.emit()
        names = ", ".join(e.dataset.name for e in entries)
        self.statusBar().showMessage(f"{'pinned' if on else 'unpinned'}: {names}", 4000)

    def _update_plane_controls(self) -> None:
        for name in ("dataset_prev", "dataset_next"):
            self.actions_[name].setVisible(len(self.entries) > 1)
        ref = self.first_3d() if self.axes is not None else None
        for name in ("plane_prev", "plane_next"):
            self.actions_[name].setVisible(ref is not None)
        if ref is None:
            self.plane_label.setText("")
            return
        ax = ref.view.plane_axis_obj(ref.dataset)
        a, b = ref.view.planes
        low, high = ref.view.z_ppm(ref.dataset)
        if a == b:
            text = f"{self.axes.z} {low:.2f} ppm ({a + 1}/{ax.size})"
        else:
            text = f"{self.axes.z} {low:.2f}-{high:.2f} ppm (planes {a + 1}-{b + 1} of {ax.size})"
        self.plane_label.setText(f"  {text}  ")

    # ------------------------------------------------------------------ crosshairs

    def crosshair(self, color: str) -> tuple[float | None, float | None]:
        """The crosshair's (x, y) in this window: a linked axis from the position shared by
        nucleus, an unlinked one from the window's own."""
        if self.axes is None:
            return None, None
        ch = self.hub.workspace.crosshairs
        return tuple(ch.get(color, self.axes.nucleus(a)) if self.axes.linked(a)
                     else self.local_crosshairs[color].get(a) for a in ("x", "y"))  # fmt: skip

    def place_crosshair(self, color: str, pos: QtCore.QPointF) -> None:
        if self.axes is None:
            return
        shared = {}
        for axis, v in (("x", pos.x()), ("y", pos.y())):
            if self.axes.linked(axis):
                shared[self.axes.nucleus(axis)] = v
            else:
                self.local_crosshairs[color][axis] = v
        if shared:
            self.hub.place_crosshair(color, shared)  # every window follows, this one too
        else:
            self.update_crosshairs()

    def update_crosshairs(self) -> None:
        for c, (v, h) in self.lines.items():
            for line, p in zip((v, h), self.crosshair(c), strict=True):
                if p is None:
                    line.hide()
                else:
                    line.setValue(p)
                    line.show()
        self.update_readout()

    def set_crosshair(self, color: str, axis: str, value: float) -> None:
        """Put the ``color`` crosshair at ``value`` ppm on ``axis`` ("x", "y"), as typed in the
        status bar: shared with the other windows when the axis is linked. The view moves to
        it (keeping the zoom) when it is outside."""
        if self.axes is None:
            return
        if self.axes.linked(axis):
            self.hub.place_crosshair(color, {self.axes.nucleus(axis): value})
        else:
            self.local_crosshairs[color][axis] = value
            self.update_crosshairs()
        i = 0 if axis == "x" else 1
        lo, hi = sorted(self.vb.viewRange()[i])
        if not lo <= value <= hi:
            half = (hi - lo) / 2
            self.cause = "pan"
            rng = {"xRange" if axis == "x" else "yRange": (value - half, value + half)}
            self.vb.setRange(**rng, padding=0)

    def update_readout(self) -> None:
        """The crosshair fields: positions, Δ in Hz and the intensities, in the first dataset
        shown."""
        positions = {c: self.crosshair(c) for c in CROSSHAIRS}
        shown = [e for e in self.entries if e.settings.shown and e.view is not None]
        if not shown:
            self.readout.show_state(positions, None)
            return
        e = shown[0]
        values = {}
        for c, (x, y) in positions.items():
            if x is not None and y is not None:
                try:
                    values[c] = e.view.value_at(e.dataset, x, y)
                except UnreadableDataset:
                    values[c] = float("nan")
        axes = (e.view.x_axis(e.dataset), e.view.y_axis(e.dataset))
        self.readout.show_state(positions, axes, values, e.dataset.name)

    # ------------------------------------------------------------------ peak lists

    def add_peaklist(self, pl: PeakList, view: PeakListView | None = None) -> PeakEntry:
        """Show ``pl`` in this window (again: its entry as it is). A new list takes the next
        of `LIST_COLORS`; in an overlay, the colour of the dataset of the same name (a list per
        spectrum of a series)."""
        for e in self.peak_entries:
            if e.peaklist is pl:
                return e
        if view is None:
            same = next((e for e in self.entries if e.dataset.name == pl.name), None) \
                if len(self.entries) > 1 else None  # fmt: skip
            used = {e.view.color for e in self.peak_entries}
            free = [c for c in LIST_COLORS if c not in used] or list(LIST_COLORS)
            view = PeakListView(color=same.settings.pos_color if same else free[0])
        if self.axes is None and pl.ndim >= 2:  # a window with no dataset yet
            self.axes = WindowAxes(pl.nuclei[0] or pl.dims[0].name,
                                   pl.nuclei[1] or pl.dims[1].name)  # fmt: skip
        item = PeakItem()
        item.setZValue(500)  # above the contours, under the crosshairs
        self.vb.addItem(item, ignoreBounds=True)
        e = PeakEntry(pl, view, item)
        self.peak_entries.append(e)
        self.update_peaks([e])
        if e.dims is None:
            a = self.axes
            msg = (f"{pl.name} ({pl.describe()}) has no dimensions matching "
                   f"{' x '.join(n for n in (a.x, a.y, a.z) if n)}: choose them in the Peaks tab")
            log.warning("%s: %s", self.title, msg)
            self.statusBar().showMessage(msg, 6000)
        self.peaks_tab.rebuild()
        return e

    def remove_peaklist(self, pl: PeakList) -> None:
        for e in [e for e in self.peak_entries if e.peaklist is pl]:
            self.vb.removeItem(e.item)
            self.peak_entries.remove(e)
        if self.editor.target is pl:
            self.editor.target = None
        self.peaks_tab.rebuild()

    def set_peak_dims(self, e: PeakEntry, dims: tuple[int, int, int | None]) -> None:
        """Which of the list's dimensions go on x, y and z (any; chosen in the Peaks tab)."""
        e.view.dims = tuple(dims)
        self.update_peaks([e])
        self.peaks_tab.rebuild()

    def _planes_shown(self) -> tuple[tuple[float, float] | None, float]:
        """The shifts of the first and last plane shown and the plane spacing (ppm), of the 3D
        the window steps by: a peak is on the planes shown when its shift is within half a
        spacing of them, and the lists' off-plane reach counts in spacings."""
        ref = self.first_3d()
        if ref is None:
            return (self.axes.z_range if self.axes is not None else None), 0.0
        return ref.view.z_ppm(ref.dataset), abs(ref.view.plane_axis_obj(ref.dataset).ppm_per_point)

    def preview_move(self, dx: float, dy: float) -> None:
        """Draw the selected peaks moved by (``dx``, ``dy``) ppm while they are dragged."""
        for e in self.peak_entries:
            chosen = self.hub.selection.get(e.peaklist.name, set())
            mask = np.isin(e.numbers, list(chosen)) if chosen else None
            e.item.set_offset(mask, dx, dy)

    def _peaklist_edited(self, pl: PeakList) -> None:
        entries = [e for e in self.peak_entries if e.peaklist is pl]
        if entries:
            self.update_peaks(entries)

    def _mouse_moved(self, scene_pos) -> None:
        inside = self.vb.sceneBoundingRect().contains(scene_pos)
        self.mouse = self.vb.mapSceneToView(scene_pos) if inside else None

    def update_peaks(self, entries: list[PeakEntry] | None = None) -> None:
        """Bring the drawn peaks up to date with the window's axes, planes, the lists' display
        settings and the selection."""
        if not hasattr(self, "peaks_tab"):
            return
        z_range, spacing = self._planes_shown()
        axes = self.fold_axes()
        for e in self.peak_entries:
            if entries is not None and e not in entries:
                continue
            pl, v = e.peaklist, e.view
            e.dims = resolve_dims(pl, self.axes, v.dims) if self.axes is not None else None
            groups = v.groups
            e.item.set_style([v.group_color(g) for g in groups], v.mark, v.size, v.label_size)
            if e.dims is None:
                e.item.set_peaks([], [], [], [], [], [], [])
                e.item.hide()
                e.n_shown, e.counts, e.numbers = 0, {}, np.zeros(0, int)
                e.pos, e.folds = [], []
                continue
            e.pos, e.folds = shown_positions(pl, e.dims, axes, v.alias)
            xs, ys, zs = e.pos
            shown, on = plane_classes(pl, e.dims, z_range, spacing, v.planes, zs=zs)
            group = peak_groups(pl, v.color_by, on)
            e.counts = {g: int(np.count_nonzero(shown & (group == k)))
                        for k, g in enumerate(groups)}  # fmt: skip
            visible = np.array([v.group_shown(g) for g in groups], bool)
            idx = np.flatnonzero(shown & visible[group])
            e.numbers = pl.peaks["peak"].to_numpy()[idx]
            e.n_shown = len(idx)
            text = peak_text(pl, v.labels, e.dims)
            folds = fold_text(e.folds) if v.alias else []
            if text and folds:  # the folds after the label, e.g. "85.NE (+1)"
                text = [f"{t} ({f})" if f else t for t, f in zip(text, folds, strict=True)]
            folded = np.array([bool(f) for f in folds], bool)[idx] if folds else None
            selected = np.isin(e.numbers, list(self.hub.selection.get(pl.name, ())))
            # off-plane peaks, when not grouped by planes: a paler tint of their group's colour
            tinted = ~on[idx] if v.color_by != "planes" else None
            x, y, _ = e.dims
            e.item.set_peaks(xs[idx], ys[idx], pl.box(x)[idx], pl.box(y)[idx],
                             [text[i] for i in idx] if text else [], selected, group[idx],
                             tinted, folded, pl.peaks["fixed"].to_numpy(bool)[idx])  # fmt: skip
            e.item.setVisible(v.shown)
        self._update_limits()
        self.peaks_tab.refresh()

    def centre_on(self, pl: PeakList, number: int) -> bool:
        """Centre the view on peak ``number`` of ``pl`` (keeping the zoom) and, when the list
        has a dimension on z, move the planes there (keeping a stack's width). False when the
        window does not show the list or the peak."""
        e = next((e for e in self.peak_entries if e.peaklist is pl), None)
        if e is None or e.dims is None:
            return False
        rows = np.flatnonzero(pl.peaks["peak"].to_numpy() == number)
        if not len(rows):
            return False
        r = int(rows[0])
        x, y, z = e.dims
        pos, _ = self.drawn_positions(e)  # where it is drawn (aliased or not)
        px, py = pos[0][r], pos[1][r]
        if not (np.isfinite(px) and np.isfinite(py)):
            return False
        if z is not None and self.axes.z_range is not None and np.isfinite(pos[2][r]):
            low, high = self.axes.z_range
            pz, half = float(pos[2][r]), (high - low) / 2
            self.set_z_range(pz - half, pz + half)
        (x0, x1), (y0, y1) = self.vb.viewRange()
        hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
        self.cause = "pan"
        self.vb.setRange(xRange=(px - hx, px + hx), yRange=(py - hy, py + hy), padding=0)
        return True

    # ------------------------------------------------------------------ sessions

    def state(self, index: dict[int, int],
              list_index: dict[int, int] | None = None) -> WindowState:  # fmt: skip
        """What a session keeps of this window (`nmrawr.gui.session`); ``index`` and
        ``list_index`` give each dataset's and peak list's place in the session's lists, by
        ``id``."""
        g = self.geometry()
        (x0, x1), (y0, y1) = self.vb.viewRange()
        return WindowState(
            title=self.title,
            geometry=(g.x(), g.y(), g.width(), g.height()),
            axes=copy.deepcopy(self.axes),
            view=((float(x0), float(x1)), (float(y0), float(y1))),
            level_exponent=self.level_exponent,
            palette=self.palette,
            mode=self.mode,
            local_crosshairs=copy.deepcopy(self.local_crosshairs),
            settings_shown=not self.settings_dock.isHidden(),
            settings_tab=self.tabs.tabText(self.tabs.currentIndex()),
            analysis_shown=not self.analysis_dock.isHidden(),
            analysis_tab=self.analysis.tabText(self.analysis.currentIndex()),
            series=str(self.series.path) if self.series is not None and self.series.path
            else "",
            entries=[EntryState(index[id(e.dataset)], e.dims, copy.deepcopy(e.settings))
                     for e in self.entries],  # fmt: skip
            peaklists=[PeakListState(list_index[id(e.peaklist)], copy.deepcopy(e.view),
                                     e.peaklist is self.editor.target)
                       for e in self.peak_entries
                       if list_index is not None and id(e.peaklist) in list_index],  # fmt: skip
        )

    def apply_state(self, st: WindowState, datasets: list[Dataset | None],
                    peaklists: list[PeakList | None] = ()) -> None:  # fmt: skip
        """Show what ``st`` describes, with ``datasets`` and ``peaklists`` in the session's
        order (None: its file was not found, and its entries are left out). Colours and levels
        are as saved, not made afresh."""
        if st.palette in PALETTES:
            self.palette = st.palette
        self.level_exponent = st.level_exponent
        self.axes = copy.deepcopy(st.axes)
        for es in st.entries:
            d = datasets[es.dataset]
            if d is None:
                continue
            if self.level_exponent is None:
                self.level_exponent = level_exponent([d])
            if self.axes is None:
                self.axes = WindowAxes.for_dataset(d)
            e = Entry(d, None, copy.deepcopy(es.contours), dims=es.dims)
            e.view = DatasetView.for_axes(d, self.axes, e.dims)
            if e.view is None:
                self._not_shown(e)
            self.entries.append(e)
        self.local_crosshairs = {c: dict(st.local_crosshairs.get(c, {})) for c in CROSSHAIRS}
        if st.geometry is not None:
            self.setGeometry(_on_screen(QtCore.QRect(*st.geometry)))
        self.settings_dock.setVisible(st.settings_shown)
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == st.settings_tab:
                self.tabs.setCurrentIndex(i)
        self.set_mode("select" if st.mode == "select" else "cursor")
        self._update_axes()
        self.redraw_contours()
        self.table.rebuild()
        self.view_tab.rebuild()
        self._update_plane_controls()
        self.update_crosshairs()
        self._update_title()
        for ps in st.peaklists:
            pl = peaklists[ps.peaklist] if ps.peaklist < len(peaklists) else None
            if pl is not None:
                self.add_peaklist(pl, copy.deepcopy(ps.view))
                if ps.edit is True:
                    self.editor.set_target(pl)
        if st.view is not None and self.entries:
            self.vb.setRange(xRange=st.view[0], yRange=st.view[1], padding=0)
        else:
            self.full()
        self.analysis_dock.setVisible(st.analysis_shown)
        for i in range(self.analysis.count()):
            if self.analysis.tabText(i) == st.analysis_tab:
                self.analysis.setCurrentIndex(i)
        if st.series:
            self.analysis.series_tab.open(st.series, restore=True)
        elif st.series_absolute:
            log.warning("%s: its series %s was not found", self.title, st.series_absolute)

    # ------------------------------------------------------------------ timing

    def _painted(self, ms: float) -> None:
        self.timing.record(self.cause, ms, self.n_vertices)
        if self._computed_new and self._computed:
            per_plane = sum(self._computed.values()) / len(self._computed)
            self._contour_note = f"contours {per_plane:.0f} ms/plane"
            self._computed_new = False
        elif self.cause not in ("other", "drawing"):  # a view change that computed nothing
            self._contour_note = ""
        self.timing_label.setText(" · ".join(t for t in (f"draw {ms:.0f} ms", self._contour_note)
                                             if t))  # fmt: skip
        # a repaint not caused by a gesture (a tooltip, the window gaining focus) is "other",
        # not counted with the last gesture
        self.cause = "other"
        self._flush.start()

    def closeEvent(self, ev) -> None:  # noqa: N802
        if not self.analysis.series_tab.may_close():
            ev.ignore()
            return
        self._queue.clear()
        self._job.stop()
        self.timing.flush()
        self.hub.forget(self)
        super().closeEvent(ev)


class LevelBox(QtWidgets.QDoubleSpinBox):
    """A contour level in the spectrum's intensity units, shown and typed in units of
    10**``exponent`` (the window's; given in the column header), to 4 significant digits; the
    arrows step by the dataset's climb. It changes on Enter or leaving the box, not on each key
    typed (a level typed halfway would draw the noise)."""

    def __init__(self, climb: Callable[[], float], exponent: int = 0) -> None:
        self._climb = climb
        self._unit = 10.0**exponent
        super().__init__()  # it formats values from here on: the unit is set first
        self.setDecimals(12)
        self.setRange(1e-12, 1e30)
        self.setKeyboardTracking(False)

    def textFromValue(self, value: float) -> str:  # noqa: N802
        return f"{value / self._unit:.4g}"

    def valueFromText(self, text: str) -> float:  # noqa: N802
        try:
            return float(text) * self._unit
        except ValueError:
            return self.value()

    def validate(self, text: str, pos: int):
        try:
            float(text)
            state = QtGui.QValidator.State.Acceptable
        except ValueError:
            partial = text.strip() == "" or all(c in "0123456789.eE+-" for c in text.strip())
            state = (QtGui.QValidator.State.Intermediate if partial
                     else QtGui.QValidator.State.Invalid)  # fmt: skip
        return state, text, pos

    def stepBy(self, steps: int) -> None:  # noqa: N802
        self.setValue(self.value() * self._climb() ** steps)


SWATCH = 12  # pixels, one colour of a palette preview


def palette_icon(colors: list[str]) -> QtGui.QIcon:
    """A strip of the ``colors``, one square each, for the palette menu."""
    pm = QtGui.QPixmap(SWATCH * len(colors), SWATCH)
    pm.fill(QtGui.QColor("white"))
    p = QtGui.QPainter(pm)
    p.setPen(QtGui.QColor("#808080"))
    for i, c in enumerate(colors):
        p.setBrush(QtGui.QColor(c))
        p.drawRect(i * SWATCH, 0, SWATCH - 2, SWATCH - 1)
    p.end()
    return QtGui.QIcon(pm)


def _lines_box() -> QtWidgets.QSpinBox:
    return QtWidgets.QSpinBox(minimum=1, maximum=MAX_LINES)


def _climb_box() -> QtWidgets.QDoubleSpinBox:
    return QtWidgets.QDoubleSpinBox(decimals=2, minimum=1.01, maximum=5.0, singleStep=0.01)


def _width_box() -> QtWidgets.QDoubleSpinBox:
    return QtWidgets.QDoubleSpinBox(decimals=1, minimum=0.5, maximum=5.0, singleStep=0.5)


class ContourTable(QtWidgets.QWidget):
    """Contour settings, one row per dataset of the window (docs/GUI.md, "Contour settings")."""

    COLUMNS = ("shown", "pinned", "selected", "dataset", "+", "+ colour", "-", "- colour", "level",
               "lines", "climb", "width")  # fmt: skip
    TICKS = ("shown", "selected", "+", "-")  # tick-box columns: Select all, Select none
    _TICK_ATTRS = {"shown": "shown", "selected": "selected", "+": "positive", "-": "negative"}

    @classmethod
    def col(cls, name: str) -> int:
        return cls.COLUMNS.index(name)

    def __init__(self, window: SpectraWindow) -> None:
        super().__init__()
        self.window_ = window
        self.grid = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.grid.setHorizontalHeaderLabels(list(self.COLUMNS))
        tips = {
            "pinned": "Drawn at every step through the datasets (comma and full stop), as "
                      "a reference",
            "selected": "What the buttons and controls below, and the window's level and plane "
                        "keys, scrolling and toolbar buttons, change",
            "level": "The lowest contour, in the spectra's raw intensity units, times the power "
                     "of ten shown (hover over a value for it as a multiple of that dataset's "
                     "noise)",
            "lines": "Number of contour lines drawn (Auto contours: enough to reach the "
                     "largest value)",
            "climb": "Ratio between one contour level and the next",
            "width": "Line width, pixels",
        }  # fmt: skip
        for col, name in enumerate(self.COLUMNS):
            if name in tips:
                self.grid.horizontalHeaderItem(col).setToolTip(tips[name])
        self.grid.verticalHeader().hide()
        self.grid.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.grid.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.grid.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self._row_menu)
        tick_header(self.grid, self.COLUMNS, self.TICKS, self.set_all)
        # the row highlighted (the one last clicked or edited): moved or removed
        self.row_actions = (
            ("Up", lambda: self.move_current(-1),
             "Move the highlighted dataset up a row (later rows are drawn over earlier ones; "
             "colours stay with the spectra)"),
            ("Down", lambda: self.move_current(1),
             "Move the highlighted dataset down a row (drawn over the rows above it)"),
            ("Remove", self.remove_current,
             "Take the highlighted dataset out of this window (it stays open)"),
        )  # fmt: skip
        row_buttons = self._row_buttons = QtWidgets.QVBoxLayout()
        for text, slot, tip in self.row_actions:
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            b.setToolTip(tip)
            b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            row_buttons.addWidget(b)
        # a large window lists the datasets shown; this lists them all
        self.list_all = QtWidgets.QCheckBox("List all")
        self.list_all.setToolTip(f"More than {LIST_ALL} datasets: only those shown are listed "
                                 "here and in the View tab (and changed by the buttons "
                                 "below); tick to list them all")  # fmt: skip
        self.list_all.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.list_all.toggled.connect(window.set_list_all)
        self.list_all.hide()
        row_buttons.addWidget(self.list_all)
        row_buttons.addStretch(1)
        buttons = QtWidgets.QHBoxLayout()
        for text, slot, tip in (
            ("Automatic level", self._automatic,
             f"Each selected dataset's level to {AUTO_LEVEL:g} x its own noise"),
            ("Auto contours", self._auto_contours,
             f"Selected: climb {AUTO_CLIMB:g} (or the smallest that reaches the top in "
             f"{MAX_LINES} lines) and the lines it needs to reach the top; the level is kept"),
            ("Same as current", self.same_as_current,
             "The selected datasets to the level, climb and lines of the row last edited or "
             "clicked"),
            ("Levels -", lambda: window.do("levels_down"),
             "Selected levels one climb step down"),
            ("Levels +", lambda: window.do("levels_up"), "Selected levels one climb step up"),
        ):  # fmt: skip
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            b.setToolTip(tip)
            b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            buttons.addWidget(b)
        buttons.addStretch(1)
        buttons.addWidget(QtWidgets.QLabel("palette"))
        self.palette = QtWidgets.QComboBox()
        for name in PALETTES:
            self.palette.addItem(name.capitalize(), name)
        self.palette.setCurrentIndex(self.palette.findData(window.palette))
        self.palette.setToolTip("Colours for an overlay, in list order, as shown for this "
                                "window's spectra (one spectrum alone is black and "
                                "red)")  # fmt: skip
        self.palette.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.palette.activated.connect(lambda i: window.set_palette(self.palette.itemData(i)))
        buttons.addWidget(self.palette)
        # lines, climb and width for all the selected datasets at once
        controls = QtWidgets.QHBoxLayout()
        self.controls = {"count": _lines_box(), "climb": _climb_box(), "width": _width_box()}
        for (name, box), label in zip(self.controls.items(), ("lines", "climb", "width"),
                                      strict=True):  # fmt: skip
            box.setToolTip(f"{label} of every selected dataset (shows the first selected)")
            box.valueChanged.connect(lambda v, n=name: self.set_selected(n, v))
            controls.addWidget(QtWidgets.QLabel(label))
            controls.addWidget(box)
        controls.addStretch(1)
        # the row buttons left of the table, and under them one "selected:" for the line of
        # buttons and the line of controls, which start at the table's left edge
        lay = QtWidgets.QGridLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(row_buttons, 0, 0)
        lay.addWidget(self.grid, 0, 1)
        right = QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        lay.addWidget(QtWidgets.QLabel("selected:"), 1, 0, 2, 1, right)
        lay.addLayout(buttons, 1, 1)
        lay.addLayout(controls, 2, 1)
        lay.setColumnStretch(1, 1)
        lay.setRowStretch(0, 1)
        self._widgets: list[dict[str, QtWidgets.QWidget]] = []
        self.rows: list[Entry] = []  # the datasets listed, a row each (`SpectraWindow.listed`)

    def current_entry(self) -> Entry | None:
        """The dataset of the highlighted row (else says so)."""
        row = self.grid.currentRow()
        entries = self.rows
        if 0 <= row < len(entries):
            return entries[row]
        self.window_.statusBar().showMessage("click a dataset's row first", 3000)
        return None

    def move_current(self, step: int) -> None:
        e = self.current_entry()
        if e is not None:
            self.window_.move_dataset(e, step)
            if e in self.rows:
                self.grid.selectRow(self.rows.index(e))

    def remove_current(self) -> None:
        e = self.current_entry()
        if e is not None:
            row = self.rows.index(e)
            self.window_.remove_dataset(e)
            if self.rows:
                self.grid.selectRow(min(row, len(self.rows) - 1))

    def _row_menu(self, pos: QtCore.QPoint) -> None:
        row = self.grid.rowAt(pos.y())
        if row < 0:
            return
        self.grid.selectRow(row)
        menu = QtWidgets.QMenu(self)
        for text, slot, tip in self.row_actions:
            menu.addAction(text, slot).setToolTip(tip)
        col = self.grid.columnAt(pos.x())
        if 0 <= col < len(self.COLUMNS) and self.COLUMNS[col] in self.TICKS:
            menu.addSeparator()
            tick_actions(menu, self.COLUMNS[col], self.set_all, prefix=True)
        menu.exec(self.grid.viewport().mapToGlobal(pos))

    def set_all(self, name: str, on: bool) -> None:
        """Tick (or untick) the column ``name`` (`TICKS`) for every dataset listed."""
        w = self.window_
        for e in self.rows:
            setattr(e.settings, self._TICK_ATTRS[name], on)
        if name == "selected":
            w._update_plane_controls()
        else:
            w.cause = "levels"
            w.redraw_contours()
        self.refresh()

    def palette_preview(self, name: str) -> list[str]:
        """The colours palette ``name`` gives this window's spectra (the whole palette for
        fewer than two)."""
        n = len(self.window_.entries)
        return palette_colors(name, n) if n > 1 else list(PALETTES[name])

    def update_palette_previews(self) -> None:
        widest = 0
        for i in range(self.palette.count()):
            colors = self.palette_preview(self.palette.itemData(i))
            self.palette.setItemIcon(i, palette_icon(colors))
            widest = max(widest, len(colors))
        self.palette.setIconSize(QtCore.QSize(SWATCH * widest, SWATCH))

    def set_selected(self, name: str, value) -> None:
        """Set ``name`` (count, climb or width) on every selected dataset."""
        chosen = self.window_.selected()
        for e in chosen:
            setattr(e.settings, name, value)
        self.window_.levels_changed(chosen)
        self.refresh()

    def _automatic(self) -> None:
        chosen = self.window_.selected()
        for e in chosen:
            e.settings.automatic(e.dataset)
        self.window_.levels_changed(chosen)
        self.refresh()

    def _auto_contours(self) -> None:
        chosen = self.window_.selected()
        for e in chosen:
            e.settings.auto_contours(e.dataset)
        self.window_.levels_changed(chosen)
        self.refresh()

    def same_as_current(self) -> None:
        """The selected datasets to the level, climb and lines of the current row (the one last
        edited or clicked; the first when none is)."""
        entries = self.rows
        if not entries:
            return
        row = self.grid.currentRow()
        src = entries[row if 0 <= row < len(entries) else 0].settings
        chosen = self.window_.selected()
        for e in chosen:
            e.settings.level, e.settings.climb, e.settings.count = src.level, src.climb, src.count
        self.window_.levels_changed(chosen)
        self.refresh()

    def rebuild(self) -> None:
        w_ = self.window_
        entries = self.rows = w_.listed()
        self.list_all.setVisible(w_.large)
        self.list_all.setText(f"List all {len(w_.entries)}")
        self.list_all.blockSignals(True)
        self.list_all.setChecked(w_.list_all)
        self.list_all.blockSignals(False)
        self.grid.setRowCount(0)  # deletes the old rows' widgets
        self.grid.setRowCount(len(entries))
        self._widgets = []
        unit = power_of_ten(self.window_.level_exponent or 0)
        self.grid.horizontalHeaderItem(self.COLUMNS.index("level")).setText(
            f"level ({unit})" if unit else "level")  # fmt: skip
        self.update_palette_previews()
        for row, e in enumerate(entries):
            w: dict[str, QtWidgets.QWidget] = {}
            for name, col in (("shown", "shown"), ("pinned", "pinned"),
                              ("selected", "selected"), ("pos", "+"), ("neg", "-")):
                cb = QtWidgets.QCheckBox()
                cb.toggled.connect(lambda v, e=e, n=name: self._set(e, n, v))
                self.grid.setCellWidget(row, self.col(col), check_cell(cb))
                w[name] = cb
            self.grid.setItem(row, self.col("dataset"), QtWidgets.QTableWidgetItem(e.dataset.name))
            for name, col in (("pos_color", "+ colour"), ("neg_color", "- colour")):
                b = QtWidgets.QPushButton()
                b.clicked.connect(lambda checked=False, e=e, n=name: self._pick_color(e, n))
                self.grid.setCellWidget(row, self.col(col), b)
                w[name] = b
            level = LevelBox(lambda e=e: e.settings.climb, self.window_.level_exponent or 0)
            level.valueChanged.connect(lambda v, e=e: self._set(e, "level", v))
            count = _lines_box()
            count.valueChanged.connect(lambda v, e=e: self._set(e, "count", v))
            climb = _climb_box()
            climb.valueChanged.connect(lambda v, e=e: self._set(e, "climb", v))
            width = _width_box()
            width.valueChanged.connect(lambda v, e=e: self._set(e, "width", v))
            cells = (("level", "level", level), ("count", "lines", count),
                     ("climb", "climb", climb), ("width", "width", width))
            for name, col, wid in cells:
                self.grid.setCellWidget(row, self.col(col), wid)
                w[name] = wid
            self._widgets.append(w)
        self.refresh()
        self.grid.resizeColumnsToContents()
        # the row buttons start level with the first row, under the column headers
        top = self.grid.horizontalHeader().sizeHint().height() + self.grid.frameWidth()
        self._row_buttons.setContentsMargins(0, top, 0, 0)

    def refresh(self) -> None:
        """Show the current settings (after keys or buttons changed them)."""
        for e, w in zip(self.rows, self._widgets, strict=True):
            s = e.settings
            values = {"shown": s.shown, "pinned": s.pinned, "selected": s.selected,
                      "pos": s.positive,
                      "neg": s.negative, "level": s.level, "count": s.count,
                      "climb": s.climb, "width": s.width}  # fmt: skip
            for name, v in values.items():
                wid = w[name]
                wid.blockSignals(True)
                if isinstance(wid, QtWidgets.QCheckBox):
                    wid.setChecked(bool(v))
                else:
                    wid.setValue(v)
                wid.blockSignals(False)
            for name in ("level", "count", "climb"):
                w[name].setEnabled(not s.pending)
            if s.pending:
                tip = "not read yet: set automatically when it is first shown"
            elif e.dataset.noise_known:
                tip = (f"{s.level:.4g}: {s.in_noise(e.dataset):.3g} x noise "
                       f"(noise {e.dataset.noise:.3g})")  # fmt: skip
            else:
                tip = f"{s.level:.4g} (noise not known: not read yet)"
            w["level"].setToolTip(tip)
            for name in ("pos_color", "neg_color"):
                color = getattr(s, name)
                w[name].setStyleSheet(_swatch(color))
                w[name].setToolTip(color)
        first = next((e.settings for e in self.rows if e.settings.selected), None)
        for name, box in self.controls.items():
            box.setEnabled(first is not None)
            if first is not None:
                v = getattr(first, name)
                box.blockSignals(True)
                box.setValue(v)
                box.blockSignals(False)

    def _set(self, e: Entry, name: str, value) -> None:
        if name == "pinned":
            self.window_.set_pinned([e], value)
            return
        attr = {"pos": "positive", "neg": "negative"}.get(name, name)
        setattr(e.settings, attr, value)
        if name == "selected":
            self.refresh()  # the controls show the first selected
            self.window_._update_plane_controls()
            return
        # the current row, for "Same as current"
        if e in self.rows:
            self.grid.setCurrentCell(self.rows.index(e), self.col("dataset"))
        if name in ("level", "climb", "count"):  # spin boxes, which repeat when held
            self.window_.levels_changed([e])
        else:
            self.window_.cause = "levels"
            self.window_.redraw_contours([e])
        if name == "level":
            self.refresh()  # its "x noise" tooltip

    def _pick_color(self, e: Entry, name: str) -> None:
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(getattr(e.settings, name)), self)
        if c.isValid():
            setattr(e.settings, name, c.name())
            self.window_.redraw_contours([e])
            self.refresh()


class ViewTab(QtWidgets.QWidget):
    """The window's axes and ranges (docs/GUI.md, "Axes across windows", "3D views"): a row per
    axis (x, y and, for 3D data, z) with its nucleus, its range in ppm, quick ranges and, for
    x and y, whether its crosshair position is linked to the other windows; an overview of the
    whole spectrum with the part shown; and per dataset which of its dimensions is on x, y and
    z (any: two of one nucleus, or a dimension labelled wrongly). A z range within one plane
    shows that plane, a wider one a stack of every plane in it."""

    ROWS = ("x", "y", "z")
    QUICK = ("full", "first half", "last half")
    QUICK_Z = ("first plane", "centre plane", "last plane")

    def __init__(self, window: SpectraWindow) -> None:
        super().__init__()
        self.window_ = window
        grid = QtWidgets.QGridLayout()
        for col, text in enumerate(("", "nucleus", "from (ppm)", "to (ppm)", "", "linked")):
            grid.addWidget(QtWidgets.QLabel(text), 0, col)
        self.nucleus: dict[str, QtWidgets.QComboBox] = {}
        self.low: dict[str, QtWidgets.QLineEdit] = {}
        self.high: dict[str, QtWidgets.QLineEdit] = {}
        self.quick: dict[str, QtWidgets.QToolButton] = {}
        self.linked: dict[str, QtWidgets.QCheckBox] = {}
        validator = QtGui.QDoubleValidator(self)
        validator.setLocale(QtCore.QLocale.c())  # a point, whatever the system's locale
        for row, name in enumerate(self.ROWS, start=1):
            grid.addWidget(QtWidgets.QLabel(name), row, 0)
            combo = QtWidgets.QComboBox()
            combo.activated.connect(lambda i, n=name: self._pick_nucleus(n))
            grid.addWidget(combo, row, 1)
            self.nucleus[name] = combo
            for col, store in ((2, self.low), (3, self.high)):
                edit = QtWidgets.QLineEdit()
                edit.setValidator(validator)
                edit.setMaximumWidth(90)
                edit.editingFinished.connect(lambda n=name: self._typed(n))
                grid.addWidget(edit, row, col)
                store[name] = edit
            button = QtWidgets.QToolButton()
            button.setText("range")
            button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
            menu = QtWidgets.QMenu(button)
            for text in self.QUICK + (self.QUICK_Z if name == "z" else ()):
                menu.addAction(text, lambda n=name, t=text: self.quick_range(n, t))
            button.setMenu(menu)
            grid.addWidget(button, row, 4)
            self.quick[name] = button
            if name != "z":
                box = QtWidgets.QCheckBox()
                box.setToolTip("The crosshair position on this axis is shared with every window "
                               "showing its nucleus; unticked, this window keeps its own (one "
                               "axis per nucleus is linked)")  # fmt: skip
                box.toggled.connect(lambda on, n=name: self.window_.set_linked(n, on))
                grid.addWidget(box, row, 5, QtCore.Qt.AlignmentFlag.AlignCenter)
                self.linked[name] = box
        self.planes_label = QtWidgets.QLabel()
        grid.addWidget(self.planes_label, 4, 1, 1, 4)
        grid.addWidget(QtWidgets.QLabel("name"), 5, 0)
        self.name = QtWidgets.QLineEdit()
        self.name.setToolTip("The window's name, in its title and the main window's list; "
                             "empty: Spectra N")  # fmt: skip
        self.name.editingFinished.connect(lambda: self.window_.rename(self.name.text()))
        grid.addWidget(self.name, 5, 1, 1, 4)
        # zoom from another window (owner, 16 Dec 2026): x and y ranges, matched by nucleus
        views = QtWidgets.QHBoxLayout()
        copy = QtWidgets.QPushButton("Copy view")
        copy.setToolTip("Keep this window's x and y ranges, to paste in other windows")
        copy.clicked.connect(lambda: window.copy_view())
        self.paste = QtWidgets.QPushButton("Paste view")
        self.paste.clicked.connect(lambda: window.paste_view())
        self.view_from = QtWidgets.QPushButton("View from")
        self.view_from.setToolTip("Show the x and y ranges of another window, matched by "
                                  "nucleus")  # fmt: skip
        self.view_from_menu = QtWidgets.QMenu(self.view_from)
        self.view_from_menu.aboutToShow.connect(self._fill_view_from)
        self.view_from.setMenu(self.view_from_menu)
        for b in (copy, self.paste, self.view_from):
            views.addWidget(b)
        views.addStretch(1)
        grid.addWidget(QtWidgets.QLabel("view"), 6, 0)
        grid.addLayout(views, 6, 1, 1, 5)
        grid.setRowStretch(7, 1)
        self.show_paste()

        self.overview = Overview(window)
        self.zbar = ZBar(window)
        middle = QtWidgets.QVBoxLayout()
        middle.addWidget(self.overview)
        middle.addWidget(self.zbar)
        middle.addStretch(1)

        self.mapping = QtWidgets.QTableWidget(0, 4)
        self.mapping.setHorizontalHeaderLabels(["dataset", "x", "y", "z"])
        self.mapping.verticalHeader().hide()
        self.mapping.setToolTip("Which dimension of each dataset is on x, y and z")

        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(grid)
        lay.addLayout(middle)
        lay.addWidget(self.mapping, 1)

    # ---------------------------------------------------------------- contents

    def show_name(self) -> None:
        w = self.window_
        self.name.setPlaceholderText(f"Spectra {w.number}")
        if not self.name.hasFocus():
            self.name.setText(w.name)

    def rebuild(self) -> None:
        """After datasets or axes change: the nuclei to choose from, and the mapping table."""
        w = self.window_
        if w.axes is None:
            return
        two = sorted({n for e in w.entries for n in e.dataset.nuclei})
        three = sorted({n for e in w.entries if e.dataset.ndim == 3 for n in e.dataset.nuclei})
        current = {"x": w.axes.x, "y": w.axes.y, "z": w.axes.z}
        for name, options in (("x", two), ("y", two), ("z", three)):
            combo = self.nucleus[name]
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(options)
            combo.setCurrentIndex(max(0, combo.findText(current[name] or "")))
            combo.blockSignals(False)
        has_z = w.axes.z is not None
        for widget in (self.nucleus["z"], self.low["z"], self.high["z"], self.quick["z"],
                       self.zbar):  # fmt: skip
            widget.setEnabled(has_z)
        self.mapping.setRowCount(0)
        listed = w.listed()
        self.mapping.setRowCount(len(listed))
        for row, e in enumerate(listed):
            self.mapping.setItem(row, 0, QtWidgets.QTableWidgetItem(e.dataset.name))
            dims = self._dims(e)
            for col, axis in enumerate(("x", "y", "z"), start=1):
                if axis == "z" and e.dataset.ndim == 2:
                    self.mapping.setItem(row, col, QtWidgets.QTableWidgetItem("-"))
                    continue
                combo = QtWidgets.QComboBox()
                for i, ax in enumerate(e.dataset.axes):
                    combo.addItem(f"{ax.label} ({axis_name(ax)}, dim "
                                  f"{dim_number(e.dataset.ndim, i)})", i)  # fmt: skip
                combo.setCurrentIndex(combo.findData(dims[col - 1]))
                want = w.axes.nucleus(axis)
                got = axis_name(e.dataset.axes[dims[col - 1]])
                if e.view is None:
                    combo.setToolTip("not shown: its nuclei do not match the window's; choose "
                                     "its dimensions to show it")  # fmt: skip
                elif want is not None and got != want:
                    combo.setStyleSheet("QComboBox { color: #c05000; font-weight: bold; }")
                    combo.setToolTip(f"{want} window axis, dimension of {got}")
                combo.activated.connect(
                    lambda i, e=e, a=col - 1, c=combo: self._pick_dim(e, a, c.itemData(i)))
                self.mapping.setCellWidget(row, col, combo)
        self.mapping.resizeColumnsToContents()
        self.show_links()
        self.show_ranges()

    @staticmethod
    def _dims(e: Entry) -> tuple[int, int, int | None]:
        """``e``'s dimensions on x, y, z: as shown, or (not shown) dimensions 1, 2, 3."""
        if e.view is not None:
            return e.view.x, e.view.y, e.view.plane_axis
        return default_axes(e.dataset)

    def show_paste(self) -> None:
        view = self.window_.hub.copied_view
        self.paste.setEnabled(view is not None)
        if view is None:
            self.paste.setToolTip("Show the x and y ranges copied in a window (none copied)")
        else:
            self.paste.setToolTip(f"Show the x and y ranges copied from {view['from']} on the "
                                  f"axes of the same nucleus")  # fmt: skip

    def view_from_windows(self) -> list:
        """The other windows sharing a nucleus on x or y with this one."""
        w = self.window_
        if w.axes is None:
            return []
        mine = {w.axes.x, w.axes.y}
        return [o for o in w.hub.windows if o is not w and o.axes is not None
                and mine & {o.axes.x, o.axes.y}]  # fmt: skip

    def _fill_view_from(self) -> None:
        menu = self.view_from_menu
        menu.clear()
        others = self.view_from_windows()
        for o in others:
            menu.addAction(f"{o.title} ({o.axes.x}, {o.axes.y})",
                           lambda o=o: self.window_.paste_view(o.view_ranges()))  # fmt: skip
        if not others:
            menu.addAction("no other window with these nuclei").setEnabled(False)

    def show_links(self) -> None:
        w = self.window_
        for axis, box in self.linked.items():
            box.blockSignals(True)
            box.setChecked(w.axes.linked(axis))
            box.blockSignals(False)

    def show_ranges(self) -> None:
        """Show the current ranges (not in a box being typed in)."""
        w = self.window_
        if w.axes is None:
            return
        (x0, x1), (y0, y1) = w.vb.viewRange()
        values = {"x": (x0, x1), "y": (y0, y1), "z": w.axes.z_range}
        for name, rng in values.items():
            for edit, v in ((self.low[name], None if rng is None else min(rng)),
                            (self.high[name], None if rng is None else max(rng))):  # fmt: skip
                if not edit.hasFocus():
                    edit.setText("" if v is None else f"{v:.3f}")
        ref = w.first_3d()
        self.planes_label.setText(w.plane_label.text().strip() if ref is not None else "")
        self.overview.update()
        self.zbar.update()

    # ---------------------------------------------------------------- changes

    def _pick_nucleus(self, name: str) -> None:
        w = self.window_
        new = self.nucleus[name].currentText()
        current = {"x": w.axes.x, "y": w.axes.y, "z": w.axes.z}
        if not new or new == current[name]:
            return
        twice = any(e.dataset.nuclei.count(new) > 1 for e in w.entries)
        for other, nucleus in current.items():  # the nucleus was on another axis: swap,
            if other != name and nucleus == new and not twice:  # unless it can be on two
                current[other] = current[name]
        current[name] = new
        w.set_axes(current["x"], current["y"], current["z"])

    def _pick_dim(self, e: Entry, axis: int, dim: int) -> None:
        """Put dimension ``dim`` of ``e`` on window axis ``axis`` (0 x, 1 y, 2 z); the axis it
        was on takes this one's (a swap)."""
        dims = list(self._dims(e))
        if dims[axis] == dim:
            return
        if dim in dims:
            dims[dims.index(dim)] = dims[axis]
        dims[axis] = dim
        self.window_.set_dims(e, tuple(dims))
        self.rebuild()

    def _typed(self, name: str) -> None:
        try:
            low, high = float(self.low[name].text()), float(self.high[name].text())
        except ValueError:
            return
        self.set_range(name, low, high)

    def set_range(self, name: str, low: float, high: float) -> None:
        """Show ``low``-``high`` ppm on axis ``name`` (x, y or z)."""
        w = self.window_
        low, high = min(low, high), max(low, high)
        if name == "z":
            w.set_z_range(low, high)
        elif high > low:
            w.cause = "zoom"
            w.vb.setRange(**{f"{name}Range": (low, high)}, padding=0)

    def quick_range(self, name: str, which: str) -> None:
        """A quick range: full, first half (the first points: higher ppm), last half; for z also
        the first, centre or last plane (of the 3D the window steps by)."""
        w = self.window_
        if name == "z":
            ref = w.first_3d()
            if ref is None:
                return
            ax = ref.view.plane_axis_obj(ref.dataset)
            planes = {"first plane": 0, "centre plane": ax.size // 2, "last plane": ax.size - 1}
            if which in planes:
                p = float(ax.ppm(planes[which]))
                self.set_range("z", p, p)
                return
            low, high = w.z_limits()
        else:
            lim = w.limits()
            if lim is None:
                return
            low, high = lim[0] if name == "x" else lim[1]
        mid = (low + high) / 2
        rng = {"full": (low, high), "first half": (mid, high), "last half": (low, mid)}[which]
        self.set_range(name, *rng)


class Overview(QtWidgets.QWidget):
    """The whole spectrum (x and y) with the part shown marked; a click or drag centres the
    view there."""

    def __init__(self, window: SpectraWindow) -> None:
        super().__init__()
        self.window_ = window
        self.setMinimumSize(160, 110)
        self.setToolTip("The whole spectrum; the box is the part shown (click or drag to move)")

    def _frame(self) -> QtCore.QRectF:
        return QtCore.QRectF(self.rect()).adjusted(3, 3, -3, -3)

    def _to_widget(self, x: float, y: float) -> QtCore.QPointF:
        (x0, x1), (y0, y1) = self.window_.limits()
        f = self._frame()
        # ppm runs right to left and top to bottom, as in the spectrum
        return QtCore.QPointF(f.left() + (x1 - x) / (x1 - x0) * f.width(),
                              f.top() + (y - y0) / (y1 - y0) * f.height())  # fmt: skip

    def _to_ppm(self, p: QtCore.QPointF) -> tuple[float, float]:
        (x0, x1), (y0, y1) = self.window_.limits()
        f = self._frame()
        return (x1 - (p.x() - f.left()) / f.width() * (x1 - x0),
                y0 + (p.y() - f.top()) / f.height() * (y1 - y0))  # fmt: skip

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("white"))
        if self.window_.limits() is None:
            return
        p.setPen(QtGui.QColor("#808080"))
        p.drawRect(self._frame())
        (vx0, vx1), (vy0, vy1) = self.window_.vb.viewRange()
        box = QtCore.QRectF(self._to_widget(vx1, vy0), self._to_widget(vx0, vy1)).normalized()
        p.setPen(QtGui.QPen(QtGui.QColor("#1f3a93"), 1.5))
        p.setBrush(QtGui.QColor(31, 58, 147, 40))
        p.drawRect(box.intersected(self._frame()))
        p.end()

    def mousePressEvent(self, ev) -> None:  # noqa: N802
        self._centre(ev.position())

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        if ev.buttons() & QtCore.Qt.MouseButton.LeftButton:
            self._centre(ev.position())

    def _centre(self, pos: QtCore.QPointF) -> None:
        if self.window_.limits() is None:
            return
        x, y = self._to_ppm(pos)
        (vx0, vx1), (vy0, vy1) = self.window_.vb.viewRange()
        w, h = vx1 - vx0, vy1 - vy0
        self.window_.cause = "pan"
        self.window_.vb.setRange(xRange=(x - w / 2, x + w / 2), yRange=(y - h / 2, y + h / 2),
                                 padding=0)  # fmt: skip


class ZBar(QtWidgets.QWidget):
    """The z axis of the 3D data (ppm right to left), a tick per plane of the 3D the window
    steps by, and the planes shown; a click or drag moves them there."""

    def __init__(self, window: SpectraWindow) -> None:
        super().__init__()
        self.window_ = window
        self.setFixedHeight(22)
        self.setMinimumWidth(160)
        self.setToolTip("The planes (z): the shaded part is shown (click or drag to move)")

    def _frame(self) -> QtCore.QRectF:
        return QtCore.QRectF(self.rect()).adjusted(3, 3, -3, -3)

    def _x(self, ppm: float, low: float, high: float) -> float:
        f = self._frame()
        return f.left() + (high - ppm) / (high - low) * f.width()

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("white"))
        w = self.window_
        lim = w.z_limits()
        ref = w.first_3d()
        if lim is None or ref is None or w.axes.z_range is None or lim[1] <= lim[0]:
            return
        low, high = lim
        f = self._frame()
        p.setPen(QtGui.QColor("#808080"))
        p.drawRect(f)
        ax = ref.view.plane_axis_obj(ref.dataset)
        if ax.size <= 400:
            p.setPen(QtGui.QColor("#c0c0c0"))
            for v in ax.ppm_scale():
                x = self._x(float(v), low, high)
                p.drawLine(QtCore.QPointF(x, f.bottom() - 4), QtCore.QPointF(x, f.bottom()))
        z0, z1 = ref.view.z_ppm(ref.dataset)
        half = abs(ax.ppm_per_point) / 2
        a, b = self._x(z1 + half, low, high), self._x(z0 - half, low, high)
        p.setPen(QtGui.QPen(QtGui.QColor("#1f3a93"), 1.5))
        p.setBrush(QtGui.QColor(31, 58, 147, 90))
        p.drawRect(QtCore.QRectF(a, f.top(), max(2.0, b - a), f.height()).intersected(f))
        p.end()

    def mousePressEvent(self, ev) -> None:  # noqa: N802
        self._move(ev.position().x())

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        if ev.buttons() & QtCore.Qt.MouseButton.LeftButton:
            self._move(ev.position().x())

    def _move(self, x: float) -> None:
        w = self.window_
        lim = w.z_limits()
        if lim is None or w.axes.z_range is None:
            return
        low, high = lim
        f = self._frame()
        centre = high - (x - f.left()) / f.width() * (high - low)
        z0, z1 = w.axes.z_range
        w.set_z_range(centre - (z1 - z0) / 2, centre + (z1 - z0) / 2)
