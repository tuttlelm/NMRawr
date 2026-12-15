# SPDX-License-Identifier: GPL-3.0-or-later
"""A spectrum window: datasets overlaid as contours, two crosshairs, the keys and toolbar,
3D planes, and the redraw times (docs/GUI.md, "Windows", "Mouse and keys", "Crosshairs",
"Drawing").

Each dataset is drawn as one path per sign (`ContourItem`), from lines computed once per plane
and level setting (`nmrtools.gui.contours`), so panning and zooming only move the view. Drawing
is Qt's own painter on the CPU, without OpenGL, so the window works over a remote desktop.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from nmrtools.gui.contours import EMPTY, ContourCache, Lines, contour_lines_by_level, level_key
from nmrtools.gui.keys import ACTIONS, KEY_SETS, PLANE_ACTIONS, action_for
from nmrtools.gui.model import (
    CROSSHAIRS,
    ContourSettings,
    Dataset,
    DatasetView,
    Workspace,
    readout,
)
from nmrtools.gui.timing import RedrawLog
from nmrtools.plots import series_colors

log = logging.getLogger(__name__)

pg.setConfigOptions(useOpenGL=False, antialias=False, background="w", foreground="k")

_LABELS = {"1H": "¹H, ppm", "15N": "¹⁵N, ppm", "13C": "¹³C, ppm"}
_CROSSHAIR_PENS = {"black": "#000000", "red": "#d62728"}
ZOOM_STEP = 1.5
PAN_STEP = 0.1  # of the view, per key press or wheel notch


class Hub(QtCore.QObject):
    """What the windows share: the workspace (datasets, crosshairs), the contour cache, the key
    map, and the windows open."""

    crosshairs_changed = QtCore.Signal()
    keymap_changed = QtCore.Signal()
    windows_changed = QtCore.Signal()

    def __init__(self, workspace: Workspace | None = None, keys: str = "Set 1") -> None:
        super().__init__()
        self.workspace = workspace or Workspace()
        self.cache = ContourCache()
        self.keys = keys
        self.keymap = dict(KEY_SETS[keys])
        self.windows: list[SpectrumWindow] = []
        self._count = 0

    def set_keys(self, name: str) -> None:
        self.keys = name
        self.keymap = dict(KEY_SETS[name])
        self.keymap_changed.emit()

    def place_crosshair(self, color: str, shifts: dict[str, float]) -> None:
        self.workspace.crosshairs.place(color, shifts)
        self.crosshairs_changed.emit()

    def new_window(self, datasets: list[Dataset] = ()) -> SpectrumWindow:
        self._count += 1
        w = SpectrumWindow(self, f"Spectrum {self._count}")
        for d in datasets:
            w.add_dataset(d)
        w.full()
        self.windows.append(w)
        self.windows_changed.emit()
        return w

    def forget(self, window: SpectrumWindow) -> None:
        if window in self.windows:
            self.windows.remove(window)
            self.windows_changed.emit()


class ContourItem(pg.GraphicsObject):
    """Contour lines of one dataset and sign, drawn as one path."""

    def __init__(self, color: str, width: float = 1.0) -> None:
        super().__init__()
        self._path = QtGui.QPainterPath()
        self._rect = QtCore.QRectF()
        self.key: tuple | None = None
        self.n_vertices = 0
        self.set_pen(color, width)

    def set_pen(self, color: str, width: float = 1.0, dashed: bool = False) -> None:
        self._pen = pg.mkPen(color, width=width)  # cosmetic: the width is in pixels
        if dashed:
            self._pen.setStyle(QtCore.Qt.PenStyle.DashLine)
        self.update()

    def set_lines(self, lines: Lines, key: tuple | None = None) -> None:
        self.prepareGeometryChange()
        self.key = key
        if lines.empty:
            self._path = QtGui.QPainterPath()
            self._rect = QtCore.QRectF()
            self.n_vertices = 0
        else:
            self._path = pg.arrayToQPath(lines.x, lines.y, connect="finite")
            x0, x1 = np.nanmin(lines.x), np.nanmax(lines.x)
            y0, y1 = np.nanmin(lines.y), np.nanmax(lines.y)
            self._rect = QtCore.QRectF(x0, y0, x1 - x0, y1 - y0)
            self.n_vertices = lines.n_vertices
        self.update()

    def boundingRect(self) -> QtCore.QRectF:  # noqa: N802 (Qt's name)
        return self._rect

    def paint(self, painter, option, widget=None) -> None:
        painter.setPen(self._pen)
        painter.drawPath(self._path)


class SpectrumViewBox(pg.ViewBox):
    """The plot area: ppm axes running right to left and top to bottom, crosshairs on the
    mouse, scrolling to pan, Ctrl + scroll to zoom about the mouse, Shift + scroll to step
    planes."""

    def __init__(self, window: SpectrumWindow) -> None:
        super().__init__(invertX=True, invertY=True, enableMenu=False)
        self._window = window
        self._drag_color: str | None = None
        self._plane_delta = 0

    def _color(self, button, modifiers) -> str | None:
        if button == QtCore.Qt.MouseButton.MiddleButton:
            return "red"
        if button == QtCore.Qt.MouseButton.LeftButton:
            alt = modifiers & QtCore.Qt.KeyboardModifier.AltModifier
            return "red" if alt else "black"
        return None

    def mouseClickEvent(self, ev) -> None:  # noqa: N802
        color = self._color(ev.button(), ev.modifiers())
        if color is None or self._window.mode != "cursor":
            ev.ignore()
            return
        ev.accept()
        self._window.place_crosshair(color, self.mapSceneToView(ev.scenePos()))

    def mouseDragEvent(self, ev, axis=None) -> None:  # noqa: N802
        if ev.isStart():
            self._drag_color = self._color(ev.button(), ev.modifiers())
        ev.accept()
        if self._drag_color is None or self._window.mode != "cursor":
            return
        self._window.place_crosshair(self._drag_color, self.mapSceneToView(ev.scenePos()))
        if ev.isFinish():
            self._drag_color = None

    def wheelEvent(self, ev, axis=None) -> None:  # noqa: N802
        mods = ev.modifiers()
        delta = ev.delta()
        ev.accept()
        if mods & QtCore.Qt.KeyboardModifier.ControlModifier:
            s = 1.02 ** (-delta / 8)
            self._window.cause = "zoom"
            self.scaleBy((s, s), self.mapToView(ev.pos()))
        elif mods & QtCore.Qt.KeyboardModifier.ShiftModifier:
            self._plane_delta += delta
            steps = int(self._plane_delta / 120)
            if steps:
                self._plane_delta -= steps * 120
                self._window.step_planes(steps)
        else:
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

    def move_view(self, dx: float, dy: float) -> None:
        """Move what is shown by (dx, dy) pixels on the screen (right and down positive)."""
        a = self.mapToView(QtCore.QPointF(0.0, 0.0))
        b = self.mapToView(QtCore.QPointF(dx, dy))
        self.translateBy(x=b.x() - a.x(), y=b.y() - a.y())


class TimedPlotWidget(pg.PlotWidget):
    """The plot, timing each repaint (Qt paints the whole view in paintEvent)."""

    painted = QtCore.Signal(float)

    def __init__(self, window: SpectrumWindow, view_box: SpectrumViewBox) -> None:
        super().__init__(viewBox=view_box)
        self._window = window
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    def paintEvent(self, ev) -> None:  # noqa: N802
        t0 = time.perf_counter()
        super().paintEvent(ev)
        self.painted.emit((time.perf_counter() - t0) * 1000)

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if not self._window.handle_key(ev):
            super().keyPressEvent(ev)


@dataclass(eq=False)
class Entry:
    """One dataset in one window: its view, its contour settings and its drawn items."""

    dataset: Dataset
    view: DatasetView
    settings: ContourSettings
    items: dict[int, ContourItem] = field(default_factory=dict)


def key_text(ev: QtGui.QKeyEvent) -> str:
    """A key press as the key map writes it (``"Ctrl+Up"``, ``"Num+8"``); macOS's Command key
    comes as Ctrl."""
    return QtGui.QKeySequence(ev.keyCombination()).toString(
        QtGui.QKeySequence.SequenceFormat.PortableText
    )


def _tint(color: str, amount: float = 0.55) -> str:
    """``color`` mixed with white (for negative contours)."""
    c = QtGui.QColor(color)
    r, g, b = (int(v + (255 - v) * amount) for v in (c.red(), c.green(), c.blue()))
    return QtGui.QColor(r, g, b).name()


class SpectrumWindow(QtWidgets.QMainWindow):
    """A separate top-level window with its own datasets, contour settings and view."""

    def __init__(self, hub: Hub, title: str) -> None:
        super().__init__()
        self.hub = hub
        self.title = title
        self.entries: list[Entry] = []
        self.mode = "cursor"
        self.cause = "other"
        self.timing = RedrawLog(title)
        self.setWindowTitle(title)
        self.resize(900, 700)

        self.vb = SpectrumViewBox(self)
        self.plot = TimedPlotWidget(self, self.vb)
        self.plot.getPlotItem().showGrid(False, False)
        self.vb.disableAutoRange()
        self.setCentralWidget(self.plot)
        self.plot.painted.connect(self._painted)
        self._flush = QtCore.QTimer(self, singleShot=True, interval=400)
        self._flush.timeout.connect(self.timing.flush)

        self.lines: dict[str, tuple[pg.InfiniteLine, pg.InfiniteLine]] = {}
        for c in CROSSHAIRS:
            pen = pg.mkPen(_CROSSHAIR_PENS[c], width=1)
            v = pg.InfiniteLine(angle=90, movable=False, pen=pen)
            h = pg.InfiniteLine(angle=0, movable=False, pen=pen)
            for line in (v, h):
                line.setZValue(1000)
                line.hide()
                self.vb.addItem(line, ignoreBounds=True)
            self.lines[c] = (v, h)

        self._make_toolbar()
        self.table = ContourTable(self)
        dock = QtWidgets.QDockWidget("Contours", self)
        dock.setObjectName("contours")
        dock.setWidget(self.table)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.readout_label = QtWidgets.QLabel()
        self.readout_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)  # fmt: skip
        self.timing_label = QtWidgets.QLabel()
        self.statusBar().addWidget(self.readout_label, 1)
        self.statusBar().addPermanentWidget(self.timing_label)

        hub.crosshairs_changed.connect(self.update_crosshairs)
        hub.keymap_changed.connect(self._update_tooltips)
        self._update_tooltips()

    # ------------------------------------------------------------------ toolbar and keys

    def _make_toolbar(self) -> None:
        tb = self.addToolBar("View")
        tb.setObjectName("view")
        self.actions_: dict[str, QtGui.QAction] = {}
        labels = {"mode": "Cursor", "zoom_in": "Zoom +", "zoom_out": "Zoom -", "full": "Full",
                  "expand": "Expand", "plane_prev": "Plane -", "plane_next": "Plane +",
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

    def _update_tooltips(self) -> None:
        for name, act in self.actions_.items():
            keys = ", ".join(self.hub.keymap.get(name, ()))
            act.setToolTip(f"{ACTIONS[name]} ({keys})" if keys else ACTIONS[name])

    def handle_key(self, ev: QtGui.QKeyEvent) -> bool:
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

    @property
    def has_planes(self) -> bool:
        return any(e.view.plane_axis is not None for e in self.entries)

    def do(self, action: str) -> None:
        """Carry out a key-map action (a key or a toolbar button)."""
        pan = {"pan_left": (-1, 0), "pan_right": (1, 0), "pan_up": (0, -1), "pan_down": (0, 1)}
        planes = {"plane_next": 1, "plane_prev": -1, "plane_next_10": 10, "plane_prev_10": -10}
        if action in pan:
            dx, dy = pan[action]
            self.cause = "pan"
            self.vb.move_view(dx * PAN_STEP * self.vb.width(), dy * PAN_STEP * self.vb.height())
        elif action in planes:
            self.step_planes(planes[action])
        elif action in ("zoom_in", "zoom_out"):
            s = 1 / ZOOM_STEP if action == "zoom_in" else ZOOM_STEP
            self.cause = "zoom"
            self.vb.scaleBy((s, s))
        elif action == "full":
            self.full()
        elif action == "expand":
            self.expand()
        elif action in ("levels_up", "levels_down"):
            for e in self.entries:
                e.settings.step(1 if action == "levels_up" else -1)
            self.cause = "levels"
            self.redraw_contours()
            self.table.refresh()
        elif action == "mode":
            self.set_mode("select" if self.mode == "cursor" else "cursor")

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        act = self.actions_["mode"]
        act.setChecked(mode == "select")
        act.setText("Select" if mode == "select" else "Cursor")
        self.plot.setCursor(QtCore.Qt.CursorShape.CrossCursor if mode == "cursor"
                            else QtCore.Qt.CursorShape.ArrowCursor)  # fmt: skip

    # ------------------------------------------------------------------ datasets

    def add_dataset(self, dataset: Dataset) -> Entry:
        view = DatasetView.default(dataset)
        entry = Entry(dataset, view, ContourSettings())
        if self.entries:
            first = self.entries[0]
            mine = (view.x_axis(dataset).nucleus, view.y_axis(dataset).nucleus)
            theirs = (first.view.x_axis(first.dataset).nucleus,
                      first.view.y_axis(first.dataset).nucleus)  # fmt: skip
            if mine != theirs:
                log.warning("%s: %s x %s on a window showing %s x %s", dataset.name, *mine,
                            *theirs)  # fmt: skip
        self.entries.append(entry)
        self._recolor()
        self._update_axes()
        self.redraw_contours()
        self.table.rebuild()
        self._update_plane_controls()
        self.update_crosshairs()
        self.setWindowTitle(f"{self.title}: " + ", ".join(e.dataset.name for e in self.entries))
        return entry

    def _recolor(self) -> None:
        names = [e.dataset.name for e in self.entries]
        colors = series_colors(names)
        for e in self.entries:
            col = colors[e.dataset.name]  # a name, or RGBA floats when interpolated
            c = QtGui.QColor.fromRgbF(*col[:3]) if isinstance(col, tuple) else QtGui.QColor(col)
            e.settings.pos_color = c.name()
            e.settings.neg_color = _tint(c.name())

    def _update_axes(self) -> None:
        if not self.entries:
            return
        e = self.entries[0]
        for side, ax in (("bottom", e.view.x_axis(e.dataset)), ("left", e.view.y_axis(e.dataset))):
            self.plot.setLabel(side, _LABELS.get(ax.nucleus, f"{ax.label}, ppm"))

    def redraw_contours(self, entries: list[Entry] | None = None) -> None:
        """Bring the drawn contours up to date with each dataset's view and settings."""
        for z, e in enumerate(self.entries):
            if entries is not None and e not in entries:
                continue
            levels = e.settings.levels(e.dataset)
            for sign in (1, -1):
                wanted = e.settings.shown and (e.settings.positive if sign > 0
                                               else e.settings.negative)  # fmt: skip
                item = e.items.get(sign)
                if not wanted:
                    if item is not None:
                        item.hide()
                    continue
                if item is None:
                    item = e.items[sign] = ContourItem(e.settings.pos_color)
                    self.vb.addItem(item, ignoreBounds=True)
                item.setZValue(z)
                item.set_pen(e.settings.pos_color if sign > 0 else e.settings.neg_color,
                             e.settings.width, dashed=False)  # fmt: skip
                key = (id(e.dataset), e.view.key(), sign, tuple(level_key(v) for v in levels))
                if item.key != key:
                    item.set_lines(self._lines(e, levels, sign), key)
                item.show()
        self.update_readout()

    def _lines(self, e: Entry, levels: np.ndarray, sign: int) -> Lines:
        """The lines of one dataset and sign: from the cache, level by level, computing only the
        levels it does not hold."""

        def compute(missing: np.ndarray) -> list[Lines]:
            xa, ya = e.view.x_axis(e.dataset), e.view.y_axis(e.dataset)
            z = e.view.plane_data(e.dataset)
            out = contour_lines_by_level(sign * z, missing, (float(xa.ppm(0)), -xa.ppm_per_point),
                                         (float(ya.ppm(0)), -ya.ppm_per_point))  # fmt: skip
            ms = sum(p.seconds for p in out) * 1000
            n = sum(p.n_vertices for p in out)
            self.timing.record("contours", ms, n)
            log.debug("%s: contours %s, %.1f ms, %d levels, %d vertices", self.title,
                      e.dataset.name, ms, len(missing), n)  # fmt: skip
            return out

        if not len(levels):
            return EMPTY
        return self.hub.cache.levels((id(e.dataset), e.view.key(), sign), levels, compute)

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
            xs.extend(e.view.x_axis(e.dataset).limits)
            ys.extend(e.view.y_axis(e.dataset).limits)
        return (min(xs), max(xs)), (min(ys), max(ys))

    def full(self) -> None:
        lim = self.limits()
        if lim is not None:
            self.cause = "full"
            self.vb.setRange(xRange=lim[0], yRange=lim[1], padding=0)

    def expand(self) -> None:
        """Zoom to the box between the black and red crosshairs."""
        nx, ny = self.nuclei()
        ch = self.hub.workspace.crosshairs
        pts = [(ch.get(c, nx), ch.get(c, ny)) for c in CROSSHAIRS]
        if any(v is None for p in pts for v in p) or nx is None:
            self.statusBar().showMessage("place both crosshairs first", 3000)
            return
        (x0, y0), (x1, y1) = pts
        if x0 == x1 or y0 == y1:
            return
        self.cause = "zoom"
        self.vb.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)

    def nuclei(self) -> tuple[str | None, str | None]:
        if not self.entries:
            return None, None
        e = self.entries[0]
        xa, ya = e.view.x_axis(e.dataset), e.view.y_axis(e.dataset)
        return xa.nucleus or xa.label, ya.nucleus or ya.label

    def step_planes(self, n: int) -> None:
        changed = [e for e in self.entries
                   if e.view.plane_axis is not None and e.view.step(e.dataset, n)]  # fmt: skip
        if changed:
            self.cause = "plane"
            self.redraw_contours(changed)
            self._update_plane_controls()

    def _update_plane_controls(self) -> None:
        threes = [e for e in self.entries if e.view.plane_axis is not None]
        for name in ("plane_prev", "plane_next"):
            self.actions_[name].setVisible(bool(threes))
        if not threes:
            self.plane_label.setText("")
            return
        e = threes[0]
        ax = e.view.plane_axis_obj(e.dataset)
        self.plane_label.setText(f"  {ax.nucleus or ax.label} {e.view.plane_ppm(e.dataset):.2f} "
                                 f"ppm  ({e.view.plane + 1}/{ax.size})  ")  # fmt: skip

    # ------------------------------------------------------------------ crosshairs

    def place_crosshair(self, color: str, pos: QtCore.QPointF) -> None:
        nx, ny = self.nuclei()
        if nx is None:
            return
        self.hub.place_crosshair(color, {nx: pos.x(), ny: pos.y()})

    def update_crosshairs(self) -> None:
        nx, ny = self.nuclei()
        ch = self.hub.workspace.crosshairs
        for c, (v, h) in self.lines.items():
            for line, nucleus in ((v, nx), (h, ny)):
                p = None if nucleus is None else ch.get(c, nucleus)
                if p is None:
                    line.hide()
                else:
                    line.setValue(p)
                    line.show()
        self.update_readout()

    def update_readout(self) -> None:
        shown = [e for e in self.entries if e.settings.shown]
        if not shown:
            self.readout_label.setText("")
            return
        e = shown[0]
        nx, ny = self.nuclei()
        ch = self.hub.workspace.crosshairs
        values = {}
        for c in CROSSHAIRS:
            x, y = ch.get(c, nx), ch.get(c, ny)
            if x is not None and y is not None:
                values[c] = e.view.value_at(e.dataset, x, y)
        axes = (e.view.x_axis(e.dataset), e.view.y_axis(e.dataset))
        self.readout_label.setText(readout(ch, axes, values))

    # ------------------------------------------------------------------ timing

    def _painted(self, ms: float) -> None:
        self.timing.record(self.cause, ms, self.n_vertices)
        self.timing_label.setText(f"redraw {ms:.0f} ms")
        self._flush.start()

    def closeEvent(self, ev) -> None:  # noqa: N802
        self.timing.flush()
        self.hub.forget(self)
        super().closeEvent(ev)


class ContourTable(QtWidgets.QWidget):
    """Contour settings, one row per dataset of the window (docs/GUI.md, "Contour settings")."""

    COLUMNS = ("shown", "dataset", "+", "+ colour", "-", "- colour", "lowest (x noise)",
               "levels", "climb", "width", "planes through")  # fmt: skip

    def __init__(self, window: SpectrumWindow) -> None:
        super().__init__()
        self.window_ = window
        self.grid = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.grid.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.grid.verticalHeader().hide()
        buttons = QtWidgets.QHBoxLayout()
        for text, slot in (("Automatic levels", self._automatic),
                           ("Lower", lambda: window.do("levels_down")),
                           ("Higher", lambda: window.do("levels_up"))):  # fmt: skip
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            buttons.addWidget(b)
        buttons.addStretch(1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.grid)
        lay.addLayout(buttons)
        self._widgets: list[dict[str, QtWidgets.QWidget]] = []

    def _automatic(self) -> None:
        for e in self.window_.entries:
            e.settings.automatic()
        self.window_.cause = "levels"
        self.window_.redraw_contours()
        self.refresh()

    def rebuild(self) -> None:
        entries = self.window_.entries
        self.grid.setRowCount(0)  # deletes the old rows' widgets
        self.grid.setRowCount(len(entries))
        self._widgets = []
        for row, e in enumerate(entries):
            w: dict[str, QtWidgets.QWidget] = {}
            for name, col in (("shown", 0), ("pos", 2), ("neg", 4)):
                cb = QtWidgets.QCheckBox()
                cb.toggled.connect(lambda v, e=e, n=name: self._set(e, n, v))
                self.grid.setCellWidget(row, col, cb)
                w[name] = cb
            self.grid.setItem(row, 1, QtWidgets.QTableWidgetItem(e.dataset.name))
            for name, col in (("pos_color", 3), ("neg_color", 5)):
                b = QtWidgets.QPushButton()
                b.clicked.connect(lambda checked=False, e=e, n=name: self._pick_color(e, n))
                self.grid.setCellWidget(row, col, b)
                w[name] = b
            floor = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.05, maximum=1e6)
            floor.valueChanged.connect(lambda v, e=e: self._set(e, "floor", v))
            count = QtWidgets.QSpinBox(minimum=0, maximum=60)
            count.setSpecialValueText("to top")
            count.valueChanged.connect(lambda v, e=e: self._set(e, "count", v or None))
            climb = QtWidgets.QDoubleSpinBox(decimals=2, minimum=1.01, maximum=5.0,
                                             singleStep=0.05)  # fmt: skip
            climb.valueChanged.connect(lambda v, e=e: self._set(e, "climb", v))
            width = QtWidgets.QDoubleSpinBox(decimals=1, minimum=0.5, maximum=5.0, singleStep=0.5)
            width.valueChanged.connect(lambda v, e=e: self._set(e, "width", v))
            for name, col, wid in (("floor", 6, floor), ("count", 7, count), ("climb", 8, climb),
                                   ("width", 9, width)):  # fmt: skip
                self.grid.setCellWidget(row, col, wid)
                w[name] = wid
            if e.dataset.ndim == 3:
                combo = QtWidgets.QComboBox()
                for i, ax in enumerate(e.dataset.spectrum.axes):
                    combo.addItem(ax.nucleus or ax.label, i)
                combo.currentIndexChanged.connect(
                    lambda i, e=e, c=combo: self._set_plane_axis(e, c.itemData(i)))  # fmt: skip
                self.grid.setCellWidget(row, 10, combo)
                w["plane_axis"] = combo
            self._widgets.append(w)
        self.refresh()
        self.grid.resizeColumnsToContents()

    def refresh(self) -> None:
        """Show the current settings (after keys or buttons changed them)."""
        for e, w in zip(self.window_.entries, self._widgets, strict=True):
            s = e.settings
            values = {"shown": s.shown, "pos": s.positive, "neg": s.negative, "floor": s.floor,
                      "count": s.count or 0, "climb": s.climb, "width": s.width}  # fmt: skip
            for name, v in values.items():
                wid = w[name]
                wid.blockSignals(True)
                if isinstance(wid, QtWidgets.QCheckBox):
                    wid.setChecked(bool(v))
                else:
                    wid.setValue(v)
                wid.blockSignals(False)
            for name in ("pos_color", "neg_color"):
                color = getattr(s, name)
                w[name].setStyleSheet(f"background-color: {color}")
                w[name].setToolTip(color)
            if "plane_axis" in w:
                combo = w["plane_axis"]
                combo.blockSignals(True)
                combo.setCurrentIndex(combo.findData(e.view.plane_axis))
                combo.blockSignals(False)

    def _set(self, e: Entry, name: str, value) -> None:
        attr = {"pos": "positive", "neg": "negative"}.get(name, name)
        setattr(e.settings, attr, value)
        self.window_.cause = "levels"
        self.window_.redraw_contours([e])

    def _pick_color(self, e: Entry, name: str) -> None:
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(getattr(e.settings, name)), self)
        if c.isValid():
            setattr(e.settings, name, c.name())
            self.window_.redraw_contours([e])
            self.refresh()

    def _set_plane_axis(self, e: Entry, axis: int) -> None:
        e.view.set_plane_axis(e.dataset, axis)
        w = self.window_
        w.cause = "plane"
        w._update_axes()
        w.redraw_contours([e])
        w._update_plane_controls()
        w.full()
        w.update_crosshairs()
