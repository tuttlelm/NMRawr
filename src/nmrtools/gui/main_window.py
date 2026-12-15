# SPDX-License-Identifier: GPL-3.0-or-later
"""The main window of the viewer: the datasets open, the spectrum windows, the key layout and
the log (docs/GUI.md, "Windows"). Tracker review panels come later (step 4)."""

from __future__ import annotations

import logging

from PySide6 import QtCore, QtGui, QtWidgets

from nmrtools.gui.keys import KEY_SETS, describe
from nmrtools.gui.model import Dataset
from nmrtools.gui.spectrum_window import Hub, SpectrumWindow

log = logging.getLogger(__name__)

_FILTER = "Spectra (*.nv *.ft *.ft2 *.ft3 *.fid *.dat *.ucsf);;All files (*)"


class LogPane(QtWidgets.QPlainTextEdit):
    """The viewer's log (INFO and above from nmrtools), so redraw times can be read without a
    terminal."""

    class _Handler(logging.Handler):
        def __init__(self, pane: LogPane) -> None:
            super().__init__(logging.INFO)
            self.pane = pane
            self.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))

        def emit(self, record: logging.LogRecord) -> None:
            try:
                self.pane.appendPlainText(self.format(record))
            except RuntimeError:  # the pane is gone (window closed)
                pass

    def __init__(self) -> None:
        super().__init__()
        self.setReadOnly(True)
        self.setMaximumBlockCount(5000)
        self.handler = self._Handler(self)
        logger = logging.getLogger("nmrtools")
        logger.addHandler(self.handler)
        if logger.getEffectiveLevel() > logging.INFO:
            logger.setLevel(logging.INFO)

    def detach(self) -> None:
        logging.getLogger("nmrtools").removeHandler(self.handler)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, hub: Hub) -> None:
        super().__init__()
        self.hub = hub
        self.setWindowTitle("nmrtools")
        self.resize(760, 520)

        self.datasets = QtWidgets.QTreeWidget()
        self.datasets.setHeaderLabels(["dataset", "axes", "noise", "file"])
        self.datasets.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)  # fmt: skip
        self.datasets.setRootIsDecorated(False)
        self.datasets.itemDoubleClicked.connect(lambda *_: self.new_window())

        buttons = QtWidgets.QHBoxLayout()
        for text, slot in (("Open...", self.open_dialog), ("New window", self.new_window),
                           ("Add to window", self.add_to_window)):  # fmt: skip
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        buttons.addStretch(1)
        self.windows = QtWidgets.QListWidget()
        self.windows.itemDoubleClicked.connect(self._raise_window)
        self.log_pane = LogPane()

        left = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(left)
        lay.addWidget(QtWidgets.QLabel("Datasets"))
        lay.addWidget(self.datasets, 3)
        lay.addLayout(buttons)
        lay.addWidget(QtWidgets.QLabel("Spectrum windows"))
        lay.addWidget(self.windows, 1)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(left)
        split.addWidget(self.log_pane)
        split.setSizes([360, 160])
        self.setCentralWidget(split)

        self._make_menus()
        hub.windows_changed.connect(self._list_windows)

    def _make_menus(self) -> None:
        m = self.menuBar().addMenu("&File")
        act = m.addAction("&Open spectra...")
        act.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        act.triggered.connect(self.open_dialog)
        m.addAction("&Quit", QtGui.QKeySequence.StandardKey.Quit, self.close)
        w = self.menuBar().addMenu("&Window")
        w.addAction("&New spectrum window", self.new_window)
        keys = self.menuBar().addMenu("&Keys")
        group = QtGui.QActionGroup(self)
        for name in KEY_SETS:
            a = keys.addAction(name)
            a.setCheckable(True)
            a.setChecked(name == self.hub.keys)
            a.triggered.connect(lambda checked=False, n=name: self.hub.set_keys(n))
            group.addAction(a)
        keys.addSeparator()
        keys.addAction("Show keys...", self.show_keys)

    def open_paths(self, paths) -> list[Dataset]:
        opened = []
        for p in paths:
            try:
                opened.append(self.hub.workspace.open(p))
            except Exception as exc:  # noqa: BLE001 (any reader error is shown, not fatal)
                log.error("%s: cannot be read: %s", p, exc)
                QtWidgets.QMessageBox.warning(self, "Open", f"{p}\n\ncannot be read: {exc}")
        self._list_datasets()
        return opened

    def open_dialog(self) -> None:
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Open spectra", "", _FILTER)
        if paths:
            self.open_paths(paths)

    def _list_datasets(self) -> None:
        self.datasets.clear()
        for d in self.hub.workspace.datasets:
            item = QtWidgets.QTreeWidgetItem([d.name, d.describe(), f"{d.noise:.3g}", d.path])
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, d.name)
            self.datasets.addTopLevelItem(item)
        for i in range(4):
            self.datasets.resizeColumnToContents(i)

    def selected(self) -> list[Dataset]:
        names = [i.data(0, QtCore.Qt.ItemDataRole.UserRole) for i in self.datasets.selectedItems()]
        return [self.hub.workspace.by_name(n) for n in names]

    def new_window(self) -> SpectrumWindow | None:
        chosen = self.selected()
        if not chosen:
            self.statusBar().showMessage("select datasets first", 3000)
            return None
        w = self.hub.new_window(chosen)
        w.show()
        return w

    def add_to_window(self) -> None:
        chosen = self.selected()
        if not chosen or not self.hub.windows:
            self.statusBar().showMessage("select datasets and open a window first", 3000)
            return
        names = [w.title for w in self.hub.windows]
        name, ok = QtWidgets.QInputDialog.getItem(self, "Add to window", "window", names, 0, False)
        if ok:
            w = self.hub.windows[names.index(name)]
            for d in chosen:
                w.add_dataset(d)
            w.raise_()

    def _list_windows(self) -> None:
        self.windows.clear()
        for w in self.hub.windows:
            self.windows.addItem(w.windowTitle())

    def _raise_window(self, item) -> None:
        w = self.hub.windows[self.windows.row(item)]
        w.show()
        w.raise_()
        w.activateWindow()

    def show_keys(self) -> None:
        text = "\n".join(f"{keys:28s} {what}" for keys, what in describe(self.hub.keymap))
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(f"Keys ({self.hub.keys})")
        box.setText("Spectrum window keys. Mouse: left click black crosshair, middle click "
                    "(or Alt/Option + left) red; scroll moves the lowest contour level "
                    "(away from you: out of the noise), Shift + scroll pans, Ctrl + scroll "
                    "zooms, Alt/Option + scroll steps planes. The Settings button shows the "
                    "contour and view settings (axes, ranges, planes or a stack of "
                    "them).")  # fmt: skip
        box.setDetailedText(text)
        box.exec()

    def closeEvent(self, ev) -> None:  # noqa: N802
        for w in list(self.hub.windows):
            w.close()
        self.log_pane.detach()
        super().closeEvent(ev)
