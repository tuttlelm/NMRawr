# SPDX-License-Identifier: GPL-3.0-or-later
"""The main window of the viewer: the datasets and peak lists open, the Spectra windows,
sessions, the key layout and the log (docs/GUI.md, "Windows", "Sessions", "Peak lists").
Tracker review panels come later (step 4)."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from nmrtools.gui import session as sessions
from nmrtools.gui.keys import KEY_SETS, describe
from nmrtools.gui.model import Dataset
from nmrtools.gui.peaks import PEAKLIST_FILTER, save_dialog
from nmrtools.gui.session import DatasetRef, Session
from nmrtools.gui.spectra_window import Hub, SpectraWindow

log = logging.getLogger(__name__)

_FILTER = "Spectra (*.nv *.ft *.ft2 *.ft3 *.fid *.dat *.ucsf);;All files (*)"
_SESSION_FILTER = f"nmrtools sessions (*{sessions.SUFFIX});;All files (*)"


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
        self.session_path: Path | None = None  # the session last opened or saved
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
        self.windows.setToolTip("Double-click: bring the window to the front; F2 or right "
                                "click: rename it")  # fmt: skip
        self.windows.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.windows.customContextMenuRequested.connect(self._window_menu)
        rename = QtGui.QAction("Rename...", self.windows)
        rename.setShortcut(QtGui.QKeySequence(QtCore.Qt.Key.Key_F2))
        rename.setShortcutContext(QtCore.Qt.ShortcutContext.WidgetShortcut)
        rename.triggered.connect(lambda: self.rename_window())
        self.windows.addAction(rename)
        self.log_pane = LogPane()

        self.peaklists = QtWidgets.QTreeWidget()
        self.peaklists.setHeaderLabels(["peak list", "dimensions", "peaks", "file"])
        self.peaklists.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)  # fmt: skip
        self.peaklists.setRootIsDecorated(False)
        self.peaklists.setToolTip("Double-click: the list's peak table")
        self.peaklists.itemDoubleClicked.connect(lambda *_: self.show_tables())
        list_buttons = QtWidgets.QHBoxLayout()
        for text, slot in (("Open...", self.open_peaklists_dialog),
                           ("Add to window", self.add_lists_to_window),
                           ("Table", self.show_tables), ("Save...", self.save_peaklists),
                           ("Close", self.close_peaklists)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            list_buttons.addWidget(b)
        list_buttons.addStretch(1)

        left = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(left)
        lay.addWidget(QtWidgets.QLabel("Datasets"))
        lay.addWidget(self.datasets, 3)
        lay.addLayout(buttons)
        lay.addWidget(QtWidgets.QLabel("Peak lists"))
        lay.addWidget(self.peaklists, 2)
        lay.addLayout(list_buttons)
        lay.addWidget(QtWidgets.QLabel("Spectra windows"))
        lay.addWidget(self.windows, 1)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(left)
        split.addWidget(self.log_pane)
        split.setSizes([360, 160])
        self.setCentralWidget(split)

        self._make_menus()
        hub.windows_changed.connect(self._list_windows)
        hub.peaklists_changed.connect(self._list_peaklists)
        hub.peaklist_edited.connect(lambda pl: self._list_peaklists())

    def _make_menus(self) -> None:
        m = self.menuBar().addMenu("&File")
        act = m.addAction("&Open spectra...")
        act.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        act.triggered.connect(self.open_dialog)
        m.addAction("Open &peak lists...", self.open_peaklists_dialog)
        m.addSeparator()
        m.addAction("Open &session...", self.open_session_dialog)
        act = m.addAction("Save s&ession")
        act.setShortcut(QtGui.QKeySequence.StandardKey.Save)
        act.triggered.connect(lambda: self.save_session())
        m.addAction("Save session &as...", lambda: self.save_session(ask=True))
        m.addSeparator()
        m.addAction("&Quit", QtGui.QKeySequence.StandardKey.Quit, self.close)
        w = self.menuBar().addMenu("&Window")
        w.addAction("&New Spectra window", self.new_window)
        w.addAction("&Rename Spectra window...", lambda: self.rename_window())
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

    def new_window(self) -> SpectraWindow | None:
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

    # ------------------------------------------------------------------ peak lists

    def open_peaklists_dialog(self) -> None:
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Open peak lists", "", PEAKLIST_FILTER)  # fmt: skip
        if paths:
            self.hub.open_peaklists(paths, self)

    def _list_peaklists(self) -> None:
        self.peaklists.clear()
        for pl in self.hub.workspace.peaklists:
            dims = " x ".join(f"{d.name} ({d.nucleus or '?'})" for d in pl.dims)
            name = pl.name + (" *" if self.hub.is_modified(pl) else "")
            item = QtWidgets.QTreeWidgetItem([name, dims, str(len(pl.peaks)),
                                              pl.path or "not saved yet"])  # fmt: skip
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, pl.name)
            if pl.table is None:
                item.setToolTip(0, "no 1H and heteronucleus pair: shown, but not for the "
                                   "comparisons")  # fmt: skip
            self.peaklists.addTopLevelItem(item)
        for i in range(4):
            self.peaklists.resizeColumnToContents(i)

    def selected_lists(self):
        names = [i.data(0, QtCore.Qt.ItemDataRole.UserRole)
                 for i in self.peaklists.selectedItems()]  # fmt: skip
        return [self.hub.workspace.peaklist(n) for n in names]

    def choose_window(self, title: str) -> SpectraWindow | None:
        """The only Spectra window, or one chosen from those open; None if none is."""
        if len(self.hub.windows) == 1:
            return self.hub.windows[0]
        if not self.hub.windows:
            return None
        names = [w.title for w in self.hub.windows]
        name, ok = QtWidgets.QInputDialog.getItem(self, title, "window", names, 0, False)
        return self.hub.windows[names.index(name)] if ok else None

    def add_lists_to_window(self) -> None:
        chosen = self.selected_lists()
        if not chosen or not self.hub.windows:
            self.statusBar().showMessage("select peak lists and open a window first", 3000)
            return
        w = self.choose_window("Add peak lists to window")
        if w is not None:
            for pl in chosen:
                w.add_peaklist(pl)
            w.raise_()

    def show_tables(self) -> None:
        for pl in self.selected_lists():
            self.hub.show_table(pl)

    def save_peaklists(self) -> None:
        """Save each list selected (as ``.xpk``, by default under a new name)."""
        chosen = self.selected_lists()
        if not chosen:
            self.statusBar().showMessage("select peak lists first", 3000)
        for pl in chosen:
            save_dialog(self, self.hub, pl)

    def close_peaklists(self) -> None:
        for pl in self.selected_lists():
            if self.hub.is_modified(pl) and not self._discard([pl], "Close"):
                continue
            self.hub.close_peaklist(pl)

    def _discard(self, lists, verb: str) -> bool:
        """Whether to go on and lose the unsaved changes of ``lists`` (asks)."""
        names = ", ".join(pl.name for pl in lists)
        answer = QtWidgets.QMessageBox.question(
            self, verb, f"Unsaved changes in: {names}. {verb} anyway and lose them?",
            QtWidgets.QMessageBox.StandardButton.Discard
            | QtWidgets.QMessageBox.StandardButton.Cancel)  # fmt: skip
        return answer == QtWidgets.QMessageBox.StandardButton.Discard

    # ------------------------------------------------------------------ sessions

    def save_session(self, ask: bool = False) -> Path | None:
        """Save the open windows as a session: to the session last opened or saved, else (or
        with ``ask``) to a file chosen."""
        if not self.hub.windows:
            self.statusBar().showMessage("no Spectra windows to save", 3000)
            return None
        try:
            session = self.hub.session()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Save session", f"{exc}\n\nSave them first "
                                          "(Peak lists, Save...).")  # fmt: skip
            return None
        shown = {id(e.peaklist) for w in self.hub.windows for e in w.peak_entries}
        unsaved = [pl.name for pl in self.hub.workspace.peaklists
                   if id(pl) in shown and self.hub.is_modified(pl)]  # fmt: skip
        if unsaved:
            self.statusBar().showMessage(
                "the session refers to the lists' files as last saved; unsaved changes in "
                + ", ".join(unsaved), 8000)  # fmt: skip
        path = self.session_path
        if ask or path is None:
            start = str(path) if path else ""
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save session", start, _SESSION_FILTER)  # fmt: skip
            if not chosen:
                return None
            path = Path(chosen)
        try:
            path = sessions.save(session, path)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Save session", f"{path}\n\n{exc}")
            return None
        self.session_path = path
        self._show_session()
        self.statusBar().showMessage(f"session saved: {path}", 4000)
        return path

    def open_session_dialog(self) -> None:
        start = str(self.session_path.parent) if self.session_path else ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open session", start, _SESSION_FILTER)  # fmt: skip
        if path:
            self.open_session(path)

    def open_session(self, path: str | Path) -> list[SpectraWindow]:
        """Open the session in ``path``, closing the Spectra windows open now (after asking).
        Datasets whose files are not found can be located; one located moves the others the
        same way where they are found there."""
        path = Path(path)
        try:
            session = sessions.load(path)
        except (OSError, ValueError) as exc:
            log.error("%s: cannot be opened as a session: %s", path, exc)
            QtWidgets.QMessageBox.warning(self, "Open session", f"{path}\n\n{exc}")
            return []
        if self.hub.windows and not self._confirm_close():
            return []
        for w in list(self.hub.windows):
            w.close()
        self._locate_missing(session, path)
        windows = self.hub.restore(session)
        self.session_path = path
        self._list_datasets()
        self._list_peaklists()
        self._show_session()
        left = [session.files[i].name for i in session.missing]
        if left:
            msg = f"not found, left out: {', '.join(left)}"
            log.warning("session %s: %s", path.name, msg)
            self.statusBar().showMessage(msg, 8000)
        for w in windows:
            w.show()
        return windows

    def _confirm_close(self) -> bool:
        n = len(self.hub.windows)
        answer = QtWidgets.QMessageBox.question(
            self, "Open session",
            f"Opening a session closes the {n} Spectra window{'s' if n > 1 else ''} open now.",
            QtWidgets.QMessageBox.StandardButton.Ok | QtWidgets.QMessageBox.StandardButton.Cancel,
        )  # fmt: skip
        return answer == QtWidgets.QMessageBox.StandardButton.Ok

    def _locate_missing(self, session: Session, path: Path) -> None:
        """Ask for each dataset not found; skipping one leaves it out."""
        asked = set()
        while True:
            todo = [i for i in session.missing if i not in asked]
            if not todo:
                return
            i = todo[0]
            asked.add(i)
            chosen = self.ask_locate(session.files[i], path.parent)
            if chosen:
                found = sessions.relocate(session, i, chosen)
                for j in found:
                    log.info("session: %s found at %s", session.files[j].name,
                             session.files[j].path)  # fmt: skip

    def ask_locate(self, ref: DatasetRef, folder: Path) -> str | None:
        """The file chosen for a dataset or peak list not found, or None to leave it out."""
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, f"Locate {ref.name} (was {ref.absolute or ref.stored}); Cancel leaves it out",
            str(folder), "All files (*)")  # fmt: skip
        return chosen or None

    def _show_session(self) -> None:
        name = self.session_path.name if self.session_path else ""
        self.setWindowTitle(f"nmrtools: {name}" if name else "nmrtools")

    def _list_windows(self) -> None:
        row = self.windows.currentRow()
        self.windows.clear()
        for w in self.hub.windows:
            self.windows.addItem(QtWidgets.QListWidgetItem(w.windowIcon(), w.windowTitle()))
        if 0 <= row < self.windows.count():
            self.windows.setCurrentRow(row)

    def _window_menu(self, pos: QtCore.QPoint) -> None:
        item = self.windows.itemAt(pos)
        if item is None:
            return
        w = self.hub.windows[self.windows.row(item)]
        menu = QtWidgets.QMenu(self)
        menu.addAction("Rename...", lambda: self.rename_window(w))
        menu.exec(self.windows.mapToGlobal(pos))

    def rename_window(self, window: SpectraWindow | None = None) -> None:
        """Ask for a new name for ``window`` (default: the one selected in the list, or the
        only one open)."""
        if window is None:
            row = self.windows.currentRow()
            if 0 <= row < len(self.hub.windows):
                window = self.hub.windows[row]
            elif len(self.hub.windows) == 1:
                window = self.hub.windows[0]
            else:
                self.statusBar().showMessage("select a Spectra window in the list first", 3000)
                return
        name, ok = QtWidgets.QInputDialog.getText(
            self, "Rename", f"Name (empty: Spectra {window.number})", text=window.name)
        if ok:
            window.rename(name)

    def _raise_window(self, item) -> None:
        w = self.hub.windows[self.windows.row(item)]
        w.show()
        w.raise_()
        w.activateWindow()

    def show_keys(self) -> None:
        text = "\n".join(f"{keys:28s} {what}" for keys, what in describe(self.hub.keymap))
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(f"Keys ({self.hub.keys})")
        box.setText("Spectra window keys. Mouse: left click black crosshair, middle click "
                    "(or Alt/Option + left) red; scroll moves the lowest contour level "
                    "(away from you: out of the noise), Shift + scroll pans, Ctrl + scroll "
                    "zooms, Alt/Option + scroll steps planes. The Settings button shows the "
                    "contour and view settings (axes, ranges, planes or a stack of "
                    "them) and the peak lists. Selection mode (M): click, box or Ctrl to "
                    "select peaks, Shift + drag to move them; P picks a peak, A adds one at "
                    "the black crosshair, R re-centres, Del deletes, Ctrl+Z undoes.")  # fmt: skip
        box.setDetailedText(text)
        box.exec()

    def closeEvent(self, ev) -> None:  # noqa: N802
        unsaved = [pl for pl in self.hub.workspace.peaklists if self.hub.is_modified(pl)
                   and len(pl.peaks)]  # fmt: skip
        if unsaved and not self._discard(unsaved, "Quit"):
            ev.ignore()
            return
        for w in list(self.hub.windows) + list(self.hub.tables):
            w.close()
        self.log_pane.detach()
        super().closeEvent(ev)
