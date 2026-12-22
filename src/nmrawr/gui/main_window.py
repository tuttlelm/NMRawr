# SPDX-License-Identifier: GPL-3.0-or-later
"""The main window of the viewer: the datasets and peak lists open, the Spectra windows,
sessions, the key layout and the log (docs/GUI.md, "Windows", "Sessions", "Peak lists"). The
lists are panels that can be resized, floated as windows of their own and docked again. A
series belongs to a Spectra window (its analysis flyout, `analysis`)."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from nmrawr.gui import session as sessions
from nmrawr.gui.analysis import SERIES_FILTER
from nmrawr.gui.keys import KEY_SETS, describe
from nmrawr.gui.model import Dataset
from nmrawr.gui.peaks import PEAKLIST_FILTER, save_dialog, save_to
from nmrawr.gui.session import DatasetRef, Session
from nmrawr.gui.spectra_window import Hub, SpectraWindow
from nmrawr.series import Series

log = logging.getLogger(__name__)

_FILTER = "Spectra (*.nv *.ft *.ft2 *.ft3 *.fid *.dat *.ucsf);;All files (*)"
_SESSION_FILTER = f"NMRawr sessions (*{sessions.SUFFIX});;All files (*)"
RECENT_MAX = 10  # sessions in File, Open recent
# what a session holds that is looking around, not work: changing it alone leaves the session
# saved (no question on closing)
_VIEW_ONLY = ("view", "geometry", "local_crosshairs", "settings_shown", "settings_tab", "mode")


class LogPane(QtWidgets.QPlainTextEdit):
    """The viewer's log (INFO and above from nmrawr), so redraw times can be read without a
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
        logger = logging.getLogger("nmrawr")
        logger.addHandler(self.handler)
        if logger.getEffectiveLevel() > logging.INFO:
            logger.setLevel(logging.INFO)

    def detach(self) -> None:
        logging.getLogger("nmrawr").removeHandler(self.handler)


class UnsavedDialog(QtWidgets.QDialog):
    """What to save before ``verb`` (quitting, opening a session): a box per item, the session
    and each peak list, all selected to start, so each is saved or not on its own (owner, 16
    Dec 2026: they are separate choices). "Save selected and quit" (or "... and open") saves
    those selected; "Quit without saving" ("Open without saving") none."""

    def __init__(self, parent, verb: str, session: bool, session_name: str, lists: list) -> None:
        super().__init__(parent)
        self.setWindowTitle(verb)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel("Unsaved:"))
        self.session_box: QtWidgets.QCheckBox | None = None
        if session:
            self.session_box = QtWidgets.QCheckBox(
                f"session {session_name} (changed since it was saved)" if session_name
                else "the Spectra windows as a session (never saved)")  # fmt: skip
            self.session_box.setChecked(True)
            lay.addWidget(self.session_box)
        self.list_boxes: list[tuple[object, QtWidgets.QCheckBox]] = []
        for pl in lists:
            if isinstance(pl, Series):
                box = QtWidgets.QCheckBox(f"series {pl.name}")
                box.setToolTip(f"to {pl.path}" if pl.path else "asks where (no file yet)")
            else:
                box = QtWidgets.QCheckBox(f"peak list {pl.name}")
                box.setToolTip(f"to {pl.path} (the old file kept as .bak)"
                               if pl.path and Path(pl.path).suffix.lower() == ".xpk"
                               else "asks where (no .xpk file yet)")  # fmt: skip
            box.setChecked(True)
            lay.addWidget(box)
            self.list_boxes.append((pl, box))
        lay.addWidget(QtWidgets.QLabel("Items not selected are not saved; their changes are "
                                       "lost."))  # fmt: skip
        buttons = QtWidgets.QDialogButtonBox()
        role = QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
        action = "quit" if verb == "Quit" else "open"
        self.save_button = buttons.addButton(f"Save selected and {action}", role)
        self.discard_button = buttons.addButton(f"{action.capitalize()} without saving", role)
        self.cancel_button = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.save_button.setDefault(True)
        self._clicked = None
        buttons.clicked.connect(self._click)
        lay.addWidget(buttons)

    def _click(self, button) -> None:
        self._clicked = button
        self.accept()

    def choice(self) -> tuple[bool, list] | None:
        """(save the session, peak lists to save); None for Cancel (or the dialog closed)."""
        if self._clicked is self.discard_button:
            return False, []
        if self._clicked is not self.save_button:
            return None
        return (self.session_box is not None and self.session_box.isChecked(),
                [pl for pl, box in self.list_boxes if box.isChecked()])


class MainWindow(QtWidgets.QMainWindow):
    """``settings``: where the recent sessions are kept between runs (the program's
    ``QSettings``); without it they are kept for this run only (tests)."""

    def __init__(self, hub: Hub, settings: QtCore.QSettings | None = None) -> None:
        super().__init__()
        self.hub = hub
        self.session_path: Path | None = None  # the session last opened or saved
        self._saved_state: object = None  # `_session_state` when last opened or saved
        self._settings = settings
        self.recent: list[str] = self._read_recent()
        self.setWindowTitle("NMRawr")
        self.resize(760, 700)

        self.datasets = QtWidgets.QTreeWidget()
        self._dataset_items: dict[int, QtWidgets.QTreeWidgetItem] = {}
        self.datasets.setHeaderLabels(["dataset", "axes", "noise", "file"])
        self.datasets.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)  # fmt: skip
        self.datasets.setRootIsDecorated(False)
        self.datasets.itemDoubleClicked.connect(lambda *_: self.new_window())

        self.windows = QtWidgets.QListWidget()
        self.windows.itemDoubleClicked.connect(self._raise_window)
        self.windows.setToolTip("Double-click: bring the window to the front; F2: rename it")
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

        # each section: its list, and the buttons for it inside its frame, the same actions
        # on a right click in the list
        sections = (
            ("Datasets", self.datasets, 3, (
                ("Open...", self.open_dialog, "Read spectra"),
                ("New window", self.new_window, "A Spectra window with the datasets selected"),
                ("Add to window", self.add_to_window,
                 "Add the datasets selected to a Spectra window"),
            )),
            ("Peak lists", self.peaklists, 2, (
                ("Open...", self.open_peaklists_dialog, "Read peak lists"),
                ("Add to window", self.add_lists_to_window,
                 "Show the lists selected in a Spectra window"),
                ("Table", self.show_tables, "The peak table of each list selected"),
                ("Save...", self.save_peaklists, "Save each list selected as .xpk"),
                ("Reload", self.reload_peaklists,
                 "Read the files of the lists selected again"),
                ("Close", self.close_peaklists, "Close the lists selected"),
            )),
            ("Spectra windows", self.windows, 1, (
                ("Show", self.show_window, "Bring the window selected to the front"),
                ("Rename...", lambda: self.rename_window(), "Rename the window selected (F2)"),
                ("Save as session...", lambda: self.save_window(),
                 "Save the window selected on its own as a session"),
                ("Close", self.close_window, "Close the window selected"),
            )),
        )  # fmt: skip
        # each section a panel (owner, 16 Dec 2026: the dataset list's fixed height hid what
        # was open): stacked at the top, the border between two dragged to resize them, and
        # each can be floated as a window of its own (as tall as wanted) and docked again
        self.setDockNestingEnabled(True)
        self.setStyleSheet("QMainWindow::separator { background: #c4c9cf; width: 6px; "
                           "height: 6px; } QMainWindow::separator:hover { background: #7f8a96; }")
        self.docks: dict[str, QtWidgets.QDockWidget] = {}
        for title, view, _stretch, actions in sections:
            box = QtWidgets.QWidget()
            inner = QtWidgets.QVBoxLayout(box)
            inner.setContentsMargins(6, 2, 6, 6)
            inner.addWidget(view, 1)
            row = QtWidgets.QHBoxLayout()
            for text, slot, tip in actions:
                b = QtWidgets.QPushButton(text)
                b.setToolTip(tip)
                b.clicked.connect(slot)
                row.addWidget(b)
            row.addStretch(1)
            inner.addLayout(row)
            dock = QtWidgets.QDockWidget(title, self)
            dock.setObjectName(title)
            dock.setWidget(box)
            dock.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable
                             | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable)
            dock.setToolTip("Drag the border below to resize; double-click the title (or its "
                            "button) to float it as its own window, and again to dock it")
            self.addDockWidget(QtCore.Qt.DockWidgetArea.TopDockWidgetArea, dock,
                               QtCore.Qt.Orientation.Vertical)  # fmt: skip
            self.docks[title] = dock
            view.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
            view.customContextMenuRequested.connect(
                lambda pos, v=view, a=actions: self._section_menu(v, a, pos))  # fmt: skip
        self.resizeDocks(list(self.docks.values()), [s * 100 for *_, s, _ in sections],
                         QtCore.Qt.Orientation.Vertical)  # fmt: skip
        self.setCentralWidget(self.log_pane)

        self._make_menus()
        hub.windows_changed.connect(self._list_windows)
        hub.peaklists_changed.connect(self._list_peaklists)
        hub.datasets_changed.connect(self._list_datasets)
        hub.dataset_read.connect(self._dataset_read)
        hub.peaklist_edited.connect(lambda pl: self._list_peaklists())
        self._disk_due: list[tuple[str, str]] = []  # files changed on disk, to ask about
        self._asking_disk = False
        hub.files.changed.connect(self._file_changed)

    def _make_menus(self) -> None:
        m = self.menuBar().addMenu("&File")
        act = m.addAction("&Open spectra...")
        act.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        act.triggered.connect(self.open_dialog)
        m.addAction("Open &peak lists...", self.open_peaklists_dialog)
        act = m.addAction("Open se&ries...", self.open_series_dialog)
        act.setToolTip("A series file in a new Spectra window")
        m.addSeparator()
        m.addAction("Open &session...", self.open_session_dialog)
        self.recent_menu = m.addMenu("Open &recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self._fill_recent()
        act = m.addAction("&Add session...", self.add_session_dialog)
        act.setToolTip("Open a session's windows beside those open (a window saved on its own "
                       "too)")  # fmt: skip
        act = m.addAction("Save s&ession")
        act.setShortcut(QtGui.QKeySequence.StandardKey.Save)
        act.triggered.connect(lambda: self.save_session())
        m.addAction("Save session &as...", lambda: self.save_session(ask=True))
        m.addSeparator()
        m.addAction("&Quit", QtGui.QKeySequence.StandardKey.Quit, self.close)
        w = self.menuBar().addMenu("&Window")
        w.addAction("&New Spectra window", self.new_window)
        w.addAction("&Rename Spectra window...", lambda: self.rename_window())
        w.addAction("&Save Spectra window as session...", lambda: self.save_window())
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
        opened, failed = [], []
        for p in paths:
            try:
                opened.append(self.hub.workspace.open(p))
            except Exception as exc:  # noqa: BLE001 (any reader error is shown, not fatal)
                log.error("%s: cannot be read: %s", p, exc)
                failed.append(f"{p}: {exc}")
        self._list_datasets()
        if failed:  # one message for all of them (hundreds of files may be opened at once)
            more = f"\n... and {len(failed) - 10} more (see the log)" if len(failed) > 10 else ""
            QtWidgets.QMessageBox.warning(self, "Open", f"{len(failed)} cannot be read:\n\n"
                                          + "\n".join(failed[:10]) + more)  # fmt: skip
        return opened

    def open_dialog(self) -> None:
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Open spectra", "", _FILTER)
        if paths:
            self.open_paths(paths)

    def _list_datasets(self) -> None:
        self.datasets.clear()
        self._dataset_items = {}
        for d in self.hub.workspace.datasets:
            item = QtWidgets.QTreeWidgetItem([d.name, d.describe(), "", d.path])
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, d.name)
            self._show_noise(item, d)
            self.datasets.addTopLevelItem(item)
            self._dataset_items[id(d)] = item
        for i in range(4):
            self.datasets.resizeColumnToContents(i)

    @staticmethod
    def _show_noise(item: QtWidgets.QTreeWidgetItem, d: Dataset) -> None:
        """The noise once known (a dataset is read when first drawn)."""
        if d.error:
            item.setText(2, "cannot be read")
            item.setToolTip(2, d.error)
        elif d.noise_known:
            item.setText(2, f"{d.noise:.3g}")
            item.setToolTip(2, "")
        else:
            item.setText(2, "")
            item.setToolTip(2, "not read yet: read when first shown")

    def _dataset_read(self, d: Dataset) -> None:
        item = self._dataset_items.get(id(d))
        if item is not None:
            self._show_noise(item, d)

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
            w.add_datasets(chosen)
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
            disk = self.hub.files.state(pl.path) if pl.path else ""
            note = {"changed": "  (changed on disk)", "removed": "  (not on disk)"}.get(disk, "")
            item = QtWidgets.QTreeWidgetItem([name, dims, str(len(pl.peaks)),
                                              (pl.path or "not saved yet") + note])  # fmt: skip
            if disk == "changed":
                item.setToolTip(3, "changed by another program since it was read or saved "
                                   "here: Reload reads it again; saving over it asks first")
            elif disk == "removed":
                item.setToolTip(3, "deleted or moved by another program since it was read or "
                                   "saved here")  # fmt: skip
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
        """Save each list selected (NEF, ``.xpk`` or Sparky, by default under a new name)."""
        chosen = self.selected_lists()
        if not chosen:
            self.statusBar().showMessage("select peak lists first", 3000)
        for pl in chosen:
            save_dialog(self, self.hub, pl)

    def reload_peaklists(self) -> None:
        """Read the files of the lists selected again (unsaved changes asked about first)."""
        chosen = self.selected_lists()
        if not chosen:
            self.statusBar().showMessage("select peak lists first", 3000)
        paths = list(dict.fromkeys(self.hub.files.key(pl.path) for pl in chosen if pl.path))
        for path in paths:
            lists = self.hub.lists_of_file(path)
            unsaved = [pl for pl in lists if self.hub.is_modified(pl)]
            if unsaved and not self._discard(unsaved, "Reload"):
                continue
            self.reload_file(path)

    def reload_file(self, path: str) -> bool:
        """Read ``path`` again into the lists open from it (`Hub.reload_peaklists`)."""
        try:
            lists = self.hub.reload_peaklists(path)
        except Exception as exc:  # noqa: BLE001 (any reader error is shown, not fatal)
            log.error("%s: cannot be reloaded: %s", path, exc)
            QtWidgets.QMessageBox.warning(self, "Reload peak list", f"{path}\n\n{exc}")
            return False
        self.statusBar().showMessage(
            f"reloaded {', '.join(pl.name for pl in lists)} from {Path(path).name}", 6000)
        return True

    def _file_changed(self, path: str, what: str) -> None:
        """Another program changed (or removed) ``path``, the file of open lists: ask whether
        to reload it, one file at a time."""
        if (path, what) not in self._disk_due:
            self._disk_due.append((path, what))
        if self._asking_disk:
            return
        self._asking_disk = True
        try:
            while self._disk_due:
                self._offer_reload(*self._disk_due.pop(0))
        finally:
            self._asking_disk = False
        self._list_peaklists()

    def _offer_reload(self, path: str, what: str) -> None:
        lists = self.hub.lists_of_file(path)
        if not lists or self.hub.files.state(path) != what:  # closed, or back as it was
            return
        names = ", ".join(pl.name for pl in lists)
        if what == "removed":
            log.warning("%s (%s): deleted or moved by another program", path, names)
            self.statusBar().showMessage(
                f"{Path(path).name} ({names}) was deleted or moved by another program", 10000)
            return
        if self.ask_reload(path, lists):
            self.reload_file(path)
        else:
            self.hub.files.keep(path)
            log.info("%s: changed on disk, not reloaded (%s kept as it is here)", path, names)

    def ask_reload(self, path: str, lists: list) -> bool:
        """Whether to reload ``path``, changed by another program, into ``lists``."""
        unsaved = [pl.name for pl in lists if self.hub.is_modified(pl)]
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        box.setWindowTitle("Peak list changed on disk")
        box.setText(f"{Path(path).name} ({', '.join(pl.name for pl in lists)}) was changed by "
                    "another program since it was read or saved here. Reload it?")  # fmt: skip
        box.setInformativeText(
            (f"Reloading loses the changes made here and not saved to {', '.join(unsaved)} "
             "(Undo brings them back). " if unsaved else "")
            + "Keeping this version leaves the list as it is here; saving over the file then "
            "asks first.")  # fmt: skip
        reload = box.addButton("Reload", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        keep = box.addButton("Keep this version", QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep if unsaved else reload)
        box.exec()
        return box.clickedButton() is reload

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
        self._saved_state = self._session_state()
        self.add_recent(path)
        self._show_session()
        self.statusBar().showMessage(f"session saved: {path}", 4000)
        return path

    def save_window(self, window: SpectraWindow | None = None) -> Path | None:
        """Save ``window`` (default: the one selected in the list) on its own, as a session of
        one window: opened (Open session) it is a session of its own; added (Add session), it
        joins the windows open. The session open stays as it is."""
        window = window or self._chosen_window()
        if window is None:
            return None
        try:
            session = self.hub.session([window])
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Save window", f"{exc}\n\nSave them first "
                                          "(Peak lists, Save...).")  # fmt: skip
            return None
        folder = self.session_path.parent if self.session_path else Path()
        start = folder / f"{window.title.replace(' ', '_')}{sessions.SUFFIX}"
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Save {window.title} as a session", str(start), _SESSION_FILTER)  # fmt: skip
        if not chosen:
            return None
        try:
            path = sessions.save(session, chosen)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Save window", f"{chosen}\n\n{exc}")
            return None
        self.add_recent(path)
        self.statusBar().showMessage(f"{window.title} saved: {path}", 4000)
        return path

    def add_session_dialog(self) -> None:
        start = str(self.session_path.parent) if self.session_path else ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Add session", start, _SESSION_FILTER)  # fmt: skip
        if path:
            self.add_session(path)

    def add_session(self, path: str | Path) -> list[SpectraWindow]:
        """Open the windows of the session in ``path`` beside those open (`Hub.restore` with
        ``add``): datasets and peak lists open already are used as they are. The session open
        stays the one saved to, now changed; with no windows open this is Open session."""
        if not self.hub.windows:
            return self.open_session(path)
        path = Path(path)
        try:
            session = sessions.load(path)
        except (OSError, ValueError) as exc:
            log.error("%s: cannot be opened as a session: %s", path, exc)
            QtWidgets.QMessageBox.warning(self, "Add session", f"{path}\n\n{exc}")
            return []
        self._locate_missing(session, path)
        windows = self.hub.restore(session, add=True)
        self.add_recent(path)
        self._list_datasets()
        self._list_peaklists()
        self._report_missing(session, path)
        log.info("added %s: %d window%s", path.name, len(windows), "s" * (len(windows) != 1))
        for w in windows:
            w.show()
        return windows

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
        if not self.may_close_session("Open session"):
            return []
        for w in list(self.hub.windows):
            w.close()
        self._locate_missing(session, path)
        windows = self.hub.restore(session)
        self.session_path = path
        self._saved_state = self._session_state()
        self.add_recent(path)
        self._list_datasets()
        self._list_peaklists()
        self._show_session()
        self._report_missing(session, path)
        for w in windows:
            w.show()
        return windows

    def _session_state(self) -> object:
        """What saving the session now would keep, less the view (`_VIEW_ONLY`, the crosshairs,
        the planes shown): compared with the state when last opened or saved. None with no
        Spectra windows; a new object (unequal to any) when the windows cannot be saved."""
        if not self.hub.windows:
            return None
        try:
            state = dataclasses.asdict(self.hub.session())
        except (ValueError, KeyError):  # data not from a file, or not in the workspace
            return object()
        state.pop("crosshairs", None)
        for w in state["windows"]:
            for key in _VIEW_ONLY:
                w.pop(key, None)
            if w.get("axes"):
                w["axes"].pop("z_range", None)
        return state

    @property
    def session_unsaved(self) -> bool:
        """Whether the Spectra windows hold work not saved as a session: windows never saved,
        or changed since the session was opened or saved (datasets, peak lists, contours,
        names, axes; zoom, crosshairs, planes and window places do not count)."""
        return bool(self.hub.windows) and self._session_state() != self._saved_state

    def unsaved_series(self) -> list[Series]:
        """The Spectra windows' series with changes not saved."""
        return [w.series for w in self.hub.windows if w.analysis.series_tab.is_modified()]

    def open_series_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open series", "", SERIES_FILTER)
        if path:
            self.open_series(path)

    def open_series(self, path: str | Path) -> SpectraWindow | None:
        """A new Spectra window with the series in ``path`` (its datasets, in order) and its
        analysis panel shown."""
        w = self.hub.new_window()
        if w.analysis.series_tab.open(path) is None:
            w.close()
            return None
        self._list_datasets()
        w.set_analysis_shown(True)
        w.full()
        w.show()
        return w

    def unsaved_lists(self) -> list:
        """The peak lists with edits not saved (empty lists left out)."""
        return [pl for pl in self.hub.workspace.peaklists
                if self.hub.is_modified(pl) and len(pl.peaks)]  # fmt: skip

    def may_close_session(self, verb: str, lists=()) -> bool:
        """Whether to go on (``verb``: closing the Spectra windows, and with ``lists``, those
        unsaved peak lists too): yes when nothing is unsaved; else one question with a box per
        item (the session, each list), so each is saved or not on its own. Lists are saved
        first (the session refers to their files), then the session; a save cancelled or
        failed cancels."""
        session = self.session_unsaved
        lists = list(lists)
        if not session and not lists:
            return True
        answer = self.ask_unsaved(verb, session, lists)
        if answer is None:
            return False
        save_session, save_lists = answer
        if not all(self._save_list(pl) for pl in save_lists):
            return False
        return not save_session or self.save_session() is not None

    def _save_list(self, pl) -> bool:
        """Save ``pl`` to the NEF, ``.xpk`` or Sparky file it was read from or last saved to
        (the old file kept as ``.bak``; a file changed by another program since asks first, as
        does one whose format leaves something out); a list without one (new, or read from
        another format) asks where. A series is saved to its file (or asks where)."""
        if isinstance(pl, Series):
            tab = next(w.analysis.series_tab for w in self.hub.windows if w.series is pl)
            return tab.save() is not None
        if pl.path and Path(pl.path).suffix.lower() in self.hub.SAVE_SUFFIXES:
            return save_to(self, self.hub, pl, pl.path) is not None
        return save_dialog(self, self.hub, pl) is not None

    def ask_unsaved(self, verb: str, session: bool, lists: list) -> tuple[bool, list] | None:
        """Which of the unsaved session and peak ``lists`` to save (`UnsavedDialog`)."""
        name = self.session_path.name if self.session_path else ""
        dialog = UnsavedDialog(self, verb, session, name, lists)
        dialog.exec()
        return dialog.choice()

    # ------------------------------------------------------------------ recent sessions

    def _read_recent(self) -> list[str]:
        if self._settings is None:
            return []
        value = self._settings.value("recent_sessions", [])
        if isinstance(value, str):  # one entry comes back as a string
            value = [value]
        return [str(v) for v in value or []][:RECENT_MAX]

    def add_recent(self, path: str | Path) -> None:
        """Put the session ``path`` first in File, Open recent."""
        p = str(Path(path).resolve())
        self.recent = [p] + [r for r in self.recent if r != p][: RECENT_MAX - 1]
        self._write_recent()

    def clear_recent(self) -> None:
        self.recent = []
        self._write_recent()

    def _write_recent(self) -> None:
        if self._settings is not None:
            self._settings.setValue("recent_sessions", self.recent)
            self._settings.sync()
        self._fill_recent()

    def _fill_recent(self) -> None:
        """The recent sessions, newest first; one whose file is gone is shown, greyed."""
        menu = self.recent_menu
        menu.clear()
        for i, p in enumerate(self.recent, 1):
            path = Path(p)
            found = path.is_file()
            text = f"&{i % 10} {path.name}" + ("" if found else " (not found)")
            act = menu.addAction(text, lambda p=p: self.open_session(p))
            act.setToolTip(p)
            act.setStatusTip(p)
            act.setEnabled(found)
        menu.setToolTipsVisible(True)
        if self.recent:
            menu.addSeparator()
            menu.addAction("Clear list", self.clear_recent)
        else:
            menu.addAction("(none yet)").setEnabled(False)

    def _report_missing(self, session: Session, path: Path) -> None:
        left = [session.files[i].name for i in session.missing]
        if left:
            msg = f"not found, left out: {', '.join(left)}"
            log.warning("session %s: %s", path.name, msg)
            self.statusBar().showMessage(msg, 8000)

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
        self.setWindowTitle(f"NMRawr: {name}" if name else "NMRawr")

    def _list_windows(self) -> None:
        row = self.windows.currentRow()
        self.windows.clear()
        for w in self.hub.windows:
            self.windows.addItem(QtWidgets.QListWidgetItem(w.list_icon, w.windowTitle()))
        if 0 <= row < self.windows.count():
            self.windows.setCurrentRow(row)

    def _section_menu(self, view, actions, pos: QtCore.QPoint) -> None:
        """A right click in a section's list: the item under it chosen (alone, unless it is
        selected already), and the section's buttons as a menu."""
        item = view.itemAt(pos)
        if item is not None and not item.isSelected():
            view.clearSelection()
            item.setSelected(True)
        if item is not None:
            view.setCurrentItem(item)
        menu = QtWidgets.QMenu(self)
        for text, slot, tip in actions:
            act = menu.addAction(text, slot)
            act.setToolTip(tip)
        menu.exec(view.viewport().mapToGlobal(pos))

    def show_window(self) -> None:
        """Bring the Spectra window selected in the list to the front."""
        w = self._chosen_window()
        if w is not None:
            w.show()
            w.raise_()
            w.activateWindow()

    def close_window(self) -> None:
        """Close the Spectra window selected in the list."""
        w = self._chosen_window()
        if w is not None:
            w.close()

    def _chosen_window(self) -> SpectraWindow | None:
        """The Spectra window selected in the list, or the only one open (else says so)."""
        row = self.windows.currentRow()
        if 0 <= row < len(self.hub.windows):
            return self.hub.windows[row]
        if len(self.hub.windows) == 1:
            return self.hub.windows[0]
        self.statusBar().showMessage("select a Spectra window in the list first", 3000)
        return None

    def rename_window(self, window: SpectraWindow | None = None) -> None:
        """Ask for a new name for ``window`` (default: the one selected in the list, or the
        only one open)."""
        window = window or self._chosen_window()
        if window is None:
            return
        name, ok = QtWidgets.QInputDialog.getText(
            self, "Rename", f"Name (empty: Spectra {window.number})", text=window.name)
        if ok:
            window.rename(name)

    def _raise_window(self, item) -> None:
        self.windows.setCurrentItem(item)
        self.show_window()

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
        if not self.may_close_session("Quit", self.unsaved_lists() + self.unsaved_series()):
            ev.ignore()
            return
        for w in self.hub.windows:  # saved or discarded in the question just answered
            w.analysis.series_tab.forget_changes()
        for w in list(self.hub.windows) + list(self.hub.tables):
            w.close()
        self.log_pane.detach()
        super().closeEvent(ev)
