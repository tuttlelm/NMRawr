# SPDX-License-Identifier: GPL-3.0-or-later
"""Picking and editing peaks in a Spectra window (offscreen): the list edited, picking a
region and one peak, adding, selecting with the mouse, moving, re-centring, deleting, undo,
editing labels in the table, saving, and keeping the list edited in sessions."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from nmrtools import io  # noqa: E402
from nmrtools.gui.model import Dataset  # noqa: E402
from nmrtools.gui.spectra_window import Hub  # noqa: E402
from tests.test_gui_model import hsqc, three_d  # noqa: E402

Qt = QtCore.Qt
# (15N, 1H, height): two positive peaks and a negative one; H 0.02 ppm, N 0.3 ppm a point
PEAKS = ((120.0, 8.0, 100.0), (110.0, 7.0, 60.0), (125.0, 9.0, -50.0))


@pytest.fixture
def hub():
    return Hub()


def _window(qtbot, hub, spectrum, name="a"):
    d = hub.workspace.add(Dataset.from_spectrum(spectrum, name))
    w = hub.new_window([d])
    qtbot.addWidget(w)
    w.resize(800, 600)
    w.show()
    qtbot.waitExposed(w)
    QtWidgets.QApplication.processEvents()
    return w


def _pos(w, x, y) -> QtCore.QPointF:
    return QtCore.QPointF(w.plot.mapFromScene(w.vb.mapViewToScene(QtCore.QPointF(x, y))))


def _drag(w, start, end, modifiers=Qt.KeyboardModifier.NoModifier):
    """A left-button drag on the spectrum from ``start`` to ``end`` (ppm), with pauses between
    the moves (pyqtgraph drops moves that come faster than its rate limit)."""
    vp = w.plot.viewport()
    a, b = _pos(w, *start), _pos(w, *end)
    left = Qt.MouseButton.LeftButton

    def send(kind, p, buttons):
        ev = QtGui.QMouseEvent(kind, p, vp.mapToGlobal(p), left, buttons, modifiers)
        QtCore.QCoreApplication.sendEvent(vp, ev)

    send(QtCore.QEvent.Type.MouseButtonPress, a, left)
    for k in range(1, 6):
        QtCore.QThread.msleep(25)
        send(QtCore.QEvent.Type.MouseMove, a + (b - a) * (k / 5), left)
    send(QtCore.QEvent.Type.MouseButtonRelease, b, Qt.MouseButton.NoButton)


def _near(pl, n, dim):
    return float(pl.ppm(dim)[pl.rows([n])[0]])


def test_pick_region_into_a_new_list_then_skip_repeats(qtbot, hub):
    w = _window(qtbot, hub, hsqc(PEAKS))
    ed = w.editor
    assert ed.target is None
    assert ed.pick_region() == 2  # positive peaks above 10 x noise
    pl = ed.target
    assert pl.name == "a picked" and pl in hub.workspace.peaklists and hub.is_modified(pl)
    assert pl.nuclei == ("1H", "15N")  # the dataset's dimensions, the direct one first
    e = w.peak_entries[0]
    assert e.peaklist is pl and e.dims == (0, 1, None)
    np.testing.assert_allclose(sorted(pl.ppm(0)), [7.0, 8.0], atol=0.01)
    assert np.all(pl.width(0) > 0) and np.all(pl.width(1) > 0)
    assert w.peaks_tab.grid.cellWidget(0, w.peaks_tab.col("edit")).box.isChecked()
    # again: nothing new (each maximum is within a linewidth of a peak of the list)
    assert ed.pick_region() == 0
    assert "2 skipped" in w.statusBar().currentMessage()
    # the negative one, with both signs
    ed.pick.sign = "both"
    assert ed.pick_region() == 1 and len(pl.peaks) == 3
    assert pl.peaks["intensity"].min() < 0
    # the water band left out
    ed.pick.exclude_h = (6.9, 7.1)
    pl.delete(pl.peaks["peak"].tolist())
    assert ed.pick_region() == 2  # 7.0 ppm left out


def test_pick_one_even_on_a_peak_of_the_list(qtbot, hub):
    w = _window(qtbot, hub, hsqc(PEAKS))
    ed = w.editor
    n0 = ed.pick_one(8.03, 120.6)  # a few points off the first peak
    pl = ed.target
    assert n0 == 0 and _near(pl, 0, 0) == pytest.approx(8.0, abs=0.01)
    assert pl.peaks.loc[0, "intensity"] == pytest.approx(100, abs=4)
    # picked again at the same place: added again (to be moved onto a peak hard to pick)
    n1 = ed.pick_one(8.0, 120.0)
    assert n1 == 1 and len(pl.peaks) == 2
    assert hub.selection == {pl.name: {1}}  # the new peak is selected
    # nothing near: nothing added, and the way to add one by hand is said
    assert ed.pick_one(6.5, 130.0) is None
    assert "add one by hand" in w.statusBar().currentMessage()
    # the key: P at the mouse
    w.mouse = QtCore.QPointF(7.0, 110.0)
    qtbot.keyClick(w.plot, Qt.Key.Key_P)
    assert len(pl.peaks) == 3 and _near(pl, 2, 1) == pytest.approx(110.0, abs=0.1)


def test_select_move_recentre_delete_undo(qtbot, hub):
    w = _window(qtbot, hub, hsqc(PEAKS))
    ed = w.editor
    ed.pick_region()
    pl = ed.target
    first = int(pl.peaks.loc[np.argmin(np.abs(pl.ppm(0) - 8.0)), "peak"])
    width_before = pl.width(0)[pl.rows([first])[0]]
    # selection mode: a click selects the nearest peak; elsewhere clears
    w.set_mode("select")
    qtbot.mouseClick(w.plot.viewport(), Qt.MouseButton.LeftButton,
                     pos=_pos(w, 8.01, 120.2).toPoint())  # fmt: skip
    assert hub.selection == {pl.name: {first}}
    qtbot.mouseClick(w.plot.viewport(), Qt.MouseButton.LeftButton,
                     pos=_pos(w, 9.6, 132.0).toPoint())  # fmt: skip
    assert hub.selection == {}
    # a box selects both positive peaks
    _drag(w, (8.2, 108.0), (6.8, 122.0))
    assert hub.selection == {pl.name: set(pl.peaks["peak"].astype(int))}
    ed.select_at(8.0, 120.0)
    # Shift + drag moves the selected peak: its shape kept, the height read where it lands
    _drag(w, (8.0, 120.0), (8.1, 121.5), Qt.KeyboardModifier.ShiftModifier)
    r = pl.rows([first])[0]
    px, py = (abs(v) for v in w.vb.viewPixelSize())  # mouse positions are whole pixels
    assert pl.ppm(0)[r] == pytest.approx(8.1, abs=1.5 * px)
    assert pl.ppm(1)[r] == pytest.approx(121.5, abs=1.5 * py)
    assert pl.width(0)[r] == width_before
    expected = w.entries[0].view.value_at_point(w.entries[0].dataset, pl.ppm(0)[r], pl.ppm(1)[r])
    assert pl.peaks.loc[r, "intensity"] == pytest.approx(expected)
    assert all(e.item.offset[0].sum() == 0 for e in w.peak_entries)  # no preview left
    # a plain drag does not move peaks
    before = pl.peaks.copy()
    _drag(w, (8.1, 121.5), (8.3, 123.0))
    assert pl.peaks.equals(before)
    # re-centring brings it back to the maximum
    ed.select_at(8.1, 121.5)
    pl.update(first, ppm_0=8.04, ppm_1=120.6)
    assert ed.recentre_selected() == 1
    assert pl.ppm(0)[r] == pytest.approx(8.0, abs=0.01)
    assert pl.peaks.loc[r, "intensity"] == pytest.approx(100, abs=4)
    # delete (the key), then undo
    n = len(pl.peaks)
    qtbot.keyClick(w.plot, Qt.Key.Key_Delete)
    assert len(pl.peaks) == n - 1 and hub.selection == {}
    qtbot.keyClick(w.plot, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert len(pl.peaks) == n and first in pl.peaks["peak"].tolist()
    assert "undone" in w.statusBar().currentMessage()


def test_add_at_crosshair_to_a_3d_list(qtbot, hub, tmp_path):
    from tests.test_gui_peaks import _xpk_3d

    w = _window(qtbot, hub, three_d())
    (pl,) = hub.open_peaklists([_xpk_3d(tmp_path / "l.xpk", [(4, "7", 8.0, 55.0, 120.0)])])
    w.add_peaklist(pl)
    w.editor.set_target(pl)
    w.set_z_range(120.0, 120.0)
    hub.place_crosshair("black", {"1H": 8.0, "13C": 55.0})
    qtbot.keyClick(w.plot, Qt.Key.Key_A)
    assert pl.peaks["peak"].tolist() == [4, 5]
    r = pl.rows([5])[0]
    assert pl.ppm(2)[r] == pytest.approx(w.entries[0].view.z_ppm(w.entries[0].dataset)[0])
    assert pl.peaks.loc[r, "intensity"] == pytest.approx(100, abs=5)  # the 3D's peak is there
    # 3D lists cannot take picks yet, and say so
    assert w.editor.pick_one(8.0, 55.0) is None
    assert "picking" in w.statusBar().currentMessage()


def test_table_edits_save_and_sessions(qtbot, hub, tmp_path, monkeypatch):
    from nmrtools.gui import session as sessions
    from nmrtools.gui.main_window import MainWindow
    from tests.test_io import XPK

    src = tmp_path / "a.xpk"
    src.write_text(XPK)
    w = _window(qtbot, hub, hsqc(PEAKS))
    (pl,) = hub.open_peaklists([src])
    w.add_peaklist(pl)
    t = hub.show_table(pl)
    qtbot.addWidget(t)
    # a label edited in the table: through the hub, so it can be undone
    col = [c for c, _ in t.model.columns].index("label_0")
    row = pl.rows([1])[0]
    index = t.proxy.mapFromSource(t.model.index(row, col))
    assert t.model.flags(t.model.index(row, col)) & Qt.ItemFlag.ItemIsEditable
    assert not t.model.flags(t.model.index(row, 2)) & Qt.ItemFlag.ItemIsEditable  # shifts
    assert t.proxy.setData(index, "120.HN")
    assert pl.labels(0).iat[row] == "120.HN" and hub.is_modified(pl)
    assert t.windowTitle().endswith("*")
    assert w.peaks_tab.grid.item(0, w.peaks_tab.col("list")).text() == "a *"
    hub.undo()
    assert pl.labels(0).iat[row] == ""
    pl_label = "120.HN"
    t.proxy.setData(index, pl_label)
    # saved under a new name by default; the list then refers to it
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (k.get("dir", a[2] if len(a) > 2 else ""), ""))
    from nmrtools.gui.peaks import save_dialog

    saved = save_dialog(w, hub, pl)
    assert saved == str(tmp_path / "a_edited.xpk") and pl.path == saved
    assert not hub.is_modified(pl)
    back = io.read_xpk(saved)
    assert back.set_index("peak").loc[1, "label"] == "120.HN"
    # overwriting keeps a copy
    pl.update(0, comment="checked")
    hub.modified.add(id(pl))
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (saved, ""))
    save_dialog(w, hub, pl)
    assert (tmp_path / "a_edited.xpk.bak").exists()
    assert io.read_xpk(saved).set_index("peak").loc[0, "comment"] == "checked"
    # the list edited is kept in sessions
    w.editor.set_target(pl)
    st = w.state({id(w.entries[0].dataset): 0}, {id(pl): 0})
    assert st.peaklists[0].edit is True
    # quitting with unsaved changes asks once, the session and each list a choice of its own
    main = MainWindow(hub)
    qtbot.addWidget(main)
    pl.update(0, comment="again")
    hub.modified.add(id(pl))
    asked = []
    monkeypatch.setattr(main, "ask_unsaved", lambda verb, session, lists: asked.append(
        (verb, session, lists)))  # fmt: skip
    ev = QtGui.QCloseEvent()
    main.closeEvent(ev)
    assert asked == [("Quit", True, [pl])] and not ev.isAccepted()  # Cancel
    # the list selected, the session not: the list is saved to its file (a copy kept)
    monkeypatch.setattr(main, "ask_unsaved", lambda *a: (False, [pl]))
    assert main.may_close_session("Quit", main.unsaved_lists())
    assert not hub.is_modified(pl) and (tmp_path / "a_edited.xpk.bak2").exists()
    assert io.read_xpk(saved).set_index("peak").loc[0, "comment"] == "again"
    # the dialog: leaving the list out keeps the session selected
    from nmrtools.gui.main_window import UnsavedDialog

    pl.update(0, comment="once more")
    hub.modified.add(id(pl))
    d = UnsavedDialog(main, "Quit", True, "s.nmrsession", [pl])
    qtbot.addWidget(d)
    assert d.session_box.isChecked() and d.list_boxes[0][1].isChecked()
    d.list_boxes[0][1].setChecked(False)
    d.save_button.click()
    assert d.choice() == (True, [])
    d = UnsavedDialog(main, "Quit", True, "", [pl])
    qtbot.addWidget(d)
    d.discard_button.click()
    assert d.choice() == (False, [])
    d = UnsavedDialog(main, "Quit", False, "", [pl])
    qtbot.addWidget(d)
    assert d.session_box is None
    d.cancel_button.click()
    assert d.choice() is None
    assert sessions  # imported for the session classes above


def test_fixed_peaks_left_by_recentring(qtbot, hub):
    """Fixed peaks (L, the Fix button, the table's tick box): re-centring leaves them, a lock
    is drawn beside them; moving by hand still works (docs/GUI.md, "Fixed peaks")."""
    w = _window(qtbot, hub, hsqc(PEAKS))
    ed = w.editor
    ed.pick_region()
    pl = ed.target
    a = int(pl.peaks.loc[np.argmin(np.abs(pl.ppm(0) - 8.0)), "peak"])
    b = int(pl.peaks.loc[np.argmin(np.abs(pl.ppm(0) - 7.0)), "peak"])
    pl.update(a, ppm_0=8.04, ppm_1=120.6)  # both off their maxima
    pl.update(b, ppm_0=7.04, ppm_1=110.6)
    hub.select_peaks(pl, [a])
    qtbot.keyClick(w.plot, Qt.Key.Key_L)
    assert pl.peaks.set_index("peak").loc[a, "fixed"] and hub.is_modified(pl)
    assert "fixed" in w.statusBar().currentMessage()
    e = w.peak_entries[0]
    assert e.item.fixed[list(e.numbers).index(a)] and not e.item.fixed.all()
    w.grab()  # the lock drawn without error
    hub.select_peaks(pl, [a, b])
    assert ed.recentre_selected() == 1
    assert _near(pl, a, 0) == pytest.approx(8.04)
    assert _near(pl, b, 0) == pytest.approx(7.0, abs=0.01)
    assert "1 fixed left in place" in w.statusBar().currentMessage()
    # Fix with some fixed: all fixed; again: all freed; undo brings them back
    w.peaks_tab.pick_buttons["fix_peaks"].click()
    assert pl.peaks["fixed"].sum() == 2
    w.do("fix_peaks")
    assert not pl.peaks["fixed"].any() and "freed" in w.statusBar().currentMessage()
    hub.undo()
    assert pl.peaks["fixed"].sum() == 2
    # the table's tick box, through the hub
    t = hub.show_table(pl)
    qtbot.addWidget(t)
    col = [c for c, _ in t.model.columns].index("fixed")
    index = t.model.index(pl.rows([b])[0], col)
    assert t.model.flags(index) & Qt.ItemFlag.ItemIsUserCheckable
    assert t.model.data(index, Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked
    assert t.model.setData(index, Qt.CheckState.Unchecked.value, Qt.ItemDataRole.CheckStateRole)
    assert not pl.peaks.set_index("peak").loc[b, "fixed"]
    assert hub.undo() == f"a picked: freed peak {b}"


def test_saving_nef_and_xpk_with_fixed_peaks(qtbot, hub, tmp_path, monkeypatch):
    from nmrtools.gui import peaks
    from nmrtools.gui.main_window import MainWindow
    from tests.test_io import XPK

    dialogs = []

    def save_name(*a, **k):
        start = k.get("dir", a[2] if len(a) > 2 else "")
        dialogs.append((start, (k.get("filter") or a[3]).split(";;")[0]))
        return start, ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", save_name)
    w = _window(qtbot, hub, hsqc(PEAKS))
    # a list picked here: NEF by default, everything kept
    w.editor.pick_region()
    new = w.editor.target
    new.update(int(new.peaks["peak"].iloc[0]), fixed=True)
    monkeypatch.chdir(tmp_path)
    saved = peaks.save_dialog(w, hub, new)
    assert saved == "a_picked.nef" and dialogs[-1][1].startswith("NEF")
    (back,) = io.read_peaklists_nd(tmp_path / saved)
    assert back.peaks["fixed"].tolist() == new.peaks["fixed"].tolist()
    # an .xpk list: its own format while nothing is lost
    src = tmp_path / "a.xpk"
    src.write_text(XPK)
    (pl,) = hub.open_peaklists([src])
    main = MainWindow(hub)
    qtbot.addWidget(main)
    pl.update(0, comment="checked")
    hub.modified.add(id(pl))
    assert main._save_list(pl) and "checked" in src.read_text()
    assert peaks.save_dialog(w, hub, pl) == str(tmp_path / "a_edited.xpk")
    cur = tmp_path / "a_edited.xpk"  # the list follows the file saved
    # with a fixed peak: Save asks; Cancel writes nothing
    pl.update(1, fixed=True)
    hub.modified.add(id(pl))
    asked = []
    monkeypatch.setattr(peaks, "ask_not_kept", lambda *a: asked.append(a[3]))
    before = cur.read_text()
    assert not main._save_list(pl) and cur.read_text() == before and hub.is_modified(pl)
    assert asked == [["1 fixed peak"]] and not cur.with_name("a_edited.xpk.bak").exists()
    # without them: .xpk written (compatible; the same text, as only the mark changed)
    monkeypatch.setattr(peaks, "ask_not_kept", lambda *a: "without")
    assert main._save_list(pl) and not hub.is_modified(pl)
    assert cur.read_text() == before and cur.with_name("a_edited.xpk.bak").exists()
    # Save as NEF: the dialog starts at NEF; the list follows the new file, saved in place next
    monkeypatch.setattr(peaks, "ask_not_kept", lambda *a: "nef")
    hub.modified.add(id(pl))
    assert main._save_list(pl)
    assert dialogs[-1][0] == str(tmp_path / "a_edited_edited.nef") and pl.path == dialogs[-1][0]
    assert dialogs[-1][1].startswith("NEF")
    pl.update(0, comment="in nef")
    hub.modified.add(id(pl))
    n = len(dialogs)
    assert main._save_list(pl) and len(dialogs) == n  # no dialog: saved to its NEF file
    (back,) = io.read_peaklists_nd(pl.path)
    assert back.peaks.set_index("peak").loc[0, "comment"] == "in nef"
    assert back.peaks.set_index("peak").loc[1, "fixed"]


def test_saving_sparky_says_what_is_left_out(qtbot, hub, tmp_path, monkeypatch):
    from nmrtools.gui import peaks
    from nmrtools.gui.main_window import MainWindow
    from tests.test_io import XPK

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "s.list"), ""))  # fmt: skip
    src = tmp_path / "a.xpk"
    src.write_text(XPK)
    (pl,) = hub.open_peaklists([src])
    w = _window(qtbot, hub, hsqc(PEAKS))
    asked = []
    monkeypatch.setattr(peaks, "ask_not_kept", lambda *a: asked.append(a[3]))
    assert peaks.save_dialog(w, hub, pl, suffix=".list") is None  # Cancel: not written
    assert not (tmp_path / "s.list").exists()
    assert asked[0][0] == "1 comment" and "volumes" in asked[0]
    monkeypatch.setattr(peaks, "ask_not_kept", lambda *a: "without")
    assert peaks.save_dialog(w, hub, pl, suffix=".list") == str(tmp_path / "s.list")
    assert pl.path == str(tmp_path / "s.list") and "119N-H" in (tmp_path / "s.list").read_text()
    # a list read from Sparky (a copy: s.list is the list above): saved to its file, nothing
    # to ask
    (tmp_path / "t.list").write_text((tmp_path / "s.list").read_text())
    (sp,) = hub.open_peaklists([tmp_path / "t.list"])
    sp.update(0, ppm_0=sp.ppm(0)[0] + 0.5)
    hub.modified.add(id(sp))
    monkeypatch.setattr(peaks, "ask_not_kept", lambda *a: pytest.fail("asked"))
    main = MainWindow(hub)
    qtbot.addWidget(main)
    assert main._save_list(sp) and not hub.is_modified(sp)
