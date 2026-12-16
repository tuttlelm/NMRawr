# SPDX-License-Identifier: GPL-3.0-or-later
"""Peak-list files written by another program while open here (offscreen): saving over them
asks first, and a change seen on disk is offered for reloading."""

import copy
import os
import time

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6 import QtWidgets  # noqa: E402

from nmrtools import io  # noqa: E402
from nmrtools.gui.listfiles import ChangedOnDisk, ListFiles, file_stamp  # noqa: E402
from nmrtools.gui.spectra_window import Hub  # noqa: E402
from tests.test_io import XPK  # noqa: E402


def _other_program(pl, path, comment):
    """``path`` written by another program: ``pl`` with peak 0's comment changed."""
    other = copy.deepcopy(pl)
    other.update(0, comment=comment)
    io.write_xpk_peaklist(other, path)


def _comment(pl):
    return pl.peaks.set_index("peak").loc[0, "comment"]


@pytest.fixture
def opened(tmp_path):
    src = tmp_path / "a.xpk"
    src.write_text(XPK)
    hub = Hub()
    (pl,) = hub.open_peaklists([src])
    return hub, pl, src


def test_list_files_state_and_signals(qtbot, tmp_path):
    f = tmp_path / "l.txt"
    f.write_text("one")
    files = ListFiles()
    files.track(f)
    assert files.tracked(f) and files.state(f) == ""
    # written again unchanged (a newer time): not a change
    later = time.time() + 5
    os.utime(f, (later, later))
    assert files.state(f) == ""
    seen = []
    files.changed.connect(lambda p, what: seen.append((p, what)))
    f.write_text("two")
    assert files.state(f) == "changed"
    files.check([f])
    files.check([f])  # once per version on disk
    assert seen == [(str(f.resolve()), "changed")]
    # kept out: not signalled again; a newer version is
    files.keep(f)
    assert files.kept(f) and files.state(f) == "changed"
    files._signalled.clear()
    files.check([f])
    assert len(seen) == 1
    f.write_text("three")
    files.check([f])
    assert len(seen) == 2 and not files.kept(f)
    # back to the version tracked: no change; removed
    f.write_text("one")
    files.check([f])
    assert files.state(f) == "" and len(seen) == 2
    f.unlink()
    files.check([f])
    assert seen[-1][1] == "removed" and files.state(f) == "removed"
    files.forget(f)
    assert not files.tracked(f) and files.state(f) == ""
    assert file_stamp(f) is None


def test_saving_over_a_file_changed_elsewhere(qtbot, opened, monkeypatch):
    from nmrtools.gui import peaks

    hub, pl, src = opened
    pl.update(1, comment="here")
    hub.modified.add(id(pl))
    hub.save_peaklist(pl, src)  # not changed elsewhere: saved, no question
    assert not hub.is_modified(pl) and hub.files.state(src) == ""
    _other_program(pl, src, "there")
    assert hub.files.state(src) == "changed"
    pl.update(1, comment="here again")
    with pytest.raises(ChangedOnDisk):
        hub.save_peaklist(pl, src)
    assert _comment(io.read_peaklists_nd(src)[0]) == "there"  # not written
    # the question: Cancel, Overwrite (the other version kept), Save as
    w = QtWidgets.QWidget()
    qtbot.addWidget(w)
    asked = []
    monkeypatch.setattr(peaks, "ask_changed_on_disk", lambda *a: asked.append(a[1:]))
    assert peaks.save_to(w, hub, pl, src) is None and asked == [(pl, src)]
    monkeypatch.setattr(peaks, "ask_changed_on_disk", lambda *a: "overwrite")
    assert peaks.save_to(w, hub, pl, src) == str(src)
    assert "there" in src.with_name("a.xpk.bak2").read_text()  # the other version, kept
    assert hub.files.state(src) == "" and not hub.is_modified(pl)
    _other_program(pl, src, "there again")
    monkeypatch.setattr(peaks, "ask_changed_on_disk", lambda *a: "save as")
    other = src.with_name("mine.xpk")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(other), ""))
    assert peaks.save_to(w, hub, pl, src) == str(other) and pl.path == str(other)
    assert _comment(io.read_peaklists_nd(src)[0]) == "there again"  # left alone
    assert not hub.files.tracked(src) and hub.files.tracked(other)  # follows the new file


def test_reload_and_undo(qtbot, opened):
    hub, pl, src = opened
    pl.update(1, comment="mine")
    hub.modified.add(id(pl))
    _other_program(pl, src, "theirs")
    assert hub.reload_peaklists(src) == [pl]
    assert _comment(pl) == "theirs" and not hub.is_modified(pl)
    assert hub.files.state(src) == ""
    assert hub.undo() == "a: reloaded from file"
    assert pl.peaks.set_index("peak").loc[1, "comment"] == "mine" and hub.is_modified(pl)
    # closing the list stops following its file
    hub.close_peaklist(pl)
    assert not hub.files.tracked(src)


def test_main_window_offers_reload(qtbot, opened, monkeypatch):
    from nmrtools.gui.main_window import MainWindow

    hub, pl, src = opened
    main = MainWindow(hub)
    qtbot.addWidget(main)
    asked = []
    answer = [False]
    monkeypatch.setattr(main, "ask_reload", lambda path, lists: asked.append(
        (path, lists)) or answer[0])  # fmt: skip
    _other_program(pl, src, "theirs")
    hub.files.check([src])
    assert asked == [(str(src.resolve()), [pl])] and _comment(pl) != "theirs"
    # kept: marked in the list, not asked again for this version
    item = main.peaklists.topLevelItem(0)
    assert item.text(3).endswith("(changed on disk)")
    hub.files._signalled.clear()
    hub.files.check([src])
    assert len(asked) == 1
    # a newer version is asked about; reloaded
    answer[0] = True
    _other_program(pl, src, "theirs, later")
    hub.files.check([src])
    assert len(asked) == 2 and _comment(pl) == "theirs, later"
    assert not main.peaklists.topLevelItem(0).text(3).endswith(")")
    # the file watched: a change by another program is noticed without asking for a look,
    # also when it is saved by writing another file and renaming it over this one
    tmp = src.with_name("a.xpk.tmp")
    _other_program(pl, tmp, "renamed over")
    os.replace(tmp, src)
    qtbot.waitUntil(lambda: len(asked) == 3, timeout=5000)
    assert _comment(pl) == "renamed over"
    _other_program(pl, src, "in place")
    qtbot.waitUntil(lambda: len(asked) == 4, timeout=5000)
    assert _comment(pl) == "in place"
    # Reload button: from the file, asking first about unsaved changes
    pl.update(0, comment="edited here")
    hub.modified.add(id(pl))
    monkeypatch.setattr(main, "_discard", lambda lists, verb: False)
    main.peaklists.topLevelItem(0).setSelected(True)
    main.reload_peaklists()
    assert _comment(pl) == "edited here"
    monkeypatch.setattr(main, "_discard", lambda lists, verb: True)
    main.reload_peaklists()
    assert _comment(pl) == "in place" and not hub.is_modified(pl)
