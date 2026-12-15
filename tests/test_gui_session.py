# SPDX-License-Identifier: GPL-3.0-or-later
"""Session files, without Qt: what is written, reading it back, paths relative to the session,
files moved, and sessions from other versions."""

import json
import logging
import shutil

import pytest

pytest.importorskip("contourpy")

from nmrtools.gui import session as sessions  # noqa: E402
from nmrtools.gui.model import ContourSettings, WindowAxes  # noqa: E402
from nmrtools.gui.session import (  # noqa: E402
    DatasetRef,
    EntryState,
    Session,
    WindowState,
)


def _session(paths) -> Session:
    axes = WindowAxes("1H", "13C", "15N", (118.5, 121.0), {"x": True, "y": False})
    contours = ContourSettings(selected=False, negative=False, pos_color="#123456",
                               width=1.5, level=2.5e5, climb=1.31, count=17)  # fmt: skip
    window = WindowState(
        title="Spectrum 3",
        geometry=(10, 20, 640, 480),
        axes=axes,
        view=((10.0, 6.0), (70.0, 40.0)),
        level_exponent=5,
        palette="titration",
        mode="select",
        local_crosshairs={"black": {"y": 55.0}, "red": {}},
        settings_shown=False,
        settings_tab="View",
        entries=[EntryState(0, None, ContourSettings()), EntryState(1, (2, 1, 0), contours)],
    )
    return Session([DatasetRef(p.stem, str(p)) for p in paths], [window],
                   {"black": {"1H": 8.2, "15N": 120.0}, "red": {}})  # fmt: skip


def _files(folder, names=("a.nv", "b.nv")):
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for n in names:
        (folder / n).write_text("")
        out.append(folder / n)
    return out


def test_round_trip(tmp_path):
    paths = _files(tmp_path / "data")
    s = _session(paths)
    file = sessions.save(s, tmp_path / "work")
    assert file.name == "work.nmrsession"
    back = sessions.load(file)
    assert back.missing == []
    assert [d.path for d in back.datasets] == [str(p) for p in paths]
    assert back.windows == s.windows  # tuples, nested settings and axes as they were
    assert back.crosshairs == s.crosshairs
    assert isinstance(back.windows[0].axes, WindowAxes)
    assert isinstance(back.windows[0].entries[1].contours, ContourSettings)


def test_paths_relative_to_the_session_folder(tmp_path):
    inside = _files(tmp_path / "project" / "spectra", ["a.nv"])[0]
    outside = _files(tmp_path / "elsewhere", ["b.nv"])[0]
    file = sessions.save(_session([inside, outside]), tmp_path / "project" / "s.nmrsession")
    stored = json.loads(file.read_text())["datasets"]
    assert stored[0]["path"] == "spectra/a.nv"  # relative, with / on every system
    assert stored[1]["path"] == outside.as_posix()  # not under the session's folder: absolute
    assert all(d["absolute"].startswith("/") for d in stored)

    # the project folder copied elsewhere: the relative path finds the copy, not the original
    copy = tmp_path / "copied"
    shutil.copytree(tmp_path / "project", copy)
    back = sessions.load(copy / "s.nmrsession")
    assert back.datasets[0].path == str(copy / "spectra" / "a.nv")
    # the session file moved on its own: the absolute path still finds the data
    alone = tmp_path / "alone.nmrsession"
    shutil.copy(file, alone)
    assert sessions.load(alone).datasets[0].path == str(inside)


def test_missing_files_and_relocating(tmp_path):
    paths = _files(tmp_path / "old" / "run1") + _files(tmp_path / "old" / "run2", ["c.nv"])
    s = _session(paths[:2])
    s.datasets.append(DatasetRef("c", str(paths[2])))
    (tmp_path / "elsewhere").mkdir()
    file = sessions.save(s, tmp_path / "elsewhere" / "s.nmrsession")
    shutil.move(tmp_path / "old", tmp_path / "new")
    back = sessions.load(file)
    assert back.missing == [0, 1, 2]
    # the user finds a.nv; b.nv and c.nv are found by the same move of the top folder
    found = sessions.relocate(back, 0, tmp_path / "new" / "run1" / "a.nv")
    assert found == [1, 2] and back.missing == []
    assert back.datasets[2].path == str(tmp_path / "new" / "run2" / "c.nv")


def test_relocate_finds_only_what_exists(tmp_path):
    paths = _files(tmp_path / "old", ["a.nv", "b.nv"])
    file = sessions.save(_session(paths), tmp_path / "s.nmrsession")
    (tmp_path / "new").mkdir()
    shutil.move(paths[0], tmp_path / "new" / "a.nv")
    paths[1].unlink()
    back = sessions.load(file)
    assert sessions.relocate(back, 0, tmp_path / "new" / "a.nv") == []
    assert back.missing == [1]


def test_unknown_and_missing_keys(tmp_path, caplog):
    paths = _files(tmp_path)
    data = sessions.to_dict(_session(paths), tmp_path)
    data["windows"][0]["future_option"] = 3  # written by a later version
    data["windows"][0]["entries"][1]["contours"]["shading"] = "on"
    del data["windows"][0]["palette"]  # written by an earlier one
    del data["windows"][0]["entries"][1]["contours"]["climb"]
    data["windows"][0]["entries"].append({"dataset": 7})  # refers to no dataset
    data["version"] = sessions.SESSION_VERSION + 1
    file = tmp_path / "s.nmrsession"
    file.write_text(json.dumps(data))
    with caplog.at_level(logging.INFO, logger="nmrtools.gui.session"):
        back = sessions.load(file)
    w = back.windows[0]
    assert w.palette == "temperature" and w.title == "Spectrum 3"
    assert w.entries[1].contours.climb == ContourSettings().climb
    assert w.entries[1].contours.count == 17
    assert len(w.entries) == 2
    text = caplog.text
    assert "future_option" in text and "shading" in text and "newer nmrtools" in text
    assert "refers to no dataset" in text


def test_not_a_session_and_datasets_without_files(tmp_path):
    bad = tmp_path / "x.nmrsession"
    bad.write_text(json.dumps({"windows": []}))
    with pytest.raises(ValueError, match="not an nmrtools session"):
        sessions.load(bad)
    s = _session(_files(tmp_path))
    s.datasets[0].path = ""
    with pytest.raises(ValueError, match="has no file"):
        sessions.save(s, tmp_path / "s.nmrsession")
