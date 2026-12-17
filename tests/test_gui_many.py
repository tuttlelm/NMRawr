# SPDX-License-Identifier: GPL-3.0-or-later
"""Windows of hundreds of spectra (docs/GUI.md, "Hundreds of spectra"): datasets opened by
their axes and read when first drawn, the data kept within a memory limit, and windows that
show and list a sample of a large set."""

import numpy as np
import pytest

from nmrawr.gui.model import (
    ContourSettings,
    Dataset,
    UnreadableDataset,
    Workspace,
    level_exponent,
)
from nmrawr.io import read_spectrum, read_spectrum_axes
from tests.test_spectra import write_nv

DIMS = [("HN", 32, 600.0, 2400.0, 32.0, 8.0), ("15N", 8, 60.8, 1824.0, 12.0, 120.0)]


def _spectrum_file(path, scale=1.0, seed=0, shape=(24, 64)):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=shape).astype(np.float32)
    z[shape[0] // 2, shape[1] // 2] += 50.0
    write_nv(path, scale * z, DIMS)
    return path


def test_axes_read_without_the_data(tmp_path):
    p = _spectrum_file(tmp_path / "a.nv")
    (tmp_path / "a.par").write_text("ref 1 8.5 33\nlabel 2 N15\n")
    axes = read_spectrum_axes(p)
    assert axes == read_spectrum(p).axes and axes[1].ref_ppm == 8.5
    assert [ax.nucleus for ax in axes] == ["15N", "1H"]
    assert read_spectrum_axes(tmp_path / "x.ucsf") is None  # read whole
    p.write_bytes(p.read_bytes()[:-4])  # cut short: found on opening, as when read
    with pytest.raises(ValueError, match="bytes, the header implies"):
        read_spectrum_axes(p)


def test_dataset_read_when_first_needed_and_dropped_within_the_limit(tmp_path):
    paths = [_spectrum_file(tmp_path / f"s_{i}.nv", scale=i + 1, seed=i) for i in range(4)]
    ws = Workspace(memory_limit=2 * 24 * 64 * 4)  # two spectra's data
    read = []
    ws.on_read = read.append
    ds = [ws.open(p) for p in paths]
    assert not any(d.loaded for d in ds) and not ds[0].noise_known
    assert ds[0].describe() == "1H x 15N, 64 x 24" and ds[0].ndim == 2
    # the levels of a dataset not read wait for it (no read here)
    assert ContourSettings(shown=False, pending=True).pending
    assert level_exponent(ds[:2]) == level_exponent([ds[0]]) and read == [ds[0]]
    noise0 = ds[0].noise
    for d in ds[1:]:
        d.spectrum  # noqa: B018
        ws.trim([d])
    assert read == ds and ws.nbytes <= ws.memory_limit
    assert [d.loaded for d in ds] == [False, False, True, True]  # least recently used first
    assert ds[0].noise == noise0 and ds[0].top > 0  # kept without the data
    assert ds[0].spectrum.data[12, 32] > 40 and ds[0].loaded  # read again
    ws.trim([ds[0], ds[1]])
    assert ws.nbytes <= ws.memory_limit and ds[0].loaded
    # read whole from the start (no axes alone): dropped and read again all the same
    whole = ws.add(Dataset.from_spectrum(read_spectrum(paths[0]), "w",
                                         read=lambda: read_spectrum(paths[0])))  # fmt: skip
    assert whole.unload() and whole.spectrum.data.shape == (24, 64)
    assert not ws.add(Dataset.from_spectrum(read_spectrum(paths[0]), "x")).unload()


def test_dataset_whose_file_went_or_changed(tmp_path):
    ws = Workspace()
    gone = ws.open(_spectrum_file(tmp_path / "gone.nv"))
    (tmp_path / "gone.nv").unlink()
    with pytest.raises(UnreadableDataset, match="gone"):
        gone.spectrum  # noqa: B018
    assert gone.error and not gone.loaded
    with pytest.raises(UnreadableDataset):  # not tried again
        gone.noise  # noqa: B018
    changed = ws.open(_spectrum_file(tmp_path / "c.nv"))
    _spectrum_file(tmp_path / "c.nv", shape=(24, 32))
    with pytest.raises(UnreadableDataset, match="size changed"):
        changed.spectrum  # noqa: B018


def test_opening_many_finds_each_file_once(tmp_path):
    ws = Workspace()
    paths = [_spectrum_file(tmp_path / f"s_{i}.nv", seed=i) for i in range(30)]
    ds = [ws.open(p) for p in paths]
    assert [ws.open(str(p)) for p in paths] == ds and len(ws.datasets) == 30


# ---------------------------------------------------------------------- windows

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from nmrawr.gui.main_window import MainWindow  # noqa: E402
from nmrawr.gui.spectra_window import LIST_ALL, SHOW_AT_START, Hub  # noqa: E402


@pytest.fixture
def many(qtbot, tmp_path):
    """A main window with LIST_ALL + 5 spectra open (none read yet)."""
    m = MainWindow(Hub())
    qtbot.addWidget(m)
    paths = [_spectrum_file(tmp_path / f"hdx_{i}.nv", scale=1 + i / 10, seed=i)
             for i in range(LIST_ALL + 5)]  # fmt: skip
    m.open_paths(paths)
    yield m
    for w in list(m.hub.windows):
        w.close()


def test_large_window_shows_and_lists_a_sample(many):
    ws = many.hub.workspace
    assert not any(d.loaded for d in ws.datasets)
    assert many.datasets.topLevelItem(3).text(2) == ""  # noise: not read yet
    w = many.hub.new_window(list(ws.datasets))
    w.finish_contours()
    shown = [i for i, e in enumerate(w.entries) if e.settings.shown]
    n = len(w.entries)
    assert len(shown) == SHOW_AT_START and shown[0] == 0 and shown[-1] == n - 1
    assert shown[:4] == [0, 1, 2, 3] and shown[-2] < n - 10  # log-spaced along the order
    assert [d.loaded for d in ws.datasets] == [i in shown for i in range(n)]
    assert w.large and w.table.grid.rowCount() == SHOW_AT_START
    assert w.view_tab.mapping.rowCount() == SHOW_AT_START
    hidden = w.entries[5]
    assert hidden.settings.pending and not hidden.dataset.loaded
    assert many.datasets.topLevelItem(0).text(2) != ""  # read: its noise is listed
    # the buttons change only what is listed
    assert w.selected() == [e for e in w.entries if e.settings.shown]
    w.table.set_all("selected", False)
    assert hidden.settings.selected and not w.entries[0].settings.selected
    # List all
    w.set_list_all(True)
    assert w.table.grid.rowCount() == n and w.table.list_all.isChecked()
    row = w.table._widgets[5]
    assert not row["level"].isEnabled() and "first shown" in row["level"].toolTip()
    w.set_list_all(False)


def test_hidden_dataset_read_and_levelled_when_shown(many):
    ws = many.hub.workspace
    w = many.hub.new_window(list(ws.datasets))
    w.finish_contours()
    e = w.entries[5]
    tab = w.analysis.series_tab
    tab.start()
    tab.set_shown({id(e): True})
    w.finish_contours()
    assert e.dataset.loaded and not e.settings.pending
    expected = ContourSettings.for_dataset(e.dataset, shown=True)
    assert (e.settings.level, e.settings.climb, e.settings.count) == (
        expected.level, expected.climb, expected.count)
    assert e in w.table.rows and len(w.table.rows) == SHOW_AT_START + 1  # listed once shown
    assert any(item.isVisible() for item in e.items.values())


def test_large_window_kept_within_the_memory_limit(many):
    ws = many.hub.workspace
    ws.memory_limit = 12 * 24 * 64 * 4  # twelve spectra
    w = many.hub.new_window(list(ws.datasets))
    tab = w.analysis.series_tab
    tab.start()
    for start in range(0, len(w.entries), 10):
        tab.set_shown({id(e): start <= i < start + 10 for i, e in enumerate(w.entries)})
        w.finish_contours()
        assert ws.nbytes <= ws.memory_limit
    assert all(not e.settings.pending for e in w.entries)
    assert sum(d.loaded for d in ws.datasets) <= 12


def test_session_of_a_large_window_reads_only_what_it_shows(many, tmp_path):
    from nmrawr.gui import session as sessions

    w = many.hub.new_window(list(many.hub.workspace.datasets))
    w.finish_contours()
    spath = sessions.save(many.hub.session(), tmp_path / "s")
    w.close()
    hub2 = Hub()
    main2 = MainWindow(hub2)
    (w2,) = main2.open_session(spath)
    w2.finish_contours()
    loaded = [d.loaded for d in hub2.workspace.datasets]
    assert sum(loaded) == SHOW_AT_START
    assert [e.settings.pending for e in w2.entries] == [e.settings.pending for e in w.entries]
    w2.close()
    main2.close()


def test_unreadable_files_reported_once(many, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr("nmrawr.gui.main_window.QtWidgets.QMessageBox.warning",
                        lambda *a: asked.append(a[2]))  # fmt: skip
    bad = []
    for i in range(12):
        p = tmp_path / f"bad_{i}.nv"
        p.write_text("")
        bad.append(p)
    many.open_paths(bad)
    assert len(asked) == 1 and asked[0].startswith("12 cannot be read") and "2 more" in asked[0]
