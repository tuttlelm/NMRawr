# SPDX-License-Identifier: GPL-3.0-or-later
"""Peak lists in the viewer: matching a list's dimensions to a window's axes, the peaks a
plane or stack shows, the workspace, and (offscreen) the marks, the Peaks tab, the peak table
window, the main window's list pane and sessions with lists."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("contourpy")

from nmrawr.gui.model import WindowAxes, Workspace  # noqa: E402
from nmrawr.gui.peakview import (  # noqa: E402
    PeakListView,
    list_dims,
    paler,
    plane_classes,
    resolve_dims,
)
from nmrawr.peaklists import ListDim, PeakList  # noqa: E402


def _list(nuclei, rows, name="l", widths=None) -> PeakList:
    """A list with one dimension per nucleus; ``rows``: shifts per peak, numbered 10, 11..."""
    peaks = {"peak": [10 + i for i in range(len(rows))]}
    for i in range(len(nuclei)):
        peaks[f"ppm_{i}"] = [r[i] for r in rows]
        peaks[f"label_{i}"] = [f"{10 + k}.{nuclei[i][-1]}" for k in range(len(rows))]
        if widths is not None:
            peaks[f"width_{i}"] = [w[i] for w in widths]
    dims = tuple(ListDim(f"d{i}", n) for i, n in enumerate(nuclei))
    return PeakList(name, dims, pd.DataFrame(peaks))


def test_list_dims_by_nucleus():
    hsqc_list = _list(["1H", "15N"], [(8.0, 120.0)])
    hn_window = WindowAxes("1H", "15N")
    assert list_dims(hsqc_list, hn_window) == [(0, 1, None)]
    # a 2D list over a 3D window: no z dimension, shown on every plane
    assert list_dims(hsqc_list, WindowAxes("1H", "15N", "13C", (55.0, 55.0))) == [(0, 1, None)]
    # a 3D list over a 3D window: z by nucleus; over a 2D window: no z
    cbcanh = _list(["1H", "13C", "15N"], [(8.0, 55.0, 120.0)])
    assert list_dims(cbcanh, WindowAxes("1H", "13C", "15N", (120.0, 120.0))) == [(0, 1, 2)]
    assert list_dims(cbcanh, hn_window) == [(0, 2, None)]
    # a third dimension that is not the window's z: cannot show by nucleus
    assert list_dims(cbcanh, WindowAxes("1H", "15N", "19F", (1.0, 1.0))) == []
    assert list_dims(hsqc_list, WindowAxes("1H", "13C")) == []
    # two 1H dimensions (an HCCH or 13C NOESY list): both ways
    hcch = _list(["1H", "1H", "13C"], [(4.0, 1.0, 40.0)])
    assert list_dims(hcch, WindowAxes("1H", "1H", "13C", (40.0, 40.0))) == [(0, 1, 2), (1, 0, 2)]
    # a choice is kept when valid (nuclei need not match), else the default
    assert resolve_dims(cbcanh, hn_window, (2, 0, None)) == (2, 0, None)
    assert resolve_dims(cbcanh, hn_window, (0, 0, None)) == (0, 2, None)
    assert resolve_dims(hsqc_list, WindowAxes("1H", "13C")) is None


def test_peaks_on_and_off_plane():
    pl = _list(["1H", "13C", "15N"],
               [(8.0, 55.0, 120.0), (8.1, 40.0, 120.2), (8.2, 60.0, 120.5), (8.3, 30.0, 122.5)])
    axes = WindowAxes("1H", "13C", "15N", (120.0, 120.0))
    dims = (0, 1, 2)
    # planes 0.3 ppm apart: on-plane within half a plane (0.15 ppm) of the plane at 120.0
    shown, on = plane_classes(pl, dims, axes.z_range, 0.3, planes=0)
    assert shown.tolist() == on.tolist() == [True, False, False, False]
    # off-plane up to 2 planes beyond (0.15 + 0.6 ppm): 120.2 and 120.5, not 122.5
    shown, on = plane_classes(pl, dims, axes.z_range, 0.3, planes=2)
    assert shown.tolist() == [True, True, True, False]
    assert on.tolist() == [True, False, False, False]
    # a stack from 120 to 122.5 ppm: all four on its planes
    axes.set_z_range(120.0, 122.5)
    shown, on = plane_classes(pl, dims, axes.z_range, 0.3, planes=2)
    assert shown.all() and on.all()
    # without a z dimension: every peak with x and y shifts, all on-plane
    pl.peaks.loc[3, "ppm_0"] = np.nan
    shown, on = plane_classes(pl, (0, 1, None), axes.z_range, 0.3, planes=2)
    assert shown.tolist() == on.tolist() == [True, True, True, False]


def test_off_plane_colour():
    v = PeakListView(color="#0072b2")
    assert v.off == paler("#0072b2") == "#99c6e0"  # a paler tint until one is chosen
    v.off_color = "#808080"
    assert v.off == "#808080"


def test_workspace_reads_each_list_once(tmp_path):
    from tests.test_io import XPK

    p = tmp_path / "a.xpk"
    p.write_text(XPK)
    ws = Workspace()
    (a,) = ws.open_peaklists(p)
    assert ws.open_peaklists(str(p)) == [a] and len(ws.peaklists) == 1
    other = tmp_path / "sub"
    other.mkdir()
    (other / "a.xpk").write_text(XPK)
    (b,) = ws.open_peaklists(other / "a.xpk")
    assert b.name == "a (2)"  # names stay unique: peaks are named by list and number
    assert ws.peaklist("a (2)") is b
    ws.close_peaklist(a)
    assert ws.peaklists == [b]


# ---------------------------------------------------------------------- windows (offscreen)

XPK_3D_HEADER = """label dataset sw sf
HN 13C 15N
x.nv
2400.0 9054.0 1824.0
600.0 150.9 60.8

HN.L HN.P HN.W HN.B HN.E HN.J HN.U 13C.L 13C.P 13C.W 13C.B 13C.E 13C.J 13C.U 15N.L 15N.P 15N.W 15N.B 15N.E 15N.J 15N.U vol int stat comment flag0
"""


def _xpk_3d(path, rows):
    """rows: (number, label, H, C, N); widths 0.03, 0.5, 0.1 ppm."""
    lines = [f"{n} {{{lab}.hn}} {h} 0.03 0.05 ++ {{0.0}} {{}} {{{lab}.ca}} {c} 0.5 0.5 ++ {{0.0}} "
             f"{{}} {{{lab}.n}} {n15} 0.1 0.2 ++ {{0.0}} {{}} 0.0 1.0 0 {{}} 0"
             for n, lab, h, c, n15 in rows]  # fmt: skip
    path.write_text(XPK_3D_HEADER + "\n".join(lines) + "\n")
    return path


@pytest.fixture
def qt_env():
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    from PySide6 import QtWidgets

    return QtWidgets


def _window(qtbot, hub, spectrum, name=None):
    from nmrawr.gui.model import Dataset

    d = hub.workspace.add(Dataset.from_spectrum(spectrum, name))
    w = hub.new_window([d])
    qtbot.addWidget(w)
    w.resize(800, 600)
    w.show()
    qtbot.waitExposed(w)
    return w


def _3d_list(tmp_path, hub):
    # the synthetic 3D (tests.test_gui_model.three_d): N 135-105 ppm in 0.3 ppm planes, one peak
    # at 15N 120, 13C 55, 1H 8.0
    p = _xpk_3d(tmp_path / "hncacb.xpk", [(4, "7", 8.0, 55.0, 120.0), (9, "8", 8.5, 40.0, 110.0),
                                          (12, "9", 7.5, 60.0, 120.05)])  # fmt: skip
    (pl,) = hub.open_peaklists([p])
    return pl


def test_window_shows_a_3d_list_by_plane(qtbot, qt_env, tmp_path):
    from nmrawr.gui.spectra_window import Hub
    from tests.test_gui_model import three_d

    hub = Hub()
    w = _window(qtbot, hub, three_d())
    pl = _3d_list(tmp_path, hub)
    e = w.add_peaklist(pl)
    assert (w.axes.x, w.axes.y, w.axes.z) == ("1H", "13C", "15N")
    assert e.dims == (0, 1, 2)
    w.set_z_range(120.0, 120.0)
    assert sorted(e.numbers) == [4, 12]  # the two peaks in this plane, by their numbers
    assert w.peaks_tab.grid.item(0, w.peaks_tab.col("peaks")).text() == "2 of 3"
    w.set_z_range(110.0, 110.0)
    assert e.numbers.tolist() == [9] and e.counts == {"on-plane": 1, "off-plane": 0}
    # off-plane peaks: up to 2 planes (0.3 ppm each) beyond, by default, coloured by planes;
    # measured from the plane shown (110.7 ppm, the nearest to 110.6), not the range typed
    w.set_z_range(110.6, 110.6)
    assert w.entries[0].view.z_ppm(w.entries[0].dataset)[0] == pytest.approx(110.7)
    assert e.numbers.tolist() == [9] and e.item.group.tolist() == [1]
    assert e.item.colors == [e.view.color, e.view.off] and e.view.off != e.view.color
    boxes = w.peaks_tab._group_boxes[0]
    assert boxes["off-plane"].text() == "off-plane (1)"
    # off-plane hidden by its box, as - contours are
    boxes["off-plane"].setChecked(False)
    assert e.numbers.tolist() == [] and e.view.hidden == ["off-plane"]
    assert w.peaks_tab.grid.item(0, w.peaks_tab.col("peaks")).text() == "0 of 3"
    boxes["off-plane"].setChecked(True)
    e.view.planes = 1  # 110.0 is 2 planes from 110.7
    w.update_peaks([e])
    assert e.numbers.tolist() == []
    w.set_z_range(109.0, 121.0)  # a stack
    assert sorted(e.numbers) == [4, 9, 12] and e.counts["off-plane"] == 0
    # coloured by anything else, off-plane peaks are tinted within their group's colour
    e.view.planes = 2
    w.set_z_range(110.6, 110.6)
    assert e.item.tinted.tolist() == [False]  # coloured by planes: off-plane is its own group
    e.view.color_by = "assigned"
    w.update_peaks([e])
    assert e.item.group.tolist() == [0] and e.item.tinted.tolist() == [True]
    w.set_z_range(110.0, 110.0)
    assert e.item.tinted.tolist() == [False]  # on the plane: its group's own colour
    w.grab()  # drawn without error
    w.set_z_range(109.0, 121.0)
    # the marks are drawn (a box where widths are known) without error
    e.view.mark, e.view.labels = "box", "y label"
    w.update_peaks([e])
    assert e.item.text == ["7.ca", "8.ca", "9.ca"]
    w.grab()
    # labels as the proton's label; the list's own name in the tab
    e.view.labels = "label"
    w.update_peaks([e])
    assert e.item.text == ["7.hn", "8.hn", "9.hn"]


def test_colour_by_groups(qtbot, qt_env, tmp_path):
    from nmrawr.gui.peakview import peak_groups
    from nmrawr.gui.spectra_window import Hub
    from tests.test_gui_model import hsqc
    from tests.test_io import XPK

    p = tmp_path / "a.xpk"
    p.write_text(XPK)  # peaks 0 (H and N labelled), 1 (none, height 1.86), 5 (labelled)
    hub = Hub()
    (pl,) = hub.open_peaklists([p])
    on = np.ones(3, bool)
    assert peak_groups(pl, "assigned", on).tolist() == [0, 1, 0]
    assert peak_groups(pl, "labelled dimensions", on).tolist() == [0, 2, 0]
    pl.peaks.loc[2, "label_0"] = ""  # a label in 15N only
    assert peak_groups(pl, "labelled dimensions", on).tolist() == [0, 2, 1]
    assert peak_groups(pl, "assigned", on).tolist() == [0, 1, 0]
    pl.peaks.loc[1, "intensity"] = -2.0
    pl.peaks.loc[2, "intensity"] = np.nan
    assert peak_groups(pl, "sign", on).tolist() == [0, 1, 2]
    assert peak_groups(pl, "planes", np.array([True, False, True])).tolist() == [0, 1, 0]

    w = _window(qtbot, hub, hsqc())
    e = w.add_peaklist(pl)
    tab = w.peaks_tab
    tab.grid.cellWidget(0, tab.col("colour by")).setCurrentText("assigned")
    assert e.view.color_by == "assigned"
    assert e.counts == {"assigned": 2, "unassigned": 1}
    assert e.item.colors == [e.view.color, "#808080"]
    # an unlabelled peak shows its number, marked so it is not read as a residue
    assert e.item.text == ["119.hn", "#1", "140.n"]
    # only the assigned peaks
    tab._group_boxes[0]["unassigned"].setChecked(False)
    assert e.numbers.tolist() == [0, 5]
    # a colour per group, kept by name
    e.view.set_group_color("unassigned", "#00ff00")
    assert e.view.group_color("unassigned") == "#00ff00"
    e.view.set_group_color("assigned", "#112233")
    assert e.view.color == "#112233"
    # a default never the list's own colour
    v = type(e.view)(color="#808080", color_by="assigned")
    assert v.group_color("unassigned") != "#808080"


def test_centre_on_peak_and_selection(qtbot, qt_env, tmp_path):
    from nmrawr.gui.spectra_window import Hub
    from tests.test_gui_model import three_d

    hub = Hub()
    w = _window(qtbot, hub, three_d())
    pl = _3d_list(tmp_path, hub)
    e = w.add_peaklist(pl)
    w.vb.setRange(xRange=(9.0, 9.5), yRange=(20.0, 25.0), padding=0)
    hub.centre_on_peak(pl, 9)
    (x0, x1), (y0, y1) = w.vb.viewRange()
    assert (x0 + x1) / 2 == pytest.approx(8.5) and (y0 + y1) / 2 == pytest.approx(40.0)
    assert x1 - x0 == pytest.approx(0.5)  # the zoom is kept
    assert w.axes.z_range[0] == pytest.approx(110.0)  # the plane of the peak
    assert e.numbers.tolist() == [9]
    # selection is by list and peak number, shared with the drawn marks
    hub.select_peaks(pl, [9])
    assert e.item.selected.tolist() == [True]
    w.set_z_range(109.0, 121.0)
    assert dict(zip(e.numbers.tolist(), e.item.selected.tolist(), strict=True)) == {
        4: False, 9: True, 12: False}
    hub.select_peaks(pl, [])
    assert not e.item.selected.any() and pl.name not in hub.selection
    # a window not showing the list is left alone
    other = _window(qtbot, hub, three_d(seed=1), "other")
    before = other.vb.viewRange()
    hub.centre_on_peak(pl, 4)
    assert other.vb.viewRange() == before


def test_peaks_tab_dimensions_and_removal(qtbot, qt_env, tmp_path):
    from nmrawr.gui.spectra_window import Hub
    from tests.test_gui_model import hsqc

    hub = Hub()
    w = _window(qtbot, hub, hsqc())
    pl = _3d_list(tmp_path, hub)
    e = w.add_peaklist(pl)
    assert e.dims == (0, 2, None)  # a 3D list on an HSQC: 1H and 15N, all peaks shown
    assert e.n_shown == 3
    tab = w.peaks_tab
    ybox = tab.grid.cellWidget(0, tab.col("y"))
    assert ybox.currentText() == "15N (15N, dim 3)"
    # choosing 13C for y: shown on the 15N axis (marked), the dimension that was there swaps
    tab._pick_dim(e, 1, 1)
    assert e.dims == (0, 1, None)
    ybox = tab.grid.cellWidget(0, tab.col("y"))
    assert "15N window axis" in ybox.toolTip()
    tab._pick_dim(e, 0, 1)  # 13C on x: swaps with y
    assert e.dims == (1, 0, None)
    w.remove_peaklist(pl)
    assert w.peak_entries == [] and tab.grid.rowCount() == 0
    assert e.item.scene() is None
    # a list with no matching dimension is listed as not shown
    two = _list(["1H", "13C"], [(8.0, 55.0)], name="hc")
    hub.workspace.add_peaklist(two)
    e2 = w.add_peaklist(two)
    assert e2.dims is None
    assert tab.grid.item(0, tab.col("peaks")).text() == "not shown"


def test_list_colours(qtbot, qt_env, tmp_path):
    from nmrawr.gui.model import Dataset
    from nmrawr.gui.peakview import LIST_COLORS
    from nmrawr.gui.spectra_window import Hub
    from tests.test_gui_model import hsqc
    from tests.test_io import XPK

    hub = Hub()
    a = hub.workspace.add(Dataset.from_spectrum(hsqc(), "a"))
    b = hub.workspace.add(Dataset.from_spectrum(hsqc(seed=1), "b"))
    single = _window(qtbot, hub, hsqc(seed=2), "c")
    lists = []
    for name in ("a", "b", "x"):
        (tmp_path / f"{name}.xpk").write_text(XPK)
        lists += hub.open_peaklists([tmp_path / f"{name}.xpk"])
    # one dataset (black): lists take the list colours, not the black of a dataset
    assert single.add_peaklist(lists[0]).view.color == LIST_COLORS[0]
    assert single.add_peaklist(lists[1]).view.color == LIST_COLORS[1]
    overlay = hub.new_window([a, b])
    qtbot.addWidget(overlay)
    # an overlay: a list takes the colour of its dataset (same name), others the list colours
    assert overlay.add_peaklist(lists[1]).view.color == overlay.entries[1].settings.pos_color
    assert overlay.add_peaklist(lists[2]).view.color == LIST_COLORS[0]


def test_peak_table_window(qtbot, qt_env, tmp_path):
    from PySide6 import QtCore

    from nmrawr.gui.spectra_window import Hub
    from tests.test_gui_model import three_d

    hub = Hub()
    w = _window(qtbot, hub, three_d())
    pl = _3d_list(tmp_path, hub)
    w.add_peaklist(pl)
    t = hub.show_table(pl)
    qtbot.addWidget(t)
    assert hub.show_table(pl) is t  # one table per list
    headers = [t.model.headerData(i, QtCore.Qt.Orientation.Horizontal)
               for i in range(t.model.columnCount())]  # fmt: skip
    assert headers[:4] == ["peak", "HN label", "HN ppm", "HN width"]
    assert t.count.text() == "3 of 3 peaks"
    # sorting by a value column uses the values
    col = headers.index("15N ppm")
    t.view.sortByColumn(col, QtCore.Qt.SortOrder.AscendingOrder)
    order = [t.proxy.data(t.proxy.index(r, 0)) for r in range(3)]
    assert order == ["9", "4", "12"]
    # filtering by any text in a row
    t.filter.setText("8.hn")
    assert t.proxy.rowCount() == 1 and t.count.text() == "1 of 3 peaks"
    t.filter.setText("")
    # selecting rows selects the peaks everywhere, by number
    row_of_12 = next(r for r in range(3) if t.proxy.data(t.proxy.index(r, 0)) == "12")
    t.view.selectRow(row_of_12)
    assert hub.selection == {pl.name: {12}}
    # selected elsewhere: the table follows
    hub.select_peaks(pl, [4, 9])
    assert t._numbers() == {4, 9}
    # a double click centres the windows on the peak
    index = t.proxy.index(next(r for r in range(3) if t.proxy.data(t.proxy.index(r, 0)) == "9"), 0)
    t._centre(index)
    assert w.axes.z_range[0] == pytest.approx(110.0)
    # closing the list closes its table and takes it out of the windows
    hub.close_peaklist(pl)
    assert hub.tables == [] and w.peak_entries == [] and hub.workspace.peaklists == []


def test_main_window_peak_lists_and_sessions(qtbot, qt_env, tmp_path, monkeypatch):
    import shutil

    from nmrawr.gui import session as sessions
    from nmrawr.gui.main_window import MainWindow
    from nmrawr.gui.spectra_window import Hub
    from tests.test_gui_model import three_d

    monkeypatch.setattr("nmrawr.gui.model.io.read_spectrum", lambda path: three_d())
    # the files are fakes: read whole (by the fake), not their axes first
    monkeypatch.setattr("nmrawr.gui.model.io.read_spectrum_axes", lambda path: None)
    hub = Hub()
    main = MainWindow(hub)
    qtbot.addWidget(main)
    data = tmp_path / "data"
    data.mkdir()
    (data / "c.nv").write_text("")
    (d,) = main.open_paths([data / "c.nv"])
    w = hub.new_window([d])
    qtbot.addWidget(w)
    p = _xpk_3d(data / "hncacb.xpk", [(4, "7", 8.0, 55.0, 120.0), (9, "8", 8.5, 40.0, 110.0)])
    hub.open_peaklists([p], main)
    assert main.peaklists.topLevelItemCount() == 1
    assert main.peaklists.topLevelItem(0).text(1) == "HN (1H) x 13C (13C) x 15N (15N)"
    main.peaklists.topLevelItem(0).setSelected(True)
    main.add_lists_to_window()  # one window: no question
    (e,) = w.peak_entries
    e.view.color, e.view.mark, e.view.labels, e.view.size = "#123456", "box", "number", 9
    e.view.dims = (0, 1, 2)
    main.show_tables()
    assert len(hub.tables) == 1
    qtbot.addWidget(hub.tables[0])

    monkeypatch.setattr(qt_env.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "s"), ""))  # fmt: skip
    saved = main.save_session()
    stored = sessions.load(saved)
    assert [r.name for r in stored.peaklists] == ["hncacb"]
    assert stored.windows[0].peaklists[0].view == e.view

    # the data folder moved: the spectrum is located by hand, the list found with it
    shutil.move(data, tmp_path / "moved")
    monkeypatch.setattr(main, "ask_locate", lambda ref, folder: str(tmp_path / "moved" / "c.nv"))
    hub.workspace.datasets.clear()
    hub.workspace.peaklists.clear()
    (r,) = main.open_session(saved)
    qtbot.addWidget(r)
    (re_,) = r.peak_entries
    assert re_.peaklist.path == str(tmp_path / "moved" / "hncacb.xpk")
    assert re_.view == e.view
    assert main.peaklists.topLevelItemCount() == 1
    main.close_peaklists()  # nothing selected: nothing closed
    assert len(hub.workspace.peaklists) == 1
    main.close()


def test_label_sort_is_numerical_and_arrows_go_to_peaks(qtbot, qt_env, tmp_path):
    from PySide6 import QtCore

    from nmrawr.gui.peaks import natural_key
    from nmrawr.gui.spectra_window import Hub
    from tests.test_gui_model import three_d

    labels = ["10.HN", "2.HN", "-5.hn", "", "W103.HE1", "100.HN", "154", "154.n"]
    assert sorted(labels, key=natural_key) == ["-5.hn", "2.HN", "10.HN", "100.HN",
                                               "W103.HE1", "154", "154.n", ""]  # fmt: skip
    hub = Hub()
    w = _window(qtbot, hub, three_d())
    p = _xpk_3d(tmp_path / "l.xpk", [(1, "10", 8.0, 55.0, 120.0), (2, "9", 8.5, 40.0, 110.0),
                                     (3, "100", 7.5, 60.0, 120.05)])  # fmt: skip
    (pl,) = hub.open_peaklists([p])
    w.add_peaklist(pl)
    t = hub.show_table(pl)
    qtbot.addWidget(t)
    t.view.sortByColumn(1, QtCore.Qt.SortOrder.AscendingOrder)  # HN label
    assert [t.proxy.data(t.proxy.index(r, 1)) for r in range(3)] == ["9.hn", "10.hn", "100.hn"]
    # the arrows: the first peak in the table's order, then the next, centred in the windows
    assert t.go(1) == 2
    assert w.axes.z_range[0] == pytest.approx(110.0)
    assert t.go(1) == 1 and hub.selection == {pl.name: {1}}
    assert t.go(1) == 3 and t.go(1) == 3  # stays on the last
    assert t.go(-1) == 1


def test_boxes_from_bounds_label_size_and_frame(qtbot, qt_env, tmp_path):
    from nmrawr.gui.spectra_window import Hub
    from tests.test_gui_model import hsqc
    from tests.test_io import XPK

    p = tmp_path / "a.xpk"
    p.write_text(XPK)  # HN.W 0.05337, HN.B 0.05609 for peak 0
    hub = Hub()
    w = _window(qtbot, hub, hsqc())
    (pl,) = hub.open_peaklists([p])
    e = w.add_peaklist(pl)
    assert pl.peaks.loc[0, "bounds_0"] == pytest.approx(0.05609)
    # boxes as wide as the list's bounds; the linewidth where a peak has none
    assert e.item.wx[0] == pytest.approx(0.05609)
    pl.peaks.loc[0, "bounds_0"] = np.nan
    w.update_peaks([e])
    assert e.item.wx[0] == pytest.approx(0.05337)
    # the label size is its own setting
    tab = w.peaks_tab
    tab.grid.cellWidget(0, tab.col("label size")).setValue(12.0)
    assert e.view.label_size == 12.0 and e.item.label_size == 12.0 and e.item.size == 6
    # a frame and ticks on all four sides, numbers on the bottom and left only
    item = w.plot.getPlotItem()
    assert all(item.getAxis(s).isVisible() for s in ("top", "right", "bottom", "left"))
    assert not item.getAxis("top").style["showValues"]
    assert item.getAxis("bottom").style["showValues"]


def test_alias_per_list_and_view_limits(qtbot, qt_env):
    from nmrawr.gui.spectra_window import Hub
    from tests.test_gui_model import hsqc

    hub = Hub()
    w = _window(qtbot, hub, hsqc())  # 1H 6.02-10, 15N 105.3-135
    spectra = w.limits()
    pl = hub.workspace.add_peaklist(_list(["1H", "15N"], [(8.0, 120.0), (8.0, 85.0)]))
    e = w.add_peaklist(pl)
    # as written: the peak at 85 ppm outside the spectrum, and the view reaches it
    assert e.item.y.tolist() == [120.0, 85.0] and not e.item.folded.any()
    assert w._limits[2] == 85.0 and w._limits[3] == spectra[1][1]
    # aliased (the box in the Peaks tab): drawn where it aliases, dashed, its fold after the
    # label; the view back to the spectral widths
    tab = w.peaks_tab
    tab.grid.cellWidget(0, tab.col("alias")).box.setChecked(True)
    seen, k = w.fold_axes()[1].fold(85.0)
    assert 105.0 < seen < 135.0 and k == -1
    assert e.item.y == pytest.approx([120.0, seen]) and e.item.folded.tolist() == [False, True]
    assert e.item.text[1] == "11.H (-1)" and e.item.text[0] == "10.H"
    assert w._limits == (*spectra[0], *spectra[1])
    # selected where it is drawn; moved: the list's shift moves by as much
    w.editor.select_box(7.9, 8.1, seen - 0.5, seen + 0.5)
    assert hub.selection == {"l": {11}}
    w.editor.move_selected(0.0, 0.2)
    assert pl.ppm(1).tolist() == pytest.approx([120.0, 85.2])
    assert e.item.y[1] == pytest.approx(seen + 0.2)
    # centred on it where it is drawn
    assert w.centre_on(pl, 11)
    (y0, y1) = w.vb.viewRange()[1]
    assert y0 < seen + 0.2 < y1


def test_peaks_tab_tick_columns(qtbot, qt_env):
    from nmrawr.gui.spectra_window import Hub
    from tests.test_gui_model import hsqc

    hub = Hub()
    w = _window(qtbot, hub, hsqc())
    for name in ("a", "b"):
        w.add_peaklist(hub.workspace.add_peaklist(_list(["1H", "15N"], [(8.0, 85.0)], name)))
    tab = w.peaks_tab
    tab.set_all("alias", True)
    assert all(e.view.alias and e.item.folded.all() for e in w.peak_entries)
    assert all(tab.grid.cellWidget(r, tab.col("alias")).box.isChecked() for r in range(2))
    tab.set_all("shown", False)
    assert not any(e.item.isVisible() for e in w.peak_entries)
    assert not any(tab.grid.cellWidget(r, tab.col("shown")).box.isChecked() for r in range(2))
