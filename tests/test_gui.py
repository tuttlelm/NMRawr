# SPDX-License-Identifier: GPL-3.0-or-later
"""The viewer's windows, offscreen: keys, toolbar, mouse and wheel, crosshairs shared across
windows, 3D planes, contour settings, redraw times, and the bench."""

import logging
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from nmrawr.gui.bench import bench_window  # noqa: E402
from nmrawr.gui.contours import level_key  # noqa: E402
from nmrawr.gui.main_window import MainWindow  # noqa: E402
from nmrawr.gui.model import Dataset  # noqa: E402
from nmrawr.gui.spectra_window import Hub, SpectraWindow  # noqa: E402
from tests.test_gui_model import N, hsqc, three_d  # noqa: E402

Qt = QtCore.Qt
N_PLANES = N.size
DATA = Path(os.environ.get("NMRAWR_TESTDATA", "/data/tuttle/nmrdata"))
FIMH = DATA / "FimH/10-24-20_15NLDK12_TempStudy/15NK12LD/nv_files"


@pytest.fixture
def hub():
    return Hub()


def _window(qtbot, hub, *spectra) -> SpectraWindow:
    datasets = [hub.workspace.add(Dataset.from_spectrum(s)) for s in spectra]
    w = hub.new_window(datasets)
    qtbot.addWidget(w)
    w.resize(800, 600)
    w.show()
    qtbot.waitExposed(w)
    QtWidgets.QApplication.processEvents()  # laid out: repaints now paint
    return w


def _ranges(w):
    (x0, x1), (y0, y1) = w.vb.viewRange()
    return np.array([x0, x1, y0, y1])


def _viewport_pos(w, x_ppm, y_ppm) -> QtCore.QPoint:
    scene = w.vb.mapViewToScene(QtCore.QPointF(x_ppm, y_ppm))
    return w.plot.mapFromScene(scene)


def test_keys_zoom_full_and_pan(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    full = _ranges(w)
    np.testing.assert_allclose(full, [6.02, 10.0, 105.3, 135.0], atol=1e-6)  # the points' shifts
    qtbot.keyClick(w.plot, Qt.Key.Key_Plus)
    zoomed = _ranges(w)
    assert zoomed[1] - zoomed[0] == pytest.approx((full[1] - full[0]) / 1.5, rel=1e-3)
    assert w.plot.getPlotItem().buttonsHidden  # no pyqtgraph "A" (auto-range) button
    before = _ranges(w)
    qtbot.keyClick(w.plot, Qt.Key.Key_Left)  # see further left: higher 1H shifts
    assert _ranges(w)[0] > before[0]
    before = _ranges(w)
    qtbot.keyClick(w.plot, Qt.Key.Key_Up)  # see higher up: lower 15N shifts (axis runs down)
    assert _ranges(w)[2] < before[2]
    qtbot.keyClick(w.plot, Qt.Key.Key_F)
    np.testing.assert_allclose(_ranges(w), full, atol=1e-6)
    qtbot.keyClick(w.plot, Qt.Key.Key_Plus)
    qtbot.keyClick(w.plot, Qt.Key.Key_Plus)
    zoomed = _ranges(w)
    qtbot.keyClick(w.plot, Qt.Key.Key_Minus)
    assert _ranges(w)[1] - _ranges(w)[0] > zoomed[1] - zoomed[0]
    qtbot.keyClick(w.plot, Qt.Key.Key_Minus)
    qtbot.keyClick(w.plot, Qt.Key.Key_Minus)  # no further out than the spectral widths
    np.testing.assert_allclose(_ranges(w), full, atol=1e-6)


def test_levels_keys_and_buttons(qtbot, hub):
    w = _window(qtbot, hub, hsqc(), hsqc(seed=1))
    levels = [e.settings.level for e in w.entries]
    # the automatic level: 5 x each dataset's own noise, in intensity units
    assert levels == pytest.approx([5 * e.dataset.noise for e in w.entries])
    qtbot.keyClick(w.plot, Qt.Key.Key_Up, Qt.KeyboardModifier.ControlModifier)
    assert [e.settings.level for e in w.entries] == pytest.approx([v * 1.2 for v in levels])
    assert w.table._widgets[0]["level"].value() == pytest.approx(levels[0] * 1.2, rel=1e-6)
    assert ": 6 x noise" in w.table._widgets[0]["level"].toolTip()
    w.actions_["levels_down"].trigger()
    assert [e.settings.level for e in w.entries] == pytest.approx(levels)
    # one dataset off, and its negative contours: the drawn items follow
    w.table._widgets[1]["shown"].setChecked(False)
    assert not w.entries[1].items[1].isVisible()
    w.table._widgets[0]["neg"].setChecked(False)
    assert not w.entries[0].items[-1].isVisible() and w.entries[0].items[1].isVisible()
    assert w.entries[0].items[1].n_vertices > 0


def test_palette_choice_recolours_the_overlay(qtbot, hub):
    w = _window(qtbot, hub, *[hsqc(seed=i) for i in range(4)])
    combo = w.table.palette
    combo.setCurrentIndex(combo.findData("titration"))
    combo.activated.emit(combo.currentIndex())
    assert [e.settings.pos_color for e in w.entries] == ["#000000", "#ff0000", "#00cc33",
                                                          "#0000ff"]  # fmt: skip
    assert w.entries[1].settings.neg_color != "#ff0000"  # negatives paler
    assert w.table._widgets[2]["pos_color"].toolTip() == "#00cc33"
    w.set_palette("temperature")
    assert w.entries[0].settings.pos_color == "#0032f0"
    # the menu previews each palette as it would colour this window's 4 spectra
    i = combo.findData("titration")
    image = combo.itemIcon(i).pixmap(combo.iconSize()).toImage()
    shown = [image.pixelColor(k * 12 + 5, 5).name() for k in range(4)]
    assert shown == ["#000000", "#ff0000", "#00cc33", "#0000ff"]


def test_one_dataset_black_and_red(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    s = w.entries[0].settings
    assert (s.pos_color, s.neg_color) == ("#000000", "#d40000")


def test_series_colours_blue_to_red(qtbot, hub):
    w = _window(qtbot, hub, *[hsqc(seed=i) for i in range(3)])
    colors = [e.settings.pos_color for e in w.entries]
    assert colors[0] == "#0032f0" and colors[-1] == "#d40000"
    # the colour buttons show exactly the colour (no native gradient or hover tint)
    w.table.parentWidget().show()
    for e, wid in zip(w.entries, w.table._widgets, strict=True):
        for name in ("pos_color", "neg_color"):
            b = wid[name]
            b.resize(60, 24)
            shown = b.grab().toImage().pixelColor(30, 12).name()
            assert shown == getattr(e.settings, name)


def test_3d_planes_with_both_key_sets(qtbot, hub):
    w = _window(qtbot, hub, three_d())
    e = w.entries[0]
    assert e.view.plane_axis == 0  # dimension 3, 15N

    def plane():
        assert e.view.planes[0] == e.view.planes[1]  # one plane, not a stack
        return e.view.planes[0]

    p0 = plane()
    qtbot.keyClick(w.plot, Qt.Key.Key_Up)
    assert plane() == p0 + 1
    qtbot.keyClick(w.plot, Qt.Key.Key_PageDown, Qt.KeyboardModifier.ShiftModifier)
    assert plane() == p0 - 9
    qtbot.keyClick(w.plot, Qt.Key.Key_Plus)  # zoomed in: room to pan
    before = _ranges(w)
    qtbot.keyClick(w.plot, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)  # pans in Set 1
    assert plane() == p0 - 9 and _ranges(w)[2] < before[2]
    assert "15N" in w.plane_label.text()
    hub.set_keys("Set 2")
    qtbot.keyClick(w.plot, Qt.Key.Key_Up)  # pans in Set 2
    assert plane() == p0 - 9
    qtbot.keyClick(w.plot, Qt.Key.Key_PageUp)
    assert plane() == p0 - 8
    # planes through 13C instead, from the view tab: 13C was on y, so 15N moves to y
    combo = w.view_tab.nucleus["z"]
    combo.setCurrentIndex(combo.findText("13C"))
    combo.activated.emit(combo.currentIndex())
    assert (w.axes.x, w.axes.y, w.axes.z) == ("1H", "15N", "13C")
    assert (e.view.plane_axis, e.view.x, e.view.y) == (1, 2, 0)
    assert w.plot.getPlotItem().getAxis("left").labelText.startswith("¹⁵N")


def test_2d_window_ignores_plane_keys(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    assert not w.actions_["plane_next"].isVisible()
    before = _ranges(w)
    w.do("plane_next")
    np.testing.assert_allclose(_ranges(w), before)


def test_crosshairs_by_mouse_shared_by_nucleus(qtbot, hub):
    w2 = _window(qtbot, hub, hsqc())
    w3 = _window(qtbot, hub, three_d())
    w3.set_axes("1H", "13C", "15N")  # 13C-1H planes: shares only 1H
    qtbot.mouseClick(w2.plot.viewport(), Qt.MouseButton.LeftButton, pos=_viewport_pos(w2, 8.5, 120))
    ch = hub.workspace.crosshairs
    assert ch.get("black", "1H") == pytest.approx(8.5, abs=0.02)
    assert ch.get("black", "15N") == pytest.approx(120, abs=0.2)
    v3, h3 = w3.lines["black"]
    assert v3.isVisible() and v3.value() == pytest.approx(ch.get("black", "1H"))
    assert not h3.isVisible()  # no 13C position yet
    vp = w2.plot.viewport()
    qtbot.mouseClick(vp, Qt.MouseButton.MiddleButton, pos=_viewport_pos(w2, 8.0, 118))
    assert ch.get("red", "1H") == pytest.approx(8.0, abs=0.02)
    qtbot.mouseClick(w2.plot.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.AltModifier,
                     pos=_viewport_pos(w2, 7.5, 115))  # fmt: skip
    assert ch.get("red", "1H") == pytest.approx(7.5, abs=0.02)
    text = w2.readout.text()
    assert text.startswith("8.4") or text.startswith("8.5")
    assert float(w2.readout.fields["red", "x"].text()) == pytest.approx(7.5, abs=0.02)
    assert "Hz" in text
    assert w2.readout.ratio.text() and w2.readout.intensity["red"].text()
    # expand to the box between them
    qtbot.keyClick(w2.plot, Qt.Key.Key_E)
    x0, x1, y0, y1 = _ranges(w2)
    assert (x0, x1) == pytest.approx(sorted([7.5, 8.5]), abs=0.03)
    # selection mode: clicks leave the crosshairs
    qtbot.keyClick(w2.plot, Qt.Key.Key_M)
    assert w2.mode == "select"
    qtbot.mouseClick(w2.plot.viewport(), Qt.MouseButton.LeftButton, pos=_viewport_pos(w2, 8.0, 119))
    assert ch.get("black", "1H") == pytest.approx(8.5, abs=0.02)


def _wheel(w, delta, modifiers=Qt.KeyboardModifier.NoModifier, x=8.0, y=55.0):
    """A mouse-wheel turn over (x, y) ppm (a 13C-1H plane by default)."""
    pos = QtCore.QPointF(_viewport_pos(w, x, y))
    ev = QtGui.QWheelEvent(pos, QtCore.QPointF(w.plot.viewport().mapToGlobal(pos.toPoint())),
                           QtCore.QPoint(0, 0), QtCore.QPoint(0, delta), Qt.MouseButton.NoButton,
                           modifiers, Qt.ScrollPhase.NoScrollPhase, False)  # fmt: skip
    QtCore.QCoreApplication.sendEvent(w.plot.viewport(), ev)


def test_wheel_levels_pans_zooms_and_steps_planes(qtbot, hub):
    w = _window(qtbot, hub, three_d())
    w.set_axes("1H", "13C", "15N")
    s = w.entries[0].settings
    level = s.level
    _wheel(w, 120)  # away from you: the level up, out of the noise
    assert s.level == pytest.approx(level * s.climb)
    for _ in range(4):  # a trackpad's small steps add up to whole notches
        _wheel(w, -60)
    assert s.level == pytest.approx(level / s.climb)
    assert w.table._widgets[0]["level"].value() == pytest.approx(s.level, rel=1e-6)
    w.do("zoom_in")  # room to pan
    w.do("zoom_in")
    w.do("pan_down")
    before = _ranges(w)
    _wheel(w, -120, Qt.KeyboardModifier.ShiftModifier)  # towards you: see lower down
    after = _ranges(w)
    assert after[2] > before[2] and after[0] == pytest.approx(before[0])
    _wheel(w, 120, Qt.KeyboardModifier.ControlModifier, x=8.0, y=55.0)  # zoom in about the mouse
    zoomed = _ranges(w)
    assert zoomed[1] - zoomed[0] < after[1] - after[0]
    assert zoomed[0] < 8.0 < zoomed[1]
    p = w.entries[0].view.planes[0]
    _wheel(w, 120, Qt.KeyboardModifier.AltModifier)
    assert w.entries[0].view.planes[0] == p + 1
    assert s.level == pytest.approx(level / s.climb)  # none of these moved the levels


def test_one_level_for_a_series(qtbot, hub):
    """Spectra with different noise drawn at the same level, climb and lines, so intensities
    compare directly; the automatic level is each one's own noise again."""
    w = _window(qtbot, hub, hsqc(noise=1.0), hsqc(noise=3.0, seed=1), hsqc(noise=4.0, seed=2))
    a, b, c = (e.settings for e in w.entries)
    assert b.level == pytest.approx(3 * a.level, rel=0.2)  # automatic: own noise
    # levels read in a power of ten fixed for the window: the median noise is 3, so the
    # automatic level there (15) reads 1.5 x 10^1
    assert w.level_exponent == 1
    col = w.table.COLUMNS.index("level")
    assert w.table.grid.horizontalHeaderItem(col).text() == "level (×10¹)"
    box = w.table._widgets[1]["level"]
    assert box.text() == f"{b.level / 10:.4g}"
    box.lineEdit().setText("2.5")  # typed in the window's unit; changes on Enter
    box.interpretText()
    w.table._widgets[1]["count"].setValue(8)
    assert b.level == 25.0 and b.count == 8 and w.table.grid.currentRow() == 1
    w.table.same_as_current()  # the row last edited
    assert [(s.level, s.climb, s.count) for s in (a, b, c)] == [(25.0, 1.2, 8)] * 3
    assert [s.in_noise(e.dataset) for s, e in zip((a, b, c), w.entries, strict=True)] == \
        pytest.approx([25.0, 25 / 3, 25 / 4], rel=0.2)
    w.do("levels_up")  # all together, still equal
    assert a.level == b.level == c.level == pytest.approx(30.0)
    assert box.text() == "3" and w.level_exponent == 1  # the unit stays
    box.stepBy(-1)  # the box's arrows: one climb step
    assert b.level == pytest.approx(25.0)
    w.table._automatic()
    assert [s.level for s in (a, b, c)] == pytest.approx([5 * e.dataset.noise
                                                          for e in w.entries])
    assert c.count == 8  # the lines are kept


def test_selected_datasets_are_what_changes(qtbot, hub):
    w = _window(qtbot, hub, hsqc(), hsqc(seed=1), three_d(), three_d(seed=1))
    a, b, c, d = (e.settings for e in w.entries)
    assert all(s.selected for s in (a, b, c, d))  # all selected to start with
    w.table._widgets[1]["selected"].setChecked(False)
    w.table._widgets[3]["selected"].setChecked(False)
    b_count = b.count
    before = [s.level for s in (a, b, c, d)]
    w.do("levels_up")  # keys, scrolling and toolbar
    assert [s.level for s in (a, b, c, d)] == pytest.approx(
        [before[0] * 1.2, before[1], before[2] * 1.2, before[3]])  # fmt: skip
    # the controls under the table: every selected dataset
    w.table.controls["climb"].setValue(1.5)
    w.table.controls["count"].setValue(10)
    w.table.controls["width"].setValue(2.0)
    assert (a.climb, a.count, a.width) == (1.5, 10, 2.0) == (c.climb, c.count, c.width)
    assert (b.climb, b.count, b.width) == (1.2, b_count, 1.0)
    w.table._automatic()
    assert b.level == before[1] and a.level == pytest.approx(5 * w.entries[0].dataset.noise)
    # planes: z is the window's, so every 3D steps (by ppm), selected or not
    planes = [e.view.planes[0] for e in w.entries[2:]]
    w.step_planes(1)
    assert [e.view.planes[0] for e in w.entries[2:]] == [p + 1 for p in planes]
    # nothing selected: nothing changes, and the window says so
    for i in (0, 2):
        w.table._widgets[i]["selected"].setChecked(False)
    assert not w.table.controls["climb"].isEnabled()
    levels = [s.level for s in (a, b, c, d)]
    w.do("levels_up")
    assert [s.level for s in (a, b, c, d)] == levels
    assert "no datasets selected" in w.statusBar().currentMessage()


def test_auto_contours_button_and_panel_controls(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    s, d = w.entries[0].settings, w.entries[0].dataset
    lines = w.table._widgets[0]["count"]
    climb = w.table._widgets[0]["climb"]
    lines.setValue(3)  # too few to reach the top
    climb.stepBy(-1)  # the climb steps by 0.01
    assert (s.count, s.climb) == (3, pytest.approx(1.19))
    assert lines.minimum() == 1 and lines.specialValueText() == ""  # no "to top"
    buttons = {b.text(): b for b in w.table.findChildren(QtWidgets.QPushButton)}
    assert "Levels -" in buttons and "Levels +" in buttons  # as on the toolbar
    buttons["Auto contours"].click()
    assert lines.value() == s.count and climb.value() == pytest.approx(s.climb)
    lv = s.levels(d)
    assert lv[-1] <= d.top < lv[-1] * s.climb  # the lines reach the top


def test_switching_windows_does_not_redraw_the_spectrum(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    other = QtWidgets.QWidget()
    qtbot.addWidget(other)
    other.show()
    painted = []
    w.plot.painted.connect(painted.append)
    for i in range(6):
        (other if i % 2 == 0 else w).activateWindow()
        for _ in range(5):
            QtWidgets.QApplication.processEvents()
    assert QtWidgets.QApplication.activeWindow() is w  # the switches happened
    assert painted == []
    # the window still works: keys and the mouse
    before = _ranges(w)
    qtbot.keyClick(w.plot, Qt.Key.Key_Plus)
    assert _ranges(w)[1] - _ranges(w)[0] < before[1] - before[0]
    qtbot.mouseClick(w.plot.viewport(), Qt.MouseButton.LeftButton, pos=_viewport_pos(w, 8.0, 120.0))
    assert hub.workspace.crosshairs.get("black", "1H") == pytest.approx(8.0, abs=0.05)


def test_after_wheel_pans_and_level_steps_the_screen_is_drawn_afresh(qtbot, hub):
    """Zoomed in (contour layers larger than the view), wheel pans and level steps must leave
    exactly what a fresh window draws at the same view: no stale or shifted pieces (as Qt's
    kept images left, 14 Dec 2026)."""
    rng = np.random.default_rng(3)
    peaks = [(float(n), float(h), 100.0) for n, h in zip(rng.uniform(108, 132, 40),
                                                         rng.uniform(6.5, 9.5, 40), strict=True)]
    spectra = [hsqc(peaks=peaks, seed=s) for s in (0, 1)]
    w = _window(qtbot, hub, *spectra)
    w.vb.setRange(xRange=(7.0, 9.0), yRange=(112.0, 124.0), padding=0)
    QtWidgets.QApplication.processEvents()
    shift = Qt.KeyboardModifier.ShiftModifier
    for i in range(8):
        _wheel(w, -120, shift, x=8.0, y=118.0)
        QtWidgets.QApplication.processEvents()
        _wheel(w, -120 if i % 2 else 120, x=8.0, y=118.0)  # a level step
        QtWidgets.QApplication.processEvents()
        _wheel(w, 120 if i % 3 == 0 else -120, shift, x=8.0, y=118.0)
        QtWidgets.QApplication.processEvents()
    w.finish_contours()
    QtWidgets.QApplication.processEvents()
    shot = w.plot.viewport().grab().toImage()
    fresh = _window(qtbot, hub, *spectra)
    for a, b in zip(fresh.entries, w.entries, strict=True):
        a.settings.level = b.settings.level
    fresh.redraw_contours()
    fresh.vb.setRange(xRange=w.vb.viewRange()[0], yRange=w.vb.viewRange()[1], padding=0)
    fresh.finish_contours()
    QtWidgets.QApplication.processEvents()
    assert fresh.plot.viewport().grab().toImage() == shot


def test_view_tab_ranges_quick_ranges_and_overview(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    tab = w.view_tab
    assert not tab.nucleus["z"].isEnabled()  # a 2D window: no planes
    tab.low["x"].setText("7.5")
    tab.high["x"].setText("9.0")
    tab.low["x"].editingFinished.emit()
    x0, x1, y0, y1 = _ranges(w)
    assert (x0, x1) == pytest.approx((7.5, 9.0))
    assert tab.high["x"].text() == "9.000"  # the boxes follow the view
    tab.quick_range("y", "first half")  # the first points: higher ppm
    assert _ranges(w)[2:] == pytest.approx(((105.3 + 135.0) / 2, 135.0))
    tab.quick_range("x", "full")
    assert _ranges(w)[:2] == pytest.approx((6.02, 10.0))
    # the overview: a click centres the view there
    tab.quick_range("x", "first half")
    w.view_tab.overview.resize(200, 120)
    pos = w.view_tab.overview._to_widget(7.0, 120.0)
    qtbot.mouseClick(w.view_tab.overview, Qt.MouseButton.LeftButton, pos=pos.toPoint())
    x0, x1, y0, y1 = _ranges(w)
    assert (x0 + x1) / 2 == pytest.approx(7.0, abs=0.05)
    assert (y0 + y1) / 2 == pytest.approx(120.0, abs=0.5)


def test_z_range_shows_a_plane_or_a_stack(qtbot, hub):
    w = _window(qtbot, hub, three_d(), three_d(seed=1))
    w.set_axes("1H", "13C", "15N")  # 13C-1H planes through 15N, 0.3 ppm apart
    tab = w.view_tab
    one = w.n_vertices
    tab.set_range("z", 115.0, 125.0)  # a stack: every plane in the range, in both 3Ds
    assert all(e.view.planes[1] - e.view.planes[0] + 1 == 33 for e in w.entries)
    assert w.n_vertices > one and "planes" in w.plane_label.text()
    assert tab.low["z"].text() == "115.000" and "planes" in tab.planes_label.text()
    # stepping moves the whole stack one plane
    first = w.entries[0].view.planes
    w.do("plane_next")
    assert w.entries[0].view.planes == (first[0] + 1, first[1] + 1)
    # quick ranges for z
    tab.quick_range("z", "first plane")
    assert w.entries[0].view.planes == (0, 0)
    tab.quick_range("z", "full")  # every plane
    assert w.entries[0].view.planes == (0, N_PLANES - 1)
    tab.quick_range("z", "centre plane")
    assert w.entries[0].view.planes == (N_PLANES // 2, N_PLANES // 2)
    # the z bar: a click moves the planes there
    tab.zbar.resize(300, 22)
    f = tab.zbar._frame()
    qtbot.mouseClick(tab.zbar, Qt.MouseButton.LeftButton,
                     pos=QtCore.QPoint(int(f.left()), int(f.center().y())))  # fmt: skip
    assert w.entries[0].view.planes == (0, 0)  # the high-ppm end: the first plane


def test_a_dataset_without_the_window_nuclei_is_not_shown(qtbot, hub):
    w = _window(qtbot, hub, three_d())
    w.set_axes("1H", "13C", "15N")
    e = w.add_dataset(hub.workspace.add(Dataset.from_spectrum(hsqc())))  # 1H x 15N only
    assert e.view is None and not any(i.isVisible() for i in e.items.values())
    assert "not shown" in w.statusBar().currentMessage()
    w.set_axes("1H", "15N", "13C")  # now it fits: an HSQC over the 3D's 15N-1H planes
    assert e.view is not None and e.items[1].isVisible()


def test_contours_in_the_background_with_progress_stop_and_a_cap(qtbot, hub, monkeypatch):
    from nmrawr.gui import spectra_window as swm

    monkeypatch.setattr(swm, "INLINE_MS", 0)  # one plane at once, the rest in the background
    monkeypatch.setattr(swm, "TICK_MS", 0)  # one plane per slice
    monkeypatch.setattr(swm, "SHOW_EVERY_MS", 0)
    w = _window(qtbot, hub, three_d())
    w.set_axes("1H", "13C", "15N")
    w.finish_contours()
    w.view_tab.quick_range("z", "full")  # a stack of all 100 planes
    assert w.drawing and w.progress.isVisible() and w.stop_button.isVisible()
    assert w.progress.maximum() == N_PLANES - 1  # the middle plane was cached
    qtbot.waitUntil(lambda: w.progress.value() >= 10)
    item = w.entries[0].items[1]
    assert item.key is None and item.n_vertices > 0  # drawn in part, as it comes
    # a newer request replaces the pending work instead of adding to it
    for _ in range(5):
        w.do("levels_up")
    assert len(w._queue) <= N_PLANES
    # Esc stops; what is drawn stays
    qtbot.waitUntil(lambda: w.progress.value() >= 60)  # past the peak at 120 ppm (plane 50)
    before = item.n_vertices
    qtbot.keyClick(w.plot, Qt.Key.Key_Escape)
    assert not w.drawing and not w.progress.isVisible() and not w.stop_button.isVisible()
    assert "stopped" in w.statusBar().currentMessage()
    assert item.n_vertices >= before > 0 and item.key is None
    # started again (a level step) and left to finish: the whole stack, complete
    w.do("levels_down")
    qtbot.waitUntil(lambda: not w.drawing, timeout=20000)
    assert item.key is not None
    whole = item.n_vertices
    # the same as computed all at once
    w2 = _window(qtbot, hub, three_d())
    w2.set_axes("1H", "13C", "15N")
    w2.entries[0].settings.level = w.entries[0].settings.level
    w2.view_tab.quick_range("z", "full")
    w2.finish_contours()
    assert w2.entries[0].items[1].n_vertices == whole
    # past the vertex cap, drawing stops and says why
    monkeypatch.setattr(swm, "MAX_DRAWN_VERTICES", 10)
    w.do("levels_down")
    qtbot.waitUntil(lambda: not w.drawing, timeout=20000)
    assert "limit" in w.statusBar().currentMessage()


def test_level_step_on_an_overlay_draws_every_dataset(qtbot, hub, monkeypatch):
    """A level step on an overlay computed over several slices draws every dataset, also those
    computed in a slice that ended before partial results were due (BARD1 six-HSQC overlay,
    16 Dec 2026: the middle datasets were left without contours until "shown" was toggled)."""
    from nmrawr.gui import spectra_window as swm

    monkeypatch.setattr(swm, "INLINE_MS", 0)
    monkeypatch.setattr(swm, "TICK_MS", 0)  # one plane per slice
    monkeypatch.setattr(swm, "SHOW_EVERY_MS", 1e6)  # partial results only in the first slice
    w = _window(qtbot, hub, *[hsqc() for _ in range(4)])
    w.finish_contours()
    assert all(e.items[1].n_vertices > 0 for e in w.entries)
    for e in w.entries:
        e.settings.step(1)
    w.levels_changed(list(w.entries))
    qtbot.waitUntil(lambda: not w.drawing, timeout=20000)
    for e in w.entries:
        assert e.items[1].isVisible() and e.items[1].key is not None
        assert e.items[1].n_vertices > 0


def _homonuclear():
    from nmrawr.spectrum import Axis, Spectrum

    h1 = Axis("H", 120, 600.0, 6000.0, 10.0, 0.0, "1H")
    hn = Axis("HN", 150, 600.0, 6000.0, 10.0, 0.0, "1H")
    c = Axis("C", 40, 150.9, 150.9 * 70, 75.0, 0.0, "13C")
    rng = np.random.default_rng(0)
    cosy = Spectrum(rng.normal(size=(120, 150)), (h1, hn), name="cosy")
    hcch = Spectrum(rng.normal(size=(120, 40, 150)), (h1, c, hn), name="hcch")
    return cosy, hcch


def test_two_1h_axes_crosshairs_linked_per_axis(qtbot, hub):
    cosy, hcch = _homonuclear()
    hsqc_w = _window(qtbot, hub, hsqc())
    for sp in (cosy, hcch):
        w = _window(qtbot, hub, sp)
        if sp.ndim == 3:  # by default 13C up (dimension 2): 1H-1H planes through 13C
            assert (w.axes.x, w.axes.y, w.axes.z) == ("1H", "13C", "1H")
            w.set_axes("1H", "1H", "13C")
        assert (w.axes.x, w.axes.y) == ("1H", "1H")
        plot = w.plot.getPlotItem()
        assert plot.getAxis("bottom").labelText == "¹H (HN), ppm"  # an informative label
        # "H" says nothing: its dimension number (the first array axis: the last dimension)
        assert plot.getAxis("left").labelText == f"¹H (dim {sp.ndim}), ppm"
        # x linked, y the window's own: a click puts each line where it was clicked
        assert w.axes.linked("x") and not w.axes.linked("y")
        w.place_crosshair("black", QtCore.QPointF(8.0, 4.0))
        v, h = w.lines["black"]
        assert (v.value(), h.value()) == pytest.approx((8.0, 4.0))
        assert hsqc_w.lines["black"][0].value() == pytest.approx(8.0)  # the HSQC follows x
        assert w.readout.text().startswith("8.0000 4.0000")
        # link y instead: it follows the shared 1H (the HSQC's), x keeps its place
        w.view_tab.linked["y"].setChecked(True)
        assert not w.axes.linked("x") and not w.view_tab.linked["x"].isChecked()
        hsqc_w.place_crosshair("black", QtCore.QPointF(7.5, 120.0))
        assert (v.value(), h.value()) == pytest.approx((8.0, 7.5))
        # choosing the nucleus on a row keeps 1H on both (the dataset has two)
        combo = w.view_tab.nucleus["y"]
        combo.setCurrentIndex(combo.findText("1H"))
        combo.activated.emit(combo.currentIndex())
        assert (w.axes.x, w.axes.y) == ("1H", "1H")


def test_dimension_dropdowns_per_dataset(qtbot, hub):
    cosy, _ = _homonuclear()
    w = _window(qtbot, hub, cosy)
    e = w.entries[0]
    assert (e.view.x, e.view.y) == (1, 0)  # the direct 1H (HN) across
    x_combo = w.view_tab.mapping.cellWidget(0, 1)
    x_combo.setCurrentIndex(x_combo.findData(0))
    x_combo.activated.emit(x_combo.currentIndex())  # H across: HN goes up (a swap)
    assert (e.view.x, e.view.y) == (0, 1)
    assert w.plot.getPlotItem().getAxis("bottom").labelText == "¹H (dim 2), ppm"
    # any dimension may be chosen; a nucleus that differs from the window's is marked
    w2 = _window(qtbot, hub, hsqc())
    e2 = w2.entries[0]
    x2 = w2.view_tab.mapping.cellWidget(0, 1)
    x2.setCurrentIndex(x2.findData(0))  # the 15N dimension on the 1H axis
    x2.activated.emit(x2.currentIndex())
    assert (e2.view.x, e2.view.y) == (0, 1)
    marked = w2.view_tab.mapping.cellWidget(0, 1)
    assert "1H window axis, dimension of 15N" in marked.toolTip() and marked.styleSheet()
    # a dataset not shown (axes differ) is shown once its dimensions are chosen
    w3 = _window(qtbot, hub, three_d())
    w3.set_axes("1H", "13C", "15N")
    e3 = w3.add_dataset(hub.workspace.add(Dataset.from_spectrum(hsqc())))
    assert e3.view is None
    w3.set_dims(e3, (1, 0, None))
    assert e3.view is not None and e3.items[1].isVisible()


def test_contours_panel_comes_back_after_closing(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    dock = w.settings_dock
    assert dock.isVisible()
    assert [w.tabs.tabText(i) for i in range(w.tabs.count())] == ["Contours", "View", "Peaks"]
    dock.close()
    assert not dock.isVisible()
    show = next(a for a in w.toolbar.actions() if a.text() == "Settings")
    # at the right end, toggles: Settings, then the analysis flyout (hidden to start)
    assert w.toolbar.actions()[-2] is show and show.isCheckable()
    assert w.toolbar.actions()[-1].text() == "Analysis" and not w.analysis_dock.isVisible()
    assert not show.isChecked()
    show.trigger()
    assert dock.isVisible() and show.isChecked()


def test_redraws_are_timed_and_summarised(qtbot, hub, caplog):
    w = _window(qtbot, hub, hsqc())
    # the contours were computed for the first drawing: the time per plane until a view
    # change computes none (a repaint no gesture caused keeps it)
    w.plot.viewport().repaint()
    text = w.timing_label.text()
    assert text.startswith("draw ") and " ms · contours " in text and text.endswith("ms/plane")
    w.cause = "pan"
    w.plot.viewport().repaint()
    assert w.timing.history.get("pan")
    assert "contours" not in w.timing_label.text() and "(" not in w.timing_label.text()
    w.plot.viewport().repaint()  # not a gesture (a tooltip, focus): not counted as a pan
    assert len(w.timing.history["pan"]) == 1 and w.timing.history.get("other")
    assert not any(it.acceptHoverEvents() and it.isVisible() for it in w.plot.scene().items())
    with caplog.at_level(logging.INFO, logger="nmrawr.gui.timing"):
        w.timing.flush()
    assert "pan:" in caplog.text and "redraws" in caplog.text
    assert w.timing_label.text().startswith("draw ")


def test_bench_steps(qtbot, hub):
    w = _window(qtbot, hub, three_d())
    results = dict(bench_window(w, n=3))
    assert {"whole spectrum, pan", "8 x zoom, pan", "plane step, cached"} <= set(results)
    assert all(len(v) and np.all(v >= 0) for v in results.values())


def test_main_window_opens_lists_and_logs(qtbot, hub, monkeypatch, tmp_path):
    monkeypatch.setattr("nmrawr.gui.model.io.read_spectrum", lambda path: hsqc())
    # the files are fakes: read whole (by the fake), not their axes first
    monkeypatch.setattr("nmrawr.gui.model.io.read_spectrum_axes", lambda path: None)
    main = MainWindow(hub)
    qtbot.addWidget(main)
    p = tmp_path / "a.nv"
    p.write_text("")
    opened = main.open_paths([p, p])
    assert len(hub.workspace.datasets) == 1 and opened[0] is opened[1]
    assert "opened a" in main.log_pane.toPlainText()
    main.datasets.topLevelItem(0).setSelected(True)
    w = main.new_window()
    qtbot.addWidget(w)
    assert main.windows.count() == 1 and w.entries[0].dataset is opened[0]
    w.close()
    assert main.windows.count() == 0
    main.close()


@pytest.mark.skipif(not FIMH.exists(), reason="FimH spectra not found")
def test_fimh_overlay(qtbot, hub):
    datasets = [hub.workspace.open(FIMH / f"{t}K.nv") for t in (283, 298, 313)]
    w = hub.new_window(datasets)
    qtbot.addWidget(w)
    w.show()
    assert w.n_vertices > 100_000
    assert w.nuclei() == ("1H", "15N")


def _mouse(w, kind, pos, button, buttons):
    vp = w.plot.viewport()
    p = QtCore.QPointF(pos)
    ev = QtGui.QMouseEvent(kind, p, QtCore.QPointF(vp.mapToGlobal(pos)), button, buttons,
                           Qt.KeyboardModifier.NoModifier)  # fmt: skip
    QtCore.QCoreApplication.sendEvent(vp, ev)


def test_crosshair_follows_a_drag(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    left = Qt.MouseButton.LeftButton
    a, b = _viewport_pos(w, 9.0, 125.0), _viewport_pos(w, 7.0, 110.0)
    _mouse(w, QtCore.QEvent.Type.MouseButtonPress, a, left, left)
    for t in np.linspace(0.1, 1.0, 10):
        p = QtCore.QPoint(int(a.x() + t * (b.x() - a.x())), int(a.y() + t * (b.y() - a.y())))
        _mouse(w, QtCore.QEvent.Type.MouseMove, p, Qt.MouseButton.NoButton, left)
    _mouse(w, QtCore.QEvent.Type.MouseButtonRelease, b, left, Qt.MouseButton.NoButton)
    ch = hub.workspace.crosshairs
    assert ch.get("black", "1H") == pytest.approx(7.0, abs=0.02)
    assert ch.get("black", "15N") == pytest.approx(110.0, abs=0.2)
    assert w.vb.viewRange()[0] == pytest.approx([6.02, 10.0])  # the drag did not pan


# ---------------------------------------------------------------------- sessions


def _fake_files(tmp_path, monkeypatch, spectra: dict):
    """Files named after ``spectra``'s keys, read as those spectra."""
    from nmrawr.gui import session as sessions  # noqa: F401 (the module under test)

    monkeypatch.setattr("nmrawr.gui.model.io.read_spectrum",
                        lambda path: spectra[Path(path).stem])  # fmt: skip
    # the files are fakes: read whole (by the fake), not their axes first
    monkeypatch.setattr("nmrawr.gui.model.io.read_spectrum_axes", lambda path: None)
    paths = {}
    for name in spectra:
        p = tmp_path / "data" / f"{name}.nv"
        p.parent.mkdir(exist_ok=True)
        p.write_text("")
        paths[name] = p
    return paths


def _comparable(state):
    """A window's saved state without its place on the screen (the offscreen platform moves
    windows as it likes)."""
    import dataclasses

    return dataclasses.replace(state, geometry=None)


def test_session_round_trip(qtbot, hub, tmp_path, monkeypatch):
    from nmrawr.gui import session as sessions

    paths = _fake_files(tmp_path, monkeypatch,
                        {"a": hsqc(), "b": hsqc(seed=1), "c": three_d()})  # fmt: skip
    a, b, c = (hub.workspace.open(paths[n]) for n in "abc")
    w1 = hub.new_window([a, b])
    w2 = hub.new_window([c, a])
    for w in (w1, w2):
        qtbot.addWidget(w)
        w.show()
    # an overlay with its own palette, a colour and level set by hand, zoomed
    w1.set_palette("titration")
    w1.entries[1].settings.pos_color = "#00aa00"
    w1.entries[1].settings.step(3)
    w1.entries[0].settings.shown = False
    w1.redraw_contours()
    w1.vb.setRange(xRange=(7.5, 8.5), yRange=(125.0, 115.0), padding=0)
    w1.settings_dock.hide()
    # a 3D: planes through 13C as a stack, an axis unlinked with its own crosshair
    w2.set_axes("1H", "15N", "13C")
    w2.set_z_range(50.0, 60.0)
    w2.set_linked("y", False)
    w2.local_crosshairs["black"]["y"] = 121.5
    w2.set_mode("select")
    w2.tabs.setCurrentIndex(1)
    hub.place_crosshair("red", {"1H": 8.1, "13C": 54.0})
    for w in (w1, w2):
        w.finish_contours()

    file = sessions.save(hub.session(), tmp_path / "s")
    saved = [w.state({id(d): i for i, d in enumerate((a, b, c))}) for w in (w1, w2)]

    fresh = Hub()
    windows = fresh.restore(sessions.load(file))
    for w in windows:
        qtbot.addWidget(w)
        w.show()
        w.finish_contours()
    assert [w.title for w in windows] == [w1.title, w2.title]
    assert len(fresh.workspace.datasets) == 3  # each read once, though in two windows
    order = [d.name for d in fresh.workspace.datasets]
    assert order == ["a", "b", "c"]
    index = {id(d): i for i, d in enumerate(fresh.workspace.datasets)}
    for before, w in zip(saved, windows, strict=True):
        after = w.state(index)
        assert _comparable(after) == _comparable(before)
    r1, r2 = windows
    np.testing.assert_allclose(r1.vb.viewRange(), w1.vb.viewRange(), atol=1e-9)
    assert r1.settings_dock.isHidden() and not r2.settings_dock.isHidden()
    assert r2.tabs.tabText(r2.tabs.currentIndex()) == "View"
    assert r2.entries[0].view.planes == w2.entries[0].view.planes  # the stack
    assert r2.entries[0].view.planes[0] < r2.entries[0].view.planes[1]
    assert r2.crosshair("black")[1] == 121.5 and r2.crosshair("red")[0] == 8.1
    # what is drawn matches: the same contour vertices in each window
    assert r1.n_vertices == w1.n_vertices and r2.n_vertices == w2.n_vertices
    # a new window after the restore does not take a restored title
    assert fresh.new_window([fresh.workspace.datasets[0]]).title not in {w1.title, w2.title}
    fresh.windows[-1].close()


def test_session_needs_files(qtbot, hub):
    _window(qtbot, hub, hsqc())  # made in memory, not read from a file
    with pytest.raises(ValueError, match="not read from a file"):
        hub.session()


def test_main_window_session_with_moved_files(qtbot, hub, tmp_path, monkeypatch):
    import shutil

    paths = _fake_files(tmp_path, monkeypatch, {"a": hsqc(), "b": hsqc(seed=1)})
    main = MainWindow(hub)
    qtbot.addWidget(main)
    opened = main.open_paths(list(paths.values()))
    w = hub.new_window(opened)
    qtbot.addWidget(w)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "sessions" / "x"), ""))  # fmt: skip
    (tmp_path / "sessions").mkdir()
    saved = main.save_session()
    assert saved == tmp_path / "sessions" / "x.nmrsession" and main.session_path == saved
    assert main.save_session() == saved  # saved again without asking
    assert "x.nmrsession" in main.windowTitle()

    shutil.move(tmp_path / "data", tmp_path / "moved")
    asked = []

    def locate(ref, folder):
        asked.append(ref.name)
        return str(tmp_path / "moved" / "a.nv")

    monkeypatch.setattr(main, "ask_locate", locate)
    hub.workspace.datasets.clear()  # as in a new start of the viewer
    windows = main.open_session(saved)
    for x in windows:
        qtbot.addWidget(x)
    assert asked == ["a"]  # b was found by the same move
    assert not w.isVisible() and hub.windows == windows  # the open window was closed
    assert [e.dataset.path for e in windows[0].entries] == [
        str(tmp_path / "moved" / "a.nv"), str(tmp_path / "moved" / "b.nv")]

    # nothing found: the dataset is left out and the window opens with the rest
    shutil.move(tmp_path / "moved" / "b.nv", tmp_path / "gone.nv")
    monkeypatch.setattr(main, "ask_locate", lambda ref, folder: None)
    hub.workspace.datasets.clear()
    main.session_path = None
    windows = main.open_session(tmp_path / "sessions" / "x.nmrsession")
    for x in windows:
        qtbot.addWidget(x)
    # the session still names the old folder; a.nv is asked for again and refused too
    assert windows[0].entries == []
    main.close()


def test_crosshair_fields_typed_in_move_the_crosshairs(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    other = _window(qtbot, hub, hsqc())
    bar = w.readout
    assert "#d62728" in bar.fields["red", "x"].styleSheet()  # text in the crosshair's colour
    # typed in and Enter: the crosshair goes there, in every window sharing the nucleus
    field = bar.fields["black", "x"]
    field.setFocus()
    qtbot.keyClicks(field, "8.25")
    qtbot.keyClick(field, Qt.Key.Key_Return)
    assert hub.workspace.crosshairs.get("black", "1H") == pytest.approx(8.25)
    assert other.lines["black"][0].value() == pytest.approx(8.25)
    # outside the view: this window moves to it, keeping the zoom
    w.vb.setRange(xRange=(7.0, 7.5), yRange=(110, 115), padding=0)
    field = bar.fields["red", "y"]
    field.setFocus()
    field.selectAll()
    qtbot.keyClicks(field, "121.5")
    qtbot.keyClick(field, Qt.Key.Key_Return)
    assert hub.workspace.crosshairs.get("red", "15N") == pytest.approx(121.5)
    x0, x1, y0, y1 = _ranges(w)
    assert (y0, y1) == pytest.approx((119.0, 124.0), abs=1e-6)
    assert (x0, x1) == pytest.approx((7.0, 7.5), abs=1e-6)
    # Esc puts back what is shown
    field.selectAll()
    qtbot.keyClicks(field, "99")
    qtbot.keyClick(field, Qt.Key.Key_Escape)
    assert field.text() == "121.5000"
    assert hub.workspace.crosshairs.get("red", "15N") == pytest.approx(121.5)
    # both crosshairs on both axes: Δ in Hz, the intensities and their ratio
    w.place_crosshair("red", QtCore.QPointF(8.0, 121.5))
    w.place_crosshair("black", QtCore.QPointF(8.25, 120.0))
    sf = w.entries[0].view.x_axis(w.entries[0].dataset).sf
    assert float(bar.delta["x"].text()) == pytest.approx(-0.25 * sf, abs=0.01)
    assert "ppm" in bar.delta["x"].toolTip()
    assert bar.intensity["black"].text() and bar.ratio.text()


def test_crosshair_bar_text(qtbot):
    from nmrawr.gui.readout import CrosshairBar
    from tests.test_gui_model import H

    bar = CrosshairBar(lambda *a: None)
    qtbot.addWidget(bar)
    pos = {"black": (8.2, 120.0), "red": (8.0, None)}
    bar.show_state(pos, (H, N), {"black": 10.0, "red": 5.0}, "hsqc")
    assert bar.text() == ("8.2000 120.0000  8.0000 -  Δx -120.00 Hz  Δy - Hz  Int. 10 5  "
                          "red/black 0.5")
    bar.show_state({"black": (8.2, 120.0), "red": (8.0, 118.0)}, (H, N))
    assert bar.delta["y"].text() == "-121.60" and "-2.0000 ppm" in bar.delta["y"].toolTip()
    assert bar.ratio.text() == "" and bar.intensity["black"].text() == ""


def test_plane_step_shows_contour_time_only_when_computed(qtbot, hub):
    w = _window(qtbot, hub, three_d())
    w.step_planes(1)  # first visit: computed
    w.plot.viewport().repaint()
    assert "contours" in w.timing_label.text()
    w.step_planes(-1)  # back: cached
    w.plot.viewport().repaint()
    assert "contours" not in w.timing_label.text()


def test_level_steps_build_one_path_and_come_together(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    item = w.entries[0].items[1]
    n_levels = len(item.level_vertices)
    assert item.built == n_levels  # the first drawing: a path per level
    w.do("levels_up")
    w.finish_contours()
    assert item.built <= 1  # a new top level at most; the others kept
    w.do("levels_down")
    w.finish_contours()
    assert item.built == 0  # the lowest level's path was kept for stepping back
    # steps that come before the redraw are drawn together, at the last level
    calls = []
    orig = w.redraw_contours
    w.redraw_contours = lambda entries=None: (calls.append(1), orig(entries))
    for _ in range(3):
        w.do("levels_down")
    assert w.drawing and not calls  # not drawn yet: the level waits for the input
    qtbot.waitUntil(lambda: not w.drawing)
    assert len(calls) == 1
    assert item.key[-1][0] == pytest.approx(level_key(w.entries[0].settings.levels(
        w.entries[0].dataset)[0]))  # fmt: skip


def test_level_brake_and_back_at_the_limit(qtbot, hub, monkeypatch):
    from nmrawr.gui import spectra_window as swm

    w = _window(qtbot, hub, three_d())
    w.set_axes("1H", "13C", "15N")
    w.view_tab.quick_range("z", "full")
    w.finish_contours()
    e = w.entries[0]
    level = e.settings.level
    # the next step down would pass the limit: the wheel stops there and says why
    monkeypatch.setattr(swm, "MAX_DRAWN_VERTICES", int(w.n_vertices * 1.05))
    w.do("levels_down")
    assert e.settings.level == level and not w.drawing
    assert "levels not lowered" in w.statusBar().currentMessage()
    # past the estimate (several steps, a part-drawn stack) the limit is met while drawing:
    # the levels go back to the last complete drawing
    monkeypatch.setattr(w, "_too_many_below", lambda chosen: "")
    monkeypatch.setattr(swm, "INLINE_MS", 0)
    monkeypatch.setattr(swm, "TICK_MS", 0)
    for _ in range(4):
        w.do("levels_down")
    qtbot.waitUntil(lambda: not w.drawing, timeout=20000)
    assert e.settings.level == pytest.approx(level)
    assert "levels back to" in w.statusBar().currentMessage()
    assert e.items[1].key is not None  # complete


def test_save_session_question_and_recent_sessions(qtbot, hub, tmp_path, monkeypatch):
    paths = _fake_files(tmp_path, monkeypatch, {"a": hsqc(), "b": hsqc(seed=1)})
    settings = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.Format.IniFormat)
    main = MainWindow(hub, settings)
    qtbot.addWidget(main)
    main.show()
    assert not main.session_unsaved  # no windows: nothing to lose
    w = hub.new_window(main.open_paths(list(paths.values())))
    qtbot.addWidget(w)
    w.show()
    assert main.session_unsaved  # never saved
    asked = []

    def answer(reply):
        return lambda verb, session, lists: (asked.append(verb), reply)[1]

    cancel, discard = None, (False, [])

    # Quit, Cancel: nothing closes
    monkeypatch.setattr(main, "ask_unsaved", answer(cancel))
    main.close()
    assert main.isVisible() and w.isVisible() and asked == ["Quit"]
    # Save: saved (the file chosen), then it may close; File, Open recent lists it
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "s1"), ""))  # fmt: skip
    monkeypatch.setattr(main, "ask_unsaved", answer((True, [])))
    assert main.may_close_session("Quit")
    assert main.session_path == tmp_path / "s1.nmrsession" and not main.session_unsaved
    assert main.recent == [str(tmp_path / "s1.nmrsession")]
    # looking around is not a change; the work is
    w.vb.setRange(xRange=(7.5, 8.0), yRange=(115.0, 120.0), padding=0)
    hub.place_crosshair("black", {"1H": 8.0})
    assert not main.session_unsaved
    w.entries[0].settings.step(-1)
    assert main.session_unsaved
    w.rename("overlay")
    main.save_session()
    assert not main.session_unsaved

    # the recent list is kept between runs (settings); newest first, a missing file greyed
    monkeypatch.setattr(main, "ask_unsaved", answer(discard))
    hub.workspace.datasets.clear()
    (tmp_path / "s1.nmrsession").rename(tmp_path / "s2.nmrsession")
    main.add_recent(tmp_path / "s2.nmrsession")
    second = MainWindow(Hub(), settings)
    qtbot.addWidget(second)
    assert second.recent == [str(tmp_path / "s2.nmrsession"), str(tmp_path / "s1.nmrsession")]
    second._fill_recent()
    acts = [a for a in second.recent_menu.actions() if not a.isSeparator()]
    assert [a.isEnabled() for a in acts] == [True, False, True]  # s2, s1 (gone), Clear list
    assert "not found" in acts[1].text()
    # opened from the list: an unchanged session closes without a question
    monkeypatch.setattr(second, "ask_unsaved", lambda *a: pytest.fail("asked"))
    acts[0].trigger()
    for x in second.hub.windows:
        qtbot.addWidget(x)
    assert second.hub.windows[0].title == "overlay" and not second.session_unsaved
    assert second.may_close_session("Quit")
    second.clear_recent()
    assert MainWindow(Hub(), settings).recent == []


def test_save_window_and_add_session(qtbot, hub, tmp_path, monkeypatch):
    from nmrawr.gui import session as sessions

    paths = _fake_files(tmp_path, monkeypatch, {"a": hsqc(), "b": hsqc(seed=1)})
    main = MainWindow(hub)
    qtbot.addWidget(main)
    a, b = main.open_paths(list(paths.values()))
    w1, w2 = hub.new_window([a, b]), hub.new_window([b])
    for w in (w1, w2):
        qtbot.addWidget(w)
    w2.rename("b alone")
    w2.entries[0].settings.step(2)
    # one window saved on its own: a session of that window only; the session open unchanged
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "b_alone"), ""))  # fmt: skip
    saved = main.save_window(w2)
    assert saved == tmp_path / "b_alone.nmrsession" and main.session_path is None
    one = sessions.load(saved)
    assert [d.name for d in one.datasets] == ["b"] and [x.title for x in one.windows] == [
        "b alone"]
    assert main.recent[0] == str(saved)
    # added to the windows open: the dataset open is used, a name in use gets " (2)", the
    # crosshairs stay
    hub.place_crosshair("black", {"1H": 8.3, "15N": 118.0})
    added = main.add_session(saved)
    for w in added:
        qtbot.addWidget(w)
    assert [w.title for w in hub.windows] == [w1.title, "b alone", "b alone (2)"]
    assert added[0].entries[0].dataset is b and len(hub.workspace.datasets) == 2
    assert added[0].entries[0].settings.level == pytest.approx(w2.entries[0].settings.level)
    assert hub.workspace.crosshairs.get("black", "1H") == 8.3
    assert main.session_unsaved
    # a default-named window whose number is in use takes the next
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "w1"), ""))  # fmt: skip
    main.save_window(w1)
    more = main.add_session(tmp_path / "w1.nmrsession")
    for w in more:
        qtbot.addWidget(w)
    assert more[0].title not in {w.title for w in hub.windows if w is not more[0]}
    # with no windows open, Add session opens it as the session
    for w in list(hub.windows):
        w.close()
    opened = main.add_session(saved)
    for w in opened:
        qtbot.addWidget(w)
    assert main.session_path == saved and not main.session_unsaved


def test_datasets_moved_and_removed_in_the_contours_table(qtbot, hub):
    w = _window(qtbot, hub, hsqc(), hsqc(seed=1), hsqc(seed=2))
    a, b, c = w.entries
    colours = {id(e): e.settings.pos_color for e in w.entries}
    t = w.table
    # the highlighted row moves; colours stay with the spectra; later rows drawn over
    t.grid.selectRow(0)
    t.move_current(1)
    assert w.entries == [b, a, c] and t.grid.currentRow() == 1
    assert all(e.settings.pos_color == colours[id(e)] for e in w.entries)
    assert [e.items[1].zValue() for e in w.entries] == [0, 1, 2]
    assert [t.grid.item(r, t.col("dataset")).text() for r in range(3)] == [
        e.dataset.name for e in w.entries]
    assert w.windowTitle().endswith(", ".join(e.dataset.name for e in w.entries))
    t.move_current(5)  # no further than the last row
    assert w.entries == [b, c, a]
    t.grid.selectRow(0)
    t.move_current(-1)
    assert w.entries == [b, c, a]
    # removed: out of the window and the plot, still open; one left is black and red
    items = list(a.items.values())
    t.grid.selectRow(2)
    t.remove_current()
    assert w.entries == [b, c] and all(i.scene() is None for i in items)
    assert a.dataset in hub.workspace.datasets and t.grid.rowCount() == 2
    assert t.grid.currentRow() == 1
    t.remove_current()
    assert w.entries == [b] and b.settings.pos_color == "#000000"
    w.finish_contours()
    assert w.n_vertices > 0


def test_main_window_sections_have_their_buttons(qtbot, hub):
    main = MainWindow(hub)
    qtbot.addWidget(main)
    boxes = {title: [b.text() for b in d.findChildren(QtWidgets.QPushButton)]
             for title, d in main.docks.items()}  # fmt: skip
    # panels that can be floated and docked again, not closed (nothing would bring them back)
    feats = QtWidgets.QDockWidget.DockWidgetFeature
    for d in main.docks.values():
        assert d.features() & feats.DockWidgetFloatable
        assert not d.features() & feats.DockWidgetClosable
    assert boxes["Spectra windows"] == ["Show", "Rename...", "Save as session...", "Close"]
    assert "Reload" in boxes["Peak lists"] and "New window" in boxes["Datasets"]
    for view in (main.datasets, main.peaklists, main.windows):
        assert view.contextMenuPolicy() == QtCore.Qt.ContextMenuPolicy.CustomContextMenu
    _window(qtbot, hub, hsqc())
    main.windows.setCurrentRow(0)
    main.close_window()
    assert hub.windows == []


def test_view_stops_at_the_spectral_widths(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    (x0, x1), (y0, y1) = w.limits()
    for _ in range(5):
        w.do("zoom_out")
    (a0, a1), (b0, b1) = w.vb.viewRange()
    assert (a0, a1, b0, b1) == pytest.approx((x0, x1, y0, y1))
    w.do("zoom_in")
    w.do("zoom_in")
    for _ in range(30):
        w.do("pan_right")
        w.do("pan_up")
    (a0, a1), (b0, b1) = w.vb.viewRange()
    assert x0 - 1e-9 <= a0 < a1 <= x1 + 1e-9 and y0 - 1e-9 <= b0 < b1 <= y1 + 1e-9


def test_tick_columns_select_all_and_none(qtbot, hub):
    w = _window(qtbot, hub, hsqc(), hsqc(seed=1), hsqc(seed=2))
    t = w.table
    header = t.grid.horizontalHeader()
    assert header.contextMenuPolicy() == QtCore.Qt.ContextMenuPolicy.CustomContextMenu
    t.set_all("shown", False)
    w.finish_contours()
    assert not any(e.settings.shown for e in w.entries) and w.n_vertices == 0
    assert not any(wd["shown"].isChecked() for wd in t._widgets)
    t.set_all("shown", True)
    t.set_all("-", False)
    w.finish_contours()
    assert all(e.settings.shown and not e.settings.negative for e in w.entries)
    assert w.n_vertices > 0 and not any(wd["neg"].isChecked() for wd in t._widgets)
    t.set_all("selected", False)
    assert w.selected() == [] and not t.controls["count"].isEnabled()
    t.set_all("selected", True)
    assert w.selected() == w.entries


def test_view_copied_between_windows_by_nucleus(qtbot, hub):
    """Copy view and Paste view, and View from: x and y ranges matched by nucleus (owner,
    16 Dec 2026)."""
    a = _window(qtbot, hub, hsqc())  # 1H across, 15N up
    b = _window(qtbot, hub, hsqc())
    c = _window(qtbot, hub, three_d())
    c.set_axes("1H", "13C", "15N")  # 1H shared with a, 13C not
    d = _window(qtbot, hub, hsqc())
    d.set_axes("15N", "1H")  # the same nuclei the other way round
    assert not b.view_tab.paste.isEnabled()
    b.paste_view()
    assert "no view copied" in b.statusBar().currentMessage()
    a.vb.setRange(xRange=(7.5, 8.5), yRange=(115.0, 125.0), padding=0)
    a.copy_view()
    assert b.view_tab.paste.isEnabled() and a.title in b.view_tab.paste.toolTip()
    b.view_tab.paste.click()
    assert _ranges(b) == pytest.approx([7.5, 8.5, 115.0, 125.0], abs=1e-6)
    assert "1H, 15N" in b.statusBar().currentMessage()
    # only the nucleus in common; the 13C range kept
    c_y = c.vb.viewRange()[1]
    c.paste_view()
    (x0, x1), (y0, y1) = c.vb.viewRange()
    assert sorted((x0, x1)) == pytest.approx([7.5, 8.5]) and [y0, y1] == pytest.approx(c_y)
    # axes the other way round: 1H on y there
    d.paste_view()
    (x0, x1), (y0, y1) = d.vb.viewRange()
    assert sorted((x0, x1)) == pytest.approx([115.0, 125.0])
    assert sorted((y0, y1)) == pytest.approx([7.5, 8.5])
    # View from: the other windows with a nucleus in common, one picked
    b.full()
    b.view_tab._fill_view_from()
    titles = [act.text() for act in b.view_tab.view_from_menu.actions()]
    assert len(titles) == 3 and titles[0].startswith(a.title)
    b.view_tab.view_from_menu.actions()[0].trigger()
    assert _ranges(b) == pytest.approx([7.5, 8.5, 115.0, 125.0], abs=1e-6)
