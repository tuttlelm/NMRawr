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

from nmrtools.gui.bench import bench_window  # noqa: E402
from nmrtools.gui.main_window import MainWindow  # noqa: E402
from nmrtools.gui.model import Dataset  # noqa: E402
from nmrtools.gui.spectrum_window import Hub, SpectrumWindow  # noqa: E402
from tests.test_gui_model import hsqc, three_d  # noqa: E402

Qt = QtCore.Qt
DATA = Path(os.environ.get("NMRTOOLS_TESTDATA", "/data/tuttle/nmrdata"))
FIMH = DATA / "FimH/10-24-20_15NLDK12_TempStudy/15NK12LD/nv_files"


@pytest.fixture
def hub():
    return Hub()


def _window(qtbot, hub, *spectra) -> SpectrumWindow:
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
    qtbot.keyClick(w.plot, Qt.Key.Key_Minus)
    assert _ranges(w)[1] - _ranges(w)[0] > full[1] - full[0]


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
    assert e.view.plane_axis == 1  # 13C, the smaller
    p0 = e.view.plane
    qtbot.keyClick(w.plot, Qt.Key.Key_Up)
    assert e.view.plane == p0 + 1
    qtbot.keyClick(w.plot, Qt.Key.Key_PageDown, Qt.KeyboardModifier.ShiftModifier)
    assert e.view.plane == p0 - 9
    before = _ranges(w)
    qtbot.keyClick(w.plot, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)  # pans in Set 1
    assert e.view.plane == p0 - 9 and _ranges(w)[2] < before[2]
    assert "13C" in w.plane_label.text()
    hub.set_keys("Set 2")
    qtbot.keyClick(w.plot, Qt.Key.Key_Up)  # pans in Set 2
    assert e.view.plane == p0 - 9
    qtbot.keyClick(w.plot, Qt.Key.Key_PageUp)
    assert e.view.plane == p0 - 8
    # planes through 15N instead
    combo = w.table._widgets[0]["plane_axis"]
    combo.setCurrentIndex(combo.findData(0))
    assert (e.view.plane_axis, e.view.x, e.view.y) == (0, 2, 1)
    assert w.plot.getPlotItem().getAxis("left").labelText.startswith("¹³C")


def test_2d_window_ignores_plane_keys(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    assert not w.actions_["plane_next"].isVisible()
    before = _ranges(w)
    w.do("plane_next")
    np.testing.assert_allclose(_ranges(w), before)


def test_crosshairs_by_mouse_shared_by_nucleus(qtbot, hub):
    w2 = _window(qtbot, hub, hsqc())
    w3 = _window(qtbot, hub, three_d())
    w3.table._widgets[0]["plane_axis"].setCurrentIndex(0)  # 13C-1H planes: shares only 1H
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
    text = w2.readout_label.text()
    assert text.startswith("black 8.4") or text.startswith("black 8.5")
    assert "red 7." in text and "Hz" in text and "red/black" in text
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
    w.table._widgets[0]["plane_axis"].setCurrentIndex(0)
    s = w.entries[0].settings
    level = s.level
    _wheel(w, 120)  # away from you: the level up, out of the noise
    assert s.level == pytest.approx(level * s.climb)
    for _ in range(4):  # a trackpad's small steps add up to whole notches
        _wheel(w, -60)
    assert s.level == pytest.approx(level / s.climb)
    assert w.table._widgets[0]["level"].value() == pytest.approx(s.level, rel=1e-6)
    before = _ranges(w)
    _wheel(w, -120, Qt.KeyboardModifier.ShiftModifier)  # towards you: see lower down
    after = _ranges(w)
    assert after[2] > before[2] and after[0] == pytest.approx(before[0])
    _wheel(w, 120, Qt.KeyboardModifier.ControlModifier, x=8.0, y=55.0)  # zoom in about the mouse
    zoomed = _ranges(w)
    assert zoomed[1] - zoomed[0] < after[1] - after[0]
    assert zoomed[0] < 8.0 < zoomed[1]
    p = w.entries[0].view.plane
    _wheel(w, 120, Qt.KeyboardModifier.AltModifier)
    assert w.entries[0].view.plane == p + 1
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
    # planes: only the selected 3D steps
    planes = [e.view.plane for e in w.entries[2:]]
    w.step_planes(1)
    assert [e.view.plane for e in w.entries[2:]] == [planes[0] + 1, planes[1]]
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


def test_kept_contour_images_follow_every_change(qtbot, hub):
    """Each contour layer keeps its rendered image for repaints that change nothing; a level
    step, a colour and a pan must still show at once."""
    w = _window(qtbot, hub, hsqc(peaks=((120.0, 8.0, 100.0), (110.0, 7.0, 60.0))))
    item = w.entries[0].items[1]
    assert item.cacheMode() == QtWidgets.QGraphicsItem.CacheMode.DeviceCoordinateCache

    def shot():
        QtWidgets.QApplication.processEvents()
        return w.plot.viewport().grab().toImage()

    first = shot()
    assert shot() == first  # an unchanged view repaints the same
    w.do("levels_up")
    assert shot() != first  # the new contours, not the kept image
    w.do("levels_down")
    assert shot() == first
    w.entries[0].settings.pos_color = "#00cc33"
    w.redraw_contours()
    green = shot()
    assert green != first
    w.vb.move_view(30.0, 0.0)
    w.vb.move_view(-30.0, 0.0)
    assert shot() == green


def test_contours_panel_comes_back_after_closing(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    dock = w.contours_dock
    assert dock.isVisible()
    dock.close()
    assert not dock.isVisible()
    show = next(a for a in w.toolbar.actions() if a.text() == "Contours")
    assert w.toolbar.actions()[-1] is show and show.isCheckable()  # at the right end, a toggle
    assert not show.isChecked()
    show.trigger()
    assert dock.isVisible() and show.isChecked()


def test_redraws_are_timed_and_summarised(qtbot, hub, caplog):
    w = _window(qtbot, hub, hsqc())
    w.cause = "pan"
    w.plot.viewport().repaint()
    assert w.timing.history.get("pan")
    w.plot.viewport().repaint()  # not a gesture (a tooltip, focus): not counted as a pan
    assert len(w.timing.history["pan"]) == 1 and w.timing.history.get("other")
    assert not any(it.acceptHoverEvents() and it.isVisible() for it in w.plot.scene().items())
    with caplog.at_level(logging.INFO, logger="nmrtools.gui.timing"):
        w.timing.flush()
    assert "pan:" in caplog.text and "redraws" in caplog.text
    assert "redraw" in w.timing_label.text()


def test_bench_steps(qtbot, hub):
    w = _window(qtbot, hub, three_d())
    results = dict(bench_window(w, n=3))
    assert {"whole spectrum, pan", "8 x zoom, pan", "plane step, cached"} <= set(results)
    assert all(len(v) and np.all(v >= 0) for v in results.values())


def test_main_window_opens_lists_and_logs(qtbot, hub, monkeypatch, tmp_path):
    monkeypatch.setattr("nmrtools.gui.model.io.read_spectrum", lambda path: hsqc())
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
