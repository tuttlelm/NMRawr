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
    floors = [e.settings.floor for e in w.entries]
    qtbot.keyClick(w.plot, Qt.Key.Key_Up, Qt.KeyboardModifier.ControlModifier)
    assert [e.settings.floor for e in w.entries] == pytest.approx([f * 1.2 for f in floors])
    assert w.table._widgets[0]["floor"].value() == pytest.approx(6.0)
    w.actions_["levels_down"].trigger()
    assert [e.settings.floor for e in w.entries] == pytest.approx(floors)
    # one dataset off, and its negative contours: the drawn items follow
    w.table._widgets[1]["shown"].setChecked(False)
    assert not w.entries[1].items[1].isVisible()
    w.table._widgets[0]["neg"].setChecked(False)
    assert not w.entries[0].items[-1].isVisible() and w.entries[0].items[1].isVisible()
    assert w.entries[0].items[1].n_vertices > 0


def test_series_colours_blue_to_red(qtbot, hub):
    w = _window(qtbot, hub, *[hsqc(seed=i) for i in range(3)])
    colors = [e.settings.pos_color for e in w.entries]
    assert colors[0] == "#0032f0" and colors[-1] == "#d40000"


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


def test_wheel_pans_zooms_and_steps_planes(qtbot, hub):
    w = _window(qtbot, hub, three_d())
    w.table._widgets[0]["plane_axis"].setCurrentIndex(0)
    before = _ranges(w)
    _wheel(w, -120)  # wheel towards you: see lower down (higher 13C shifts)
    after = _ranges(w)
    assert after[2] > before[2] and after[0] == pytest.approx(before[0])
    _wheel(w, 120, Qt.KeyboardModifier.ControlModifier, x=8.0, y=55.0)  # zoom in about the mouse
    zoomed = _ranges(w)
    assert zoomed[1] - zoomed[0] < after[1] - after[0]
    assert zoomed[0] < 8.0 < zoomed[1]
    p = w.entries[0].view.plane
    _wheel(w, 120, Qt.KeyboardModifier.ShiftModifier)
    assert w.entries[0].view.plane == p + 1


def test_redraws_are_timed_and_summarised(qtbot, hub, caplog):
    w = _window(qtbot, hub, hsqc())
    w.cause = "pan"
    w.plot.viewport().repaint()
    assert w.timing.history.get("pan")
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
