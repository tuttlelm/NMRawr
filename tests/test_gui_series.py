# SPDX-License-Identifier: GPL-3.0-or-later
"""A Spectra window's series, in its analysis flyout (docs/GUI.md, "analysis" and "Series: the
part track review needs first")."""

import math

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6 import QtCore, QtWidgets  # noqa: E402

from nmrawr import series as S  # noqa: E402
from nmrawr.gui import session as sessions  # noqa: E402
from nmrawr.gui.analysis import LEFT_OUT_COLOR, parse_value  # noqa: E402
from nmrawr.gui.main_window import MainWindow  # noqa: E402
from nmrawr.gui.spectra_window import Hub  # noqa: E402
from tests.test_gui_model import hsqc  # noqa: E402

NAMES = ("fimH_temp_298K", "fimH_temp_283K", "fimH_temp_313K", "fimH_temp_298K_9")
CHECK = QtCore.Qt.ItemDataRole.CheckStateRole


@pytest.fixture
def main(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr("nmrawr.gui.model.io.read_spectrum", lambda path: hsqc())
    # the files are fakes: read whole (by the fake), not their axes first
    monkeypatch.setattr("nmrawr.gui.model.io.read_spectrum_axes", lambda path: None)
    m = MainWindow(Hub())
    qtbot.addWidget(m)
    folder = tmp_path / "data"
    folder.mkdir()
    for n in NAMES + ("extra",):
        (folder / f"{n}.nv").write_text("")
    # expno 9: back at 298 K after 313 K
    (folder / "9").mkdir()
    (folder / "9" / "acqus").write_text("##$TE= 297.9996\n")
    m.open_paths([folder / f"{n}.nv" for n in NAMES])
    yield m
    for w in list(m.hub.windows):
        w.close()


def _window(m):
    return m.hub.new_window(list(m.hub.workspace.datasets))


def _names(w):
    return [e.dataset.name for e in w.entries]


def _check(tab, row, col, on):
    tab.model.setData(tab.model.index(row, col), (QtCore.Qt.CheckState.Checked if on
                      else QtCore.Qt.CheckState.Unchecked).value, CHECK)  # fmt: skip


def test_no_series_until_started(main):
    w = _window(main)
    tab = w.analysis.series_tab
    assert w.series is None and tab.pages.currentIndex() == 0
    assert w.analysis.tabText(0) == "Series" and not w.analysis_dock.isVisible()
    s = tab.start()
    assert w.series is s and tab.pages.currentIndex() == 1
    assert [p.name for p in s.points] == list(NAMES)
    assert s.factor == "temperature" and s.unit == "K"
    # suggested, not taken
    assert [p.value for p in s.points] == [None] * 4
    sugg = [tab.model.suggestion(p) for p in s.points]
    assert [g.value for g in sugg] == [298.0, 283.0, 313.0, 298.0]
    assert sugg[3].source == "acqus TE 297.9996 (expno 9)"
    assert w.analysis_dock.windowTitle() == f"Analysis: {s.name} *"


def test_sorting_the_series_orders_the_window(main):
    w = _window(main)
    tab = w.analysis.series_tab
    s = tab.start()
    tab.accept()
    tab.sort()
    tab.name_points()
    assert _names(w) == ["fimH_temp_283K", "fimH_temp_298K", "fimH_temp_298K_9",
                         "fimH_temp_313K"]  # fmt: skip
    assert [p.name for p in s.points] == ["283K", "298K", "298K (2)", "313K"]
    assert "298K and 298K (2) have the same value" in tab.problems.text()
    # the repeat left out of the track: grey, and nothing stops the series
    _check(tab, 2, 7, False)
    assert not s.points[2].track and s.problems() == [] and tab.problems.text() == ""
    colours = [e.settings.pos_color for e in w.entries]
    assert colours[2] == LEFT_OUT_COLOR and LEFT_OUT_COLOR not in colours[:2] + colours[3:]
    assert len(set(colours)) == 4
    assert s.progress() == [283.0, 298.0, 313.0]
    # moving a point moves its dataset in the window
    tab.table.selectRow(3)
    tab.move(-1)
    assert _names(w)[2] == "fimH_temp_313K" and tab._rows() == [2]


def test_series_follows_the_window(main, tmp_path):
    w = _window(main)
    tab = w.analysis.series_tab
    s = tab.start()
    extra = main.open_paths([tmp_path / "data" / "extra.nv"])[0]
    w.add_dataset(extra)
    assert [p.name for p in s.points][-1] == "extra" and s.points[-1].value is None
    w.move_dataset(w.entries[-1], -4)
    assert s.points[0].name == "extra"
    w.remove_dataset(w.entries[0])
    assert [p.name for p in s.points] == list(NAMES)


def test_shown_points_by_hand_and_sampled(main):
    w = _window(main)
    tab = w.analysis.series_tab
    s = tab.start()
    tab.accept()
    tab.sort()
    _check(tab, 1, 0, False)
    assert not w.entries[1].settings.shown
    tab.show_all()
    assert all(e.settings.shown for e in w.entries)
    s.points[2].track = False
    tab.show_tracked()
    assert [e.settings.shown for e in w.entries] == [True, True, False, True]
    tab.show_sample(2, "log")  # first and last of the track
    assert [e.settings.shown for e in w.entries] == [True, False, False, True]
    tab.show_sample(3, "linear")
    assert [e.settings.shown for e in w.entries] == [True, True, False, True]


def test_saved_and_opened_in_a_new_window(main, tmp_path, monkeypatch):
    w = _window(main)
    tab = w.analysis.series_tab
    s = tab.start()
    tab.accept()
    tab.sort()
    s.points[0].note = "first"
    hand = tmp_path / "data" / "283K.xpk"
    hand.write_text("")
    tab.table.selectRow(0)
    monkeypatch.setattr(tab, "ask_file", lambda title: str(hand))
    tab.assign("hand")
    path = tmp_path / "data" / "fimh.series.toml"
    monkeypatch.setattr(tab, "ask_save_path", lambda s: str(path))
    assert tab.save() == path and not tab.is_modified() and main.unsaved_series() == []
    w.close()

    w2 = main.open_series(path)
    assert w2.analysis_dock.isVisible() and w2.title == s.name
    assert _names(w2) == ["fimH_temp_283K", "fimH_temp_298K", "fimH_temp_298K_9",
                          "fimH_temp_313K"]  # fmt: skip
    back = w2.series
    assert back.points[0].hand == str(hand.resolve()) and back.points[0].note == "first"
    assert not w2.analysis.series_tab.is_modified()


def test_session_keeps_the_window_series(main, tmp_path, monkeypatch):
    w = _window(main)
    tab = w.analysis.series_tab
    tab.start()
    tab.accept()
    w.entries[0].settings.pos_color = "#123456"  # set by hand: kept by the session
    path = tmp_path / "data" / "s.series.toml"
    monkeypatch.setattr(tab, "ask_save_path", lambda s: str(path))
    tab.save()
    w.analysis_dock.show()
    sess = main.hub.session()
    assert sess.windows[0].series == str(path) and sess.windows[0].analysis_shown
    spath = sessions.save(sess, tmp_path / "data" / "x")
    assert '"series": "s.series.toml"' in spath.read_text()
    w.close()
    (w2,) = main.open_session(spath)
    assert w2.series is not None and w2.series.path == path
    assert w2.entries[0].settings.pos_color == "#123456"
    assert w2.analysis_dock.isVisible() and not w2.analysis.series_tab.is_modified()


def test_unsaved_series_asked_about(main, monkeypatch):
    w = _window(main)
    s = w.analysis.series_tab.start()
    asked = []
    monkeypatch.setattr("nmrawr.gui.analysis.ask_unsaved_series",
                        lambda parent, name: asked.append(name))  # fmt: skip
    w.close()  # cancelled
    assert asked == [s.name] and w in main.hub.windows
    monkeypatch.setattr(main, "ask_unsaved",
                        lambda verb, session, lists: asked.append(lists) or None)  # fmt: skip
    main.close()
    assert asked[-1] == [s]
    monkeypatch.setattr(main, "ask_unsaved", lambda *a: (False, []))
    monkeypatch.setattr("nmrawr.gui.analysis.ask_unsaved_series", lambda *a: "discard")


def test_main_window_lists_are_panels(main):
    assert list(main.docks) == ["Datasets", "Peak lists", "Spectra windows"]
    d = main.docks["Datasets"]
    d.setFloating(True)
    assert d.isFloating()
    d.setFloating(False)
    assert not d.isFloating()


def test_parse_value():
    assert parse_value("") is None and parse_value(" 2.5 ") == 2.5
    assert parse_value("Inf") == math.inf
    with pytest.raises(ValueError):
        parse_value("x")


def test_series_without_values_samples_by_order():
    s = S.Series("t", [S.Point(str(i), dataset=str(i)) for i in range(20)])
    assert s.sample_points(5, "log") == [0, 1, 3, 8, 19]
    assert s.sample_points(5, "linear") == [0, 5, 9, 14, 19]  # 9.5: a tie goes to the lower


def test_time_series_from_t0_and_a_table(main, tmp_path, monkeypatch):
    from tests.test_series import _hdx_folder

    folder = tmp_path / "hdx"
    folder.mkdir()
    files = _hdx_folder(folder)
    w = main.hub.new_window(main.open_paths(files))
    tab = w.analysis.series_tab
    s = tab.start()
    assert s.factor == "time" and s.unit == "min"
    assert tab.unit.isVisibleTo(tab) and tab.form.isRowVisible(tab.time_row)
    assert [tab.model.suggestion(p) for p in s.points] == [None] * 4  # t0 still to come
    tab.t0.setText("2026-10-14 15:55:30")  # no zone: the spectrometer's
    tab._set_t0()
    assert s.t0 == "2026-10-14 15:55:30 -0700" and tab.t0.text() == s.t0
    assert round(tab.model.suggestion(s.points[0]).value * 60) == 622
    assert tab.is_modified()
    tab.forget_changes()
    tab.t0.setText("2026-10-14 15:55:31")
    tab._set_t0()
    assert tab.is_modified()  # t0 alone is a change to save
    tab.t0.setText("2026-10-14 15:55:30 -0700")
    tab._set_t0()
    tab.t0.setText("yesterday")
    tab._set_t0()
    assert s.t0 == "2026-10-14 15:55:30 -0700"  # kept; the field says it is wrong
    table = folder / "times.csv"
    table.write_text("expno,t\n1,600\n2,922\n")
    monkeypatch.setattr("nmrawr.gui.analysis.ask_time_table",
                        lambda parent, start="": (str(table), "expno", "t", "s"))  # fmt: skip
    tab.choose_time_table()
    g = tab.model.suggestion(s.points[0])
    assert g.value == 10.0 and g.conflict and tab.table_label.text() == "2 times"
    tab.accept()
    tab._set_unit("s")
    assert s.unit == "s" and s.points[0].value == pytest.approx(600.0)
    assert tab.model.headerData(5, QtCore.Qt.Orientation.Horizontal) == "value (s)"
    tab.set_time_table(None)
    assert round(tab.model.suggestion(s.points[0]).value) == 622
    # another factor hides the time row
    tab.factor.setCurrentIndex(tab.factor.findData("temperature"))
    assert not tab.form.isRowVisible(tab.time_row) and not tab.unit.isVisibleTo(tab)


def test_stepping_through_the_points(main):
    w = _window(main)
    assert w.actions_["dataset_next"].isVisible()

    def shown():
        return [e.settings.shown for e in w.entries]

    # without a series: the window's datasets one at a time
    w.do("dataset_next")
    assert shown() == [False, True, False, False]
    assert w.statusBar().currentMessage() == "dataset 2 of 4: fimH_temp_283K"
    w.do("dataset_prev")
    w.do("dataset_prev")
    assert shown() == [True, False, False, False]
    assert w.statusBar().currentMessage() == "at the first dataset"
    # with a series, sorted: its points in order, the value in the status bar
    tab = w.analysis.series_tab
    s = tab.start()
    tab.accept()
    tab.sort()
    assert _names(w)[0] == "fimH_temp_283K" and shown() == [False, True, False, False]
    w.do("dataset_next")  # on from the dataset shown, which moved with the sort
    assert shown() == [False, False, True, False] and tab._rows() == [2]
    assert w.statusBar().currentMessage() == "dataset 3 of 4: fimH_temp_298K_9 (298 K)"
    # several at a time, stopping at the end
    tab.step_count.setValue(2)
    w.do("dataset_next_10")
    assert shown() == [False, False, True, True] and tab._rows() == [2, 3]
    assert w.statusBar().currentMessage().startswith("datasets 3-4 of 4")
    # shown by hand: the next step goes on from the first shown
    tab.show_all()
    tab.step_count.setValue(1)
    w.do("dataset_next")
    assert shown() == [False, True, False, False]
    s.points[1].name = "warm"
    assert tab.point_text(w.entries[1]) == "warm, 298 K"


def test_pinned_datasets_stay_drawn_while_stepping(main, tmp_path):
    w = _window(main)
    tab = w.analysis.series_tab
    s = tab.start()

    def shown():
        return [e.settings.shown for e in w.entries]

    tab.show_sample(2)  # first and last
    tab.table.selectRow(3)
    tab.pin(True)
    assert w.entries[3].settings.pinned
    assert tab.model.data(tab.model.index(3, 0)) == "pinned"
    w.do("dataset_next")
    assert shown() == [False, True, False, True]
    w.do("dataset_next")
    w.do("dataset_next")  # the pinned one, last: drawn once
    assert shown() == [False, False, False, True]
    # pinned in the Contours tab: shown at once, kept by a session
    cb = w.table.grid.cellWidget(0, w.table.col("pinned")).findChild(QtWidgets.QCheckBox)
    cb.setChecked(True)
    assert w.entries[0].settings.pinned and shown() == [True, False, False, True]
    w.do("dataset_prev")
    assert shown() == [True, False, True, True]
    assert tab._rows() == [2]  # a step selects its point
    tab.table.selectRow(3)
    tab.pin(False)
    w.do("dataset_prev")
    assert shown() == [True, True, False, False]
    sess = main.hub.session()
    assert [c.contours.pinned for c in sess.windows[0].entries] == [True, False, False, False]
    assert s.points[0].name == NAMES[0]


def test_panels_keep_the_spectrum_size(main, qtbot):
    w = _window(main)
    w.available_geometry = lambda: QtCore.QRect(0, 0, 2400, 1600)
    w.setGeometry(900, 100, 1300, 600)
    w.show()
    qtbot.waitExposed(w)
    plot = w.centralWidget().width()
    x = w.frameGeometry().x()
    w.analysis_action.trigger()  # opened: the window grows (moving left, at the screen edge)
    assert w.analysis_dock.isVisible() and w.analysis_action.isChecked()
    assert w.centralWidget().width() == plot
    assert w.frameGeometry().right() <= 2400 and w.frameGeometry().x() < x
    w.analysis_dock.close()  # its own close button: back as it was
    assert not w.analysis_dock.isVisible() and not w.analysis_action.isChecked()
    assert w.centralWidget().width() == plot and w.frameGeometry().x() == x
    w.analysis_action.trigger()
    w.analysis_action.trigger()
    assert w.centralWidget().width() == plot and w.width() == 1300
    # the settings panel, below: the window's height, moving up at the screen's bottom edge
    w.setGeometry(100, 900, 1300, 600)
    size = w.centralWidget().size()
    y = w.frameGeometry().y()
    w.settings_dock.close()
    assert not w.settings_action.isChecked() and w.centralWidget().size() == size
    assert w.height() < 600
    w.settings_action.trigger()
    assert w.settings_dock.isVisible() and w.centralWidget().size() == size
    assert w.height() == 600 and w.frameGeometry().y() == y
    w.move(100, 1200)
    w.settings_action.trigger()
    w.settings_action.trigger()  # moved up to open, back down after closing
    assert w.centralWidget().size() == size and w.frameGeometry().bottom() <= 1600
    assert w.frameGeometry().y() < 1200
    w.settings_action.trigger()
    assert w.frameGeometry().y() == 1200
