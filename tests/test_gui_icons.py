# SPDX-License-Identifier: GPL-3.0-or-later
"""Window names and icons: "Spectra N" until renamed, renaming from the window and the main
window, names kept in sessions, and icons in the window's spectrum colours."""

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from nmrawr.gui import icons  # noqa: E402
from nmrawr.gui.main_window import MainWindow  # noqa: E402
from nmrawr.gui.session import Session, WindowState  # noqa: E402
from nmrawr.gui.spectra_window import Hub  # noqa: E402
from tests.test_gui import _window  # noqa: E402
from tests.test_gui_model import hsqc  # noqa: E402


@pytest.fixture
def hub():
    return Hub()


def _has(image: QtGui.QImage, color: str, tol: int = 40) -> bool:
    """Whether a pixel of ``image`` is within ``tol`` of ``color`` in each channel."""
    want = QtGui.QColor(color)
    for y in range(image.height()):
        for x in range(image.width()):
            c = image.pixelColor(x, y)
            if c.alpha() > 200 and all(abs(a - b) <= tol for a, b in (
                    (c.red(), want.red()), (c.green(), want.green()),
                    (c.blue(), want.blue()))):  # fmt: skip
                return True
    return False


def test_pick_keeps_the_ends():
    assert icons.pick([]) == ["#000000"]
    assert icons.pick(["a", "b"]) == ["a", "b"]
    nine = [str(i) for i in range(9)]
    picked = icons.pick(nine)
    assert len(picked) == icons.MAX_COLORS and picked[0] == "0" and picked[-1] == "8"


def test_spectra_icon_in_the_colours_given(qtbot):
    for size in (16, 64):
        image = icons.spectra_pixmap(["#ff0000", "#0000ff"], size).toImage()
        assert _has(image, "#ff0000") and _has(image, "#0000ff")
        assert not _has(icons.spectra_pixmap(["#000000"], size).toImage(), "#ff0000")
    icon = icons.spectra_icon(["#000000"])
    assert {s.width() for s in icon.availableSizes()} == set(icons.SIZES)
    assert {s.width() for s in icons.main_icon().availableSizes()} == set(icons.SIZES)


def test_main_icon_wordmark(qtbot):
    """'nmRAWR' where it can be read, 'nmR' below, every letter the same height, in order and
    apart; white nm and amber RAWR on the dark tile."""
    assert icons.main_text(icons.WORD_FROM) == "nmRAWR"
    assert icons.main_text(icons.WORD_FROM - 1) == "nmR"
    for text in ("nmRAWR", "nmR"):
        letters = [path for path, _ in icons.wordmark(text, QtCore.QRectF(0, 0, 1000, 100))]
        assert len(letters) == len(text)
        for path in letters:
            assert path.boundingRect().height() == pytest.approx(
                letters[0].boundingRect().height(), rel=1e-3)
        lefts = [path.boundingRect().left() for path in letters]
        assert lefts == sorted(lefts)
        assert not any(a.intersects(b) for a, b in zip(letters, letters[1:], strict=False))
    for size in (16, 64):
        image = icons.main_pixmap(size).toImage()
        assert _has(image, "#ffffff") and _has(image, "#f2b134")


def test_wordmark_fits_any_box(qtbot):
    """The wordmark (also drawn for the README and GitHub images, docs/images) fills a wide
    box by its height, centred, inside it."""
    box = QtCore.QRectF(100, 50, 2000, 200)
    letters = icons.wordmark("nmRAWR", box)
    assert [c for _, c in letters] == ["#ffffff"] * 2 + ["#f2b134"] * 4
    blue = icons.wordmark("nmRAWR", box, nm_color="#1f3a5f")  # the transparent wordmark
    assert [c for _, c in blue] == ["#1f3a5f"] * 2 + ["#f2b134"] * 4
    whole = QtGui.QPainterPath()
    for path, _ in letters:
        whole.addPath(path)
    r = whole.boundingRect()
    assert box.adjusted(-0.5, -0.5, 0.5, 0.5).contains(r)
    assert r.height() == pytest.approx(box.height(), rel=1e-3)
    assert r.center().x() == pytest.approx(box.center().x(), abs=0.5)


def test_window_title_and_rename(qtbot, hub):
    w = _window(qtbot, hub, hsqc())
    assert w.title == "Spectra 1" and w.windowTitle() == "Spectra 1: hsqc"
    assert w.view_tab.name.text() == "" and w.view_tab.name.placeholderText() == "Spectra 1"
    w.rename("  FimH 298K ")
    assert w.title == "FimH 298K" and w.windowTitle() == "FimH 298K: hsqc"
    assert w.view_tab.name.text() == "FimH 298K"
    w.view_tab.name.setText("")
    w.view_tab.name.editingFinished.emit()
    assert w.windowTitle() == "Spectra 1: hsqc"


def test_icon_follows_the_colours(qtbot, hub):
    w = _window(qtbot, hub, hsqc(), hsqc(seed=1))
    first = w.list_icon.cacheKey()
    assert list(w._icon_colors) == [e.settings.pos_color for e in w.entries]
    w.set_palette("titration")
    assert list(w._icon_colors) == [e.settings.pos_color for e in w.entries]
    assert w.list_icon.cacheKey() != first
    image = w.list_icon.pixmap(64).toImage()
    assert all(_has(image, e.settings.pos_color) for e in w.entries)
    key = w.list_icon.cacheKey()
    w.redraw_contours()  # colours unchanged: not drawn again
    assert w.list_icon.cacheKey() == key
    # the window itself keeps the program's icon (one for every window: GNOME's dock shows
    # one icon for all of a program's windows)
    assert w.windowIcon().cacheKey() != w.list_icon.cacheKey()


def test_main_window_lists_and_renames(qtbot, hub, monkeypatch):
    main = MainWindow(hub)
    qtbot.addWidget(main)
    w1 = _window(qtbot, hub, hsqc())
    _window(qtbot, hub, hsqc(seed=1))
    texts = [main.windows.item(i).text() for i in range(main.windows.count())]
    assert texts == ["Spectra 1: hsqc", "Spectra 2: hsqc (2)"]
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("apo", True))
    main.windows.setCurrentRow(0)
    main.rename_window()
    assert w1.title == "apo" and main.windows.item(0).text() == "apo: hsqc"
    assert main.windows.currentRow() == 0  # the selection stays on the renamed window


def test_restore_names_and_numbers(qtbot, hub):
    session = Session(windows=[WindowState(title="Spectrum 3"),  # saved before "Spectra"
                               WindowState(title="FimH 298K"),
                               WindowState(title="Spectra 5")])  # fmt: skip
    windows = hub.restore(session)
    for w in windows:
        qtbot.addWidget(w)
    assert [w.title for w in windows] == ["Spectra 3", "FimH 298K", "Spectra 5"]
    assert windows[1].number == 4 and windows[1].name == "FimH 298K"  # not 298
    windows[1].rename("")
    assert windows[1].title == "Spectra 4"
    new = hub.new_window()
    qtbot.addWidget(new)
    assert new.title == "Spectra 6"
