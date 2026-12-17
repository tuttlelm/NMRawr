# SPDX-License-Identifier: GPL-3.0-or-later
import os

import matplotlib

# the viewer's tests run offscreen; set before pytest-qt makes the application. A platform
# chosen outside (QT_QPA_PLATFORM) is kept, to watch the windows.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from nmrawr import peaks as pk  # noqa: E402


@pytest.fixture(autouse=True)
def _no_unsaved_question(monkeypatch):
    """Closing the viewer in a test does not wait on the unsaved-work question (Discard all),
    a peak-list file changed on disk is neither reloaded nor saved over, and a list is not
    saved in a format that would leave something out, and an unsaved series is discarded when its
    window closes; the tests of those questions set their own answers."""
    try:
        from nmrawr.gui.main_window import MainWindow
    except ImportError:  # no Qt: nothing to answer
        return
    monkeypatch.setattr(MainWindow, "ask_unsaved", lambda self, *args: (False, []))
    monkeypatch.setattr(MainWindow, "ask_reload", lambda self, *args: False)
    monkeypatch.setattr("nmrawr.gui.peaks.ask_changed_on_disk", lambda *args: None)
    monkeypatch.setattr("nmrawr.gui.peaks.ask_not_kept", lambda *args: None)
    monkeypatch.setattr("nmrawr.gui.analysis.ask_unsaved_series", lambda *args: "discard")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def make_peaks(peaklist, rows):
    """A peak table from (label, ppm_h, ppm_x) tuples, numbered from 0."""
    return pk.make_table(
        [
            {"peaklist": peaklist, "peak": i, "label_h_raw": lab, "ppm_h": h, "ppm_x": x}
            for i, (lab, h, x) in enumerate(rows)
        ]
    )
