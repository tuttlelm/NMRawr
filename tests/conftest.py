# SPDX-License-Identifier: GPL-3.0-or-later
import os

import matplotlib

# the viewer's tests run offscreen; set before pytest-qt makes the application. A platform
# chosen outside (QT_QPA_PLATFORM) is kept, to watch the windows.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from nmrtools import peaks as pk  # noqa: E402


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
