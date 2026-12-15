# SPDX-License-Identifier: GPL-3.0-or-later
"""A fixed sequence of redraws, timed, for comparing machines (``nmrtools-gui --bench FILE
...``; docs/GUI.md, "Order of work", step 1).

The 2D spectra given are overlaid in one window; each 3D gets its own. Every step is followed
by an immediate repaint, and the time from the change to the end of the repaint is recorded:
whole-spectrum redraws, repaints of an unchanged view (as for a tooltip or a crosshair moving
over the spectrum), panning the whole spectrum, zooming in, panning at
8 x zoom, contour levels one step up (one new level per dataset; the others are cached) and
back down, and for 3D data stepping through planes (computed on the first visit, from the
cache on the way back). The results and the machine's Qt setup are logged.
"""

from __future__ import annotations

import logging
import platform
import time
from collections.abc import Callable, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from nmrtools.gui.spectrum_window import Hub, SpectrumWindow

log = logging.getLogger(__name__)

SIZE = (1000, 750)


def _timed(window: SpectrumWindow, step: Callable[[], None], n: int, cause: str) -> np.ndarray:
    """Times (ms) of ``n`` rounds of ``step`` followed by an immediate repaint of the plot (the
    viewport: a QGraphicsView draws its scene there, not on itself)."""
    app = QtWidgets.QApplication.instance()
    out = []
    for _ in range(n):
        app.processEvents()
        t0 = time.perf_counter()
        window.cause = cause
        step()
        window.finish_contours()  # any contour work left for the background, done now
        window.cause = cause
        window.plot.viewport().repaint()
        out.append((time.perf_counter() - t0) * 1000)
    return np.asarray(out)


def bench_window(window: SpectrumWindow, n: int = 20) -> list[tuple[str, np.ndarray]]:
    """Time the standard steps on one window; returns (step, times in ms)."""
    vb = window.vb
    results = []
    window.full()
    results.append(("whole spectrum, redraw", _timed(window, lambda: None, 5, "redraw")))
    results.append(("unchanged view, repaint", _timed(window, lambda: None, 10, "other")))
    results.append(("whole spectrum, pan", _timed(
        window, lambda: vb.move_view(0.03 * vb.width(), 0.0), n, "pan")))  # fmt: skip
    window.full()
    results.append(("zoom in 2 x", _timed(window, lambda: vb.scaleBy((0.5, 0.5)), 3, "zoom")))
    step = (0.05, 0.02)  # of the view, per pan
    results.append(("8 x zoom, pan", _timed(
        window, lambda: vb.move_view(step[0] * vb.width(), step[1] * vb.height()), n,
        "pan")))  # fmt: skip
    window.full()
    results.append(("levels up (one new level)", _timed(window, lambda: window.do("levels_up"), 5,
                                                      "levels")))  # fmt: skip
    results.append(("levels down (cached)", _timed(window, lambda: window.do("levels_down"), 5,
                                                    "levels")))  # fmt: skip
    if window.has_planes:
        results.append(("plane step, first visit", _timed(window, lambda: window.step_planes(1),
                                                           n, "plane")))  # fmt: skip
        results.append(("plane step, cached", _timed(window, lambda: window.step_planes(-1), n,
                                                      "plane")))  # fmt: skip
    return results


def describe_machine() -> str:
    app = QtWidgets.QApplication.instance()
    screen = app.primaryScreen()
    dpr = screen.devicePixelRatio() if screen is not None else float("nan")
    return (f"{platform.platform()}; Python {platform.python_version()}; Qt "
            f"{QtCore.qVersion()}; pyqtgraph {pg.__version__}; platform plugin "
            f"{app.platformName()}; device pixel ratio {dpr:g}")  # fmt: skip


def run_bench(hub: Hub, paths: Sequence[str], n: int = 20) -> dict[str, list]:
    """Open ``paths`` and time the standard steps; logs and returns the results per window."""
    datasets = [hub.workspace.open(p) for p in paths]
    groups = [[d for d in datasets if d.ndim == 2]] + [[d] for d in datasets if d.ndim == 3]
    log.info("bench: %s", describe_machine())
    out = {}
    for group in (g for g in groups if g):
        w = hub.new_window(group)
        w.resize(*SIZE)
        w.show()
        QtWidgets.QApplication.instance().processEvents()
        results = bench_window(w, n)
        name = ", ".join(d.name for d in group)
        log.info("bench: %s (%d datasets, %d vertices drawn at full view)", name, len(group),
                 w.n_vertices)  # fmt: skip
        for step, ms in results:
            log.info("bench:   %-28s median %7.1f ms   max %7.1f ms   (%d)", step,
                     np.median(ms), ms.max(), len(ms))  # fmt: skip
        out[name] = results
        w.close()
    return out
