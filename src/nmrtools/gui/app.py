# SPDX-License-Identifier: GPL-3.0-or-later
"""Starting the viewer."""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence

from PySide6 import QtWidgets

from nmrtools.gui.main_window import MainWindow
from nmrtools.gui.spectrum_window import Hub

log = logging.getLogger(__name__)


def launch(paths: Sequence[str] = (), keys: str = "Set 1", bench: bool = False) -> int:
    """Open the viewer with ``paths`` in one spectrum window; returns when it is closed. With
    ``bench``, time a fixed sequence of redraws instead (`nmrtools.gui.bench`) and quit."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("nmrtools")
    hub = Hub(keys=keys)
    if bench:
        from nmrtools.gui.bench import run_bench

        run_bench(hub, paths)
        return 0
    main = MainWindow(hub)
    main.show()
    if paths:
        opened = main.open_paths(paths)
        if opened:
            w = hub.new_window(opened)
            w.show()
    return app.exec()
