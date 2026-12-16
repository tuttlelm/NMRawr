# SPDX-License-Identifier: GPL-3.0-or-later
"""Starting the viewer."""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from nmrtools.gui.icons import main_icon
from nmrtools.gui.main_window import MainWindow
from nmrtools.gui.session import SUFFIX
from nmrtools.gui.spectra_window import Hub

log = logging.getLogger(__name__)


def launch(paths: Sequence[str] = (), keys: str = "Set 1", bench: bool = False) -> int:
    """Open the viewer with ``paths`` in one Spectra window (a session file among them is
    opened as a session); returns when it is closed. With ``bench``, time a fixed sequence of
    redraws instead (`nmrtools.gui.bench`) and quit."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("nmrtools")
    if sys.platform == "win32":  # a taskbar group of its own, not Python's (untested)
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("nmrtools")
        except (AttributeError, OSError) as exc:
            log.debug("taskbar app id not set: %s", exc)
    app.setWindowIcon(main_icon())
    hub = Hub(keys=keys)
    if bench:
        from nmrtools.gui.bench import run_bench

        run_bench(hub, paths)
        return 0
    main = MainWindow(hub, QtCore.QSettings("nmrtools", "nmrtools"))  # recent sessions
    main.show()
    session_files = [p for p in paths if Path(p).suffix == SUFFIX]
    paths = [p for p in paths if Path(p).suffix != SUFFIX]
    for s in session_files[:1]:
        main.open_session(s)
    if len(session_files) > 1:
        log.warning("one session at a time: %s opened, not %s", session_files[0],
                    ", ".join(map(str, session_files[1:])))  # fmt: skip
    if paths:
        opened = main.open_paths(paths)
        if opened:
            w = hub.new_window(opened)
            w.show()
    return app.exec()
