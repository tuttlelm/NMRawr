# SPDX-License-Identifier: GPL-3.0-or-later
"""The spectrum viewer (docs/GUI.md). It needs the ``gui`` extra (``pip install
"nmrtools[gui]"``: Qt for Python, pyqtgraph, contourpy).

Started with ``nmrtools-gui [SPECTRUM ...]`` or ``python -m nmrtools.gui``; a session file
(``.nmrsession``) given there is opened as a session. ``--bench`` runs a
fixed sequence of pans, zooms and plane steps on the spectra given and logs the redraw times,
for comparing machines (``nmrtools-gui --bench FILE ...``).

This is the prototype (docs/GUI.md, "Order of work", step 1): datasets, separate spectrum
windows, contour levels, crosshairs, the keys, 3D planes, and redraw times in the log. The
modules without Qt (`model`, `contours`, `keys`, `timing`, `session`) import without the
extra.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from collections.abc import Sequence

log = logging.getLogger(__name__)

MISSING = ('the viewer needs the gui extra (Qt for Python and pyqtgraph): install it with '
           'pip install "nmrtools[gui]"')  # fmt: skip


def available() -> bool:
    """Whether Qt for Python and pyqtgraph are installed."""
    return all(importlib.util.find_spec(m) is not None for m in ("PySide6", "pyqtgraph"))


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nmrtools-gui", description="nmrtools spectrum viewer")
    p.add_argument("spectra", nargs="*", help="spectra to open (.nv, NMRPipe, Sparky .ucsf), or a "
                                                "session (.nmrsession)")
    p.add_argument("--keys", choices=("Set 1", "Set 2"), default="Set 1", help="key layout")
    p.add_argument("--bench", action="store_true",
                   help="time a fixed sequence of redraws on the spectra given, then "
                        "quit")  # fmt: skip
    p.add_argument("--debug", action="store_true", help="log every redraw")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Start the viewer; returns the exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")  # fmt: skip
    if not available():
        log.error("%s", MISSING)
        return 2
    from nmrtools.gui.app import launch

    return launch(args.spectra, keys=args.keys, bench=args.bench)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
