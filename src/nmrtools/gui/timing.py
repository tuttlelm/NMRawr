# SPDX-License-Identifier: GPL-3.0-or-later
"""Redraw times of the spectrum windows, without Qt.

The prototype's job is to show whether drawing is fast enough to pan live on each machine
(docs/GUI.md, "Order of work"). Each repaint of a window is recorded with what caused it (pan,
zoom, plane, levels...); a gesture's repaints are summarised in one log line when it ends.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger("nmrtools.gui.timing")

__all__ = ["RedrawLog"]


@dataclass
class RedrawLog:
    """Repaint times (ms) per cause, for one window. ``pending`` collects the current gesture's
    repaints until `flush`."""

    name: str = ""
    history: dict[str, list[float]] = field(default_factory=dict)
    pending: dict[str, list[float]] = field(default_factory=dict)
    vertices: int = 0

    def record(self, cause: str, ms: float, vertices: int) -> None:
        self.vertices = vertices
        self.history.setdefault(cause, []).append(ms)
        self.pending.setdefault(cause, []).append(ms)
        log.debug("%s: redraw %.1f ms (%s, %d vertices)", self.name, ms, cause, vertices)

    def flush(self) -> list[str]:
        """Log (INFO) and return one summary line per cause of the gesture that just ended."""
        lines = [self._line(cause, ms) for cause, ms in self.pending.items()]
        self.pending.clear()
        for line in lines:
            log.info("%s", line)
        return lines

    def _line(self, cause: str, ms: list[float]) -> str:
        a = np.asarray(ms)
        what = "computed" if cause == "contours" else "redraws"
        return (f"{self.name}: {cause}: {len(a)} {what}, median {np.median(a):.1f} ms, "
                f"max {a.max():.1f} ms ({self.vertices} vertices)")  # fmt: skip

    def summary(self) -> list[str]:
        """One line per cause over the window's life."""
        return [self._line(cause, ms) for cause, ms in self.history.items()]
