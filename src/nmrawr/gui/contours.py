# SPDX-License-Identifier: GPL-3.0-or-later
"""Contour lines for the Spectra windows, without Qt.

Lines are computed with contourpy (the levels a plane needs in one call) as one array of points
per coordinate and level, with NaN between separate lines; a window draws each dataset as one
item per sign, holding one path per plane and level, so that a level step builds the path of
the one level that changed only (docs/GUI.md, "Drawing"). Results are kept per level in a
`ContourCache`, so panning and zooming never recompute them, a 3D plane visited again is not
computed again, and moving the levels one step up or down (by the ratio between levels) leaves
all but one level as they were: only that one is computed.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass

import contourpy
import numpy as np

log = logging.getLogger(__name__)

__all__ = [
    "ContourCache",
    "Lines",
    "contour_lines",
    "estimate_vertices",
    "join_lines",
    "level_key",
]


@dataclass(frozen=True)
class Lines:
    """Contour lines in ppm: ``x`` and ``y`` with NaN between lines; ``seconds`` it took."""

    x: np.ndarray
    y: np.ndarray
    seconds: float = 0.0

    @property
    def n_vertices(self) -> int:
        return int(np.count_nonzero(np.isfinite(self.x)))

    @property
    def empty(self) -> bool:
        return self.x.size == 0


EMPTY = Lines(np.empty(0), np.empty(0))


def level_key(level: float) -> float:
    """A level rounded to 8 significant digits, so that a floor raised and lowered again by the
    same ratio finds its lines."""
    return float(f"{level:.8g}")


def contour_lines_by_level(
    z: np.ndarray, levels: np.ndarray, x_ppm: tuple[float, float], y_ppm: tuple[float, float]
) -> list[Lines]:
    """Contour lines of ``z`` (rows: y, columns: x) at each of ``levels``, in ppm.

    ``x_ppm`` and ``y_ppm`` are (shift of point 0, ppm per point, negative when the shift falls
    with the index, as for every NMR axis) of the column and row axes: the shift of point ``i``
    is ``x_ppm[0] + i * x_ppm[1]``. The time taken is shared out over the levels.
    """
    t0 = time.perf_counter()
    z = np.ascontiguousarray(z, dtype=np.float64)
    levels = np.asarray(levels, dtype=float)
    if z.ndim != 2 or min(z.shape) < 2 or not levels.size:
        return [EMPTY] * levels.size
    gen = contourpy.contour_generator(z=z, line_type="ChunkCombinedNan")
    out = []
    for (chunks,) in gen.multi_lines(levels):
        parts = [c for c in chunks if c is not None and len(c)]
        if not parts:
            out.append((np.empty(0), np.empty(0)))
            continue
        pts = np.concatenate(parts) if len(parts) > 1 else parts[0]
        out.append((x_ppm[0] + pts[:, 0] * x_ppm[1], y_ppm[0] + pts[:, 1] * y_ppm[1]))
    seconds = (time.perf_counter() - t0) / len(out)
    return [Lines(x, y, seconds) for x, y in out]


def join_lines(parts: list[Lines]) -> Lines:
    """Several levels' lines as one, NaN between them."""
    parts = [p for p in parts if not p.empty]
    if not parts:
        return EMPTY
    if len(parts) == 1:
        return parts[0]
    nan = np.full(1, np.nan)
    x = np.concatenate([a for p in parts for a in (p.x, nan)][:-1])
    y = np.concatenate([a for p in parts for a in (p.y, nan)][:-1])
    return Lines(x, y, sum(p.seconds for p in parts))


def estimate_vertices(counts: dict[float, int], levels) -> float:
    """About how many vertices the contours at ``levels`` have, from ``counts``, the vertices
    drawn per level (keyed by `level_key`). Levels drawn count as drawn; levels below the
    lowest drawn one follow the growth between the two lowest (as a power of the level: the
    count rises steeply into the noise, so this is a low estimate there); levels above the
    highest take its count. No counts: 0 (nothing known)."""
    if not counts:
        return 0.0
    known = sorted(counts)
    lo, hi = known[0], known[-1]
    slope = 1.0
    if len(known) > 1 and counts[known[1]] > 0 and counts[lo] > 0:
        slope = float(np.log(counts[lo] / counts[known[1]]) / np.log(known[1] / lo))
    slope = float(np.clip(slope, 0.0, 8.0))
    total = 0.0
    for v in levels:
        k = level_key(v)
        if k in counts:
            total += counts[k]
        elif k < lo:
            total += counts[lo] * (lo / k) ** slope
        elif k > hi:
            total += counts[hi]
        else:  # between drawn levels (another climb): the nearest one below
            total += counts[max(c for c in known if c < k)]
    return total


def contour_lines(
    z: np.ndarray, levels: np.ndarray, x_ppm: tuple[float, float], y_ppm: tuple[float, float]
) -> Lines:
    """Contour lines of ``z`` at all ``levels`` as one `Lines` (see `contour_lines_by_level`)."""
    return join_lines(contour_lines_by_level(z, levels, x_ppm, y_ppm))


class ContourCache:
    """Least-recently-used store of computed `Lines`, keyed by whatever identifies a dataset,
    its plane, its levels and the sign. ``max_vertices`` bounds the memory (16 bytes per
    vertex)."""

    def __init__(self, max_vertices: int = 20_000_000) -> None:
        self.max_vertices = max_vertices
        self._store: OrderedDict[tuple, Lines] = OrderedDict()
        self._vertices = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple, compute) -> Lines:
        """The lines for ``key``, computed by ``compute()`` when not stored."""
        found = self.lookup(key)
        if found is None:
            found = compute()
            self.put(key, found)
        return found

    def lookup(self, key: tuple) -> Lines | None:
        found = self._store.get(key)
        if found is None:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return found

    def put(self, key: tuple, lines: Lines) -> None:
        if key in self._store:
            self._vertices -= self._store.pop(key).x.size
        self._store[key] = lines
        self._vertices += lines.x.size
        while self._vertices > self.max_vertices and len(self._store) > 1:
            _, old = self._store.popitem(last=False)
            self._vertices -= old.x.size

    def levels(self, base: tuple, levels, compute) -> Lines:
        """The lines of every level in ``levels`` as one (see `level_lines`)."""
        return join_lines(self.level_lines(base, levels, compute))

    def level_lines(self, base: tuple, levels, compute) -> list[Lines]:
        """The lines of each level in ``levels``, keyed ``base + (level_key(level),)``; the
        levels not stored are computed together by ``compute(missing levels)``, which returns
        one `Lines` per level."""
        keys = [base + (level_key(v),) for v in levels]
        found = [self.lookup(k) for k in keys]
        missing = [i for i, f in enumerate(found) if f is None]
        if missing:
            new = compute(np.asarray([levels[i] for i in missing], dtype=float))
            for i, lines in zip(missing, new, strict=True):
                self.put(keys[i], lines)
                found[i] = lines
        return found

    def cached_levels(self, base: tuple, levels) -> Lines | None:
        """The lines of every level in ``levels`` as one when all are stored, else None."""
        found = self.cached_level_lines(base, levels)
        return None if found is None else join_lines(found)

    def cached_level_lines(self, base: tuple, levels) -> list[Lines] | None:
        """The lines of each level in ``levels`` when all are stored (as `level_lines`), else
        None; nothing is computed."""
        found = []
        for v in levels:
            lines = self._store.get(base + (level_key(v),))
            if lines is None:
                return None
            found.append(lines)
        for v in levels:
            self._store.move_to_end(base + (level_key(v),))
        return found

    def __len__(self) -> int:
        return len(self._store)
