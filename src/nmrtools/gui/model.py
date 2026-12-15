# SPDX-License-Identifier: GPL-3.0-or-later
"""What the viewer keeps, without Qt: datasets (each read once), how a window shows each of
them (which axes, which plane of a 3D), contour settings, and the two crosshairs shared by
nucleus across windows (docs/GUI.md, "Principles" 1 and 7, "Crosshairs").
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from nmrtools import io
from nmrtools.picking import estimate_noise
from nmrtools.plots import contour_levels
from nmrtools.spectrum import Axis, Spectrum

log = logging.getLogger(__name__)

__all__ = [
    "CROSSHAIRS",
    "ContourSettings",
    "Crosshairs",
    "Dataset",
    "DatasetView",
    "Workspace",
    "readout",
]


@dataclass(eq=False)
class Dataset:
    """A spectrum read once, with its noise and largest absolute value (for the levels)."""

    spectrum: Spectrum
    name: str
    path: str = ""
    noise: float = 1.0
    top: float = 1.0

    @classmethod
    def from_spectrum(cls, spectrum: Spectrum, name: str | None = None, path: str = "") -> Dataset:
        noise = estimate_noise(spectrum).sigma
        top = float(np.nanmax(np.abs(spectrum.data))) if spectrum.data.size else 1.0
        if not noise > 0:
            noise = top / 1000 if top > 0 else 1.0
            log.warning("%s: no noise estimate; levels start from %.3g", name, noise)
        return cls(spectrum, name or spectrum.name or Path(path).stem, path, noise, top)

    @property
    def ndim(self) -> int:
        return self.spectrum.ndim

    @property
    def nuclei(self) -> tuple[str, ...]:
        return tuple(ax.nucleus or ax.label for ax in self.spectrum.axes)

    def describe(self) -> str:
        """``1H x 15N, 919 x 256``: the axes from the direct dimension."""
        axes = self.spectrum.axes[::-1]
        return (" x ".join(ax.nucleus or ax.label for ax in axes) + ", "
                + " x ".join(str(ax.size) for ax in axes))  # fmt: skip


def default_axes(spectrum: Spectrum) -> tuple[int, int, int | None]:
    """(x, y, plane) array axes: 1H across (the direct dimension when there is no 1H axis);
    for a 3D, the plane steps through the remaining axis with the fewest points (15N in an
    HNCACB or CBCANH, whose planes are then 13C-1H)."""
    axes = spectrum.axes
    h = [i for i, ax in enumerate(axes) if ax.nucleus == "1H"]
    x = h[-1] if h else spectrum.ndim - 1
    rest = [i for i in range(spectrum.ndim) if i != x]
    if spectrum.ndim == 2:
        return x, rest[0], None
    if spectrum.ndim != 3:
        raise ValueError(f"{spectrum.name or 'spectrum'}: {spectrum.ndim}D data cannot be shown")
    plane = min(rest, key=lambda i: (axes[i].size, i))
    y = next(i for i in rest if i != plane)
    return x, y, plane


@dataclass
class DatasetView:
    """How one window shows one dataset: the array axes across (``x``) and up (``y``), and for
    a 3D the axis the planes step through and the plane shown."""

    x: int
    y: int
    plane_axis: int | None = None
    plane: int = 0

    @classmethod
    def default(cls, dataset: Dataset) -> DatasetView:
        x, y, p = default_axes(dataset.spectrum)
        view = cls(x, y, p)
        if p is not None:
            view.plane = dataset.spectrum.axes[p].size // 2
        return view

    def x_axis(self, dataset: Dataset) -> Axis:
        return dataset.spectrum.axes[self.x]

    def y_axis(self, dataset: Dataset) -> Axis:
        return dataset.spectrum.axes[self.y]

    def plane_axis_obj(self, dataset: Dataset) -> Axis | None:
        return None if self.plane_axis is None else dataset.spectrum.axes[self.plane_axis]

    def n_planes(self, dataset: Dataset) -> int:
        ax = self.plane_axis_obj(dataset)
        return 1 if ax is None else ax.size

    def plane_ppm(self, dataset: Dataset) -> float | None:
        ax = self.plane_axis_obj(dataset)
        return None if ax is None else float(ax.ppm(self.plane))

    def step(self, dataset: Dataset, n: int) -> bool:
        """Move ``n`` planes (clipped to the data); returns whether the plane changed."""
        new = int(np.clip(self.plane + n, 0, self.n_planes(dataset) - 1))
        changed = new != self.plane
        self.plane = new
        return changed

    def set_plane_axis(self, dataset: Dataset, axis: int) -> None:
        """Step through ``axis`` instead; 1H stays across where it can."""
        if dataset.ndim != 3:
            raise ValueError("planes only for 3D data")
        others = [i for i in range(3) if i != axis]
        h = [i for i in others if dataset.spectrum.axes[i].nucleus == "1H"]
        self.x = h[-1] if h else others[-1]
        self.y = next(i for i in others if i != self.x)
        self.plane_axis = axis
        self.plane = dataset.spectrum.axes[axis].size // 2

    def key(self) -> tuple:
        """What identifies the plane shown (for the contour cache)."""
        return (self.x, self.y, self.plane_axis, self.plane if self.plane_axis is not None else 0)

    def plane_data(self, dataset: Dataset) -> np.ndarray:
        """The 2D array shown, rows along ``y`` and columns along ``x``."""
        data = dataset.spectrum.data
        if self.plane_axis is not None:
            data = np.take(data, self.plane, axis=self.plane_axis)
            keep = [i for i in range(3) if i != self.plane_axis]
            order = [keep.index(self.y), keep.index(self.x)]
        else:
            order = [self.y, self.x]
        return np.transpose(data, order)

    def value_at(self, dataset: Dataset, x_ppm: float, y_ppm: float) -> float:
        """The value of the shown plane at a position (bilinear between points; NaN outside)."""
        z = self.plane_data(dataset)
        ix = float(self.x_axis(dataset).index(x_ppm))
        iy = float(self.y_axis(dataset).index(y_ppm))
        if not (0 <= ix <= z.shape[1] - 1 and 0 <= iy <= z.shape[0] - 1):
            return float("nan")
        return float(ndimage.map_coordinates(z, [[iy], [ix]], order=1)[0])


@dataclass
class ContourSettings:
    """Contour display of one dataset in one window (docs/GUI.md, "Contour settings").

    ``floor``: lowest level in units of the noise; ``climb``: ratio between levels; ``count``:
    number of levels, or None to go up to the dataset's largest value, so strong peaks are drawn
    solid (`nmrtools.plots.contour_levels`, at most 60 levels).
    """

    shown: bool = True
    positive: bool = True
    negative: bool = True
    pos_color: str = "#1f3a93"
    neg_color: str = "#8a8a8a"
    width: float = 1.0
    floor: float = 5.0
    climb: float = 1.2
    count: int | None = None

    def levels(self, dataset: Dataset) -> np.ndarray:
        return contour_levels(dataset.noise, self.floor, self.climb, self.count, top=dataset.top)

    def step(self, n: int) -> None:
        """Lowest level ``n`` level steps up (towards the peak tops) or down (into the noise)."""
        self.floor = float(max(0.05, self.floor * self.climb**n))

    def automatic(self) -> None:
        """Levels from the noise: 5 x noise up by 1.2 to the largest value."""
        self.floor, self.climb, self.count = 5.0, 1.2, None


CROSSHAIRS = ("black", "red")


@dataclass
class Crosshairs:
    """The black and red crosshairs, as a shift per nucleus, shared by every window that shows
    that nucleus (docs/GUI.md, "Crosshairs")."""

    positions: dict[str, dict[str, float]] = field(
        default_factory=lambda: {c: {} for c in CROSSHAIRS}
    )

    def place(self, color: str, shifts: dict[str, float]) -> None:
        if color not in CROSSHAIRS:
            raise ValueError(f"crosshair {color!r}: one of {CROSSHAIRS}")
        self.positions[color].update({n: float(v) for n, v in shifts.items()})

    def get(self, color: str, nucleus: str) -> float | None:
        return self.positions[color].get(nucleus)

    def clear(self, color: str | None = None) -> None:
        for c in CROSSHAIRS if color is None else (color,):
            self.positions[c].clear()


def readout(
    crosshairs: Crosshairs,
    axes: tuple[Axis, Axis],
    values: dict[str, float] | None = None,
) -> str:
    """One line for a window's status bar: each crosshair's position along the window's
    ``axes`` (x, y), their difference in ppm and in Hz (with each axis' spectrometer
    frequency), and the values at each crosshair and their ratio."""
    parts = []
    nuclei = [ax.nucleus or ax.label for ax in axes]
    pos = {c: [crosshairs.get(c, n) for n in nuclei] for c in CROSSHAIRS}
    for c in CROSSHAIRS:
        if any(p is not None for p in pos[c]):
            parts.append(f"{c} " + "  ".join("-" if p is None else f"{p:.3f}" for p in pos[c]))
    diffs = []
    for ax, b, r in zip(axes, pos["black"], pos["red"], strict=True):
        if b is not None and r is not None:
            d = r - b
            diffs.append(f"{d:+.3f} ppm / {d * ax.sf:+.1f} Hz")
    if diffs:
        parts.append("d " + "  ".join(diffs))
    if values:
        vb, vr = values.get("black"), values.get("red")
        shown = [f"{c} {v:.3g}" for c, v in (("black", vb), ("red", vr))
                 if v is not None and np.isfinite(v)]  # fmt: skip
        if shown:
            text = "I " + "  ".join(shown)
            if vb and vr and np.isfinite(vb) and np.isfinite(vr):
                text += f"  red/black {vr / vb:.3g}"
            parts.append(text)
    return "    ".join(parts)


class Workspace:
    """The datasets open in the viewer, each read once (docs/GUI.md, "Principles" 7), and the
    shared crosshairs."""

    def __init__(self) -> None:
        self.datasets: list[Dataset] = []
        self.crosshairs = Crosshairs()

    def open(self, path: str | Path) -> Dataset:
        """The dataset of ``path``, read now unless it is open already."""
        key = os.path.realpath(path)
        for d in self.datasets:
            if d.path and os.path.realpath(d.path) == key:
                return d
        spectrum = io.read_spectrum(path)
        return self.add(Dataset.from_spectrum(spectrum, Path(path).stem, str(path)))

    def add(self, dataset: Dataset) -> Dataset:
        names = {d.name for d in self.datasets}
        base, n = dataset.name, 2
        while dataset.name in names:
            dataset.name = f"{base} ({n})"
            n += 1
        self.datasets.append(dataset)
        log.info("opened %s: %s, noise %.3g", dataset.name, dataset.describe(), dataset.noise)
        return dataset

    def by_name(self, name: str) -> Dataset:
        for d in self.datasets:
            if d.name == name:
                return d
        raise KeyError(name)
