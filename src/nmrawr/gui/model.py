# SPDX-License-Identifier: GPL-3.0-or-later
"""What the viewer keeps, without Qt: datasets (each read once), how a window shows each of
them (which axes, which plane of a 3D), contour settings, and the two crosshairs shared by
nucleus across windows (docs/GUI.md, "Principles" 1 and 7, "Crosshairs").
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from nmrawr import io
from nmrawr.peaklists import PeakList
from nmrawr.picking import estimate_noise
from nmrawr.plots import contour_levels
from nmrawr.spectrum import Axis, Spectrum

log = logging.getLogger(__name__)

__all__ = [
    "CROSSHAIRS",
    "MEMORY_LIMIT",
    "ContourSettings",
    "Crosshairs",
    "Dataset",
    "DatasetView",
    "PlotSettings",
    "UnreadableDataset",
    "Workspace",
]


MEMORY_LIMIT = 2**30  # bytes of spectrum data a workspace keeps read (`Workspace.trim`)


class UnreadableDataset(Exception):
    """A dataset's data could not be read (its file gone, changed or not readable)."""


class Dataset:
    """A spectrum and what the viewer needs of it (docs/GUI.md, "Hundreds of spectra"): its
    axes, known from the moment it is opened, and its data, noise and largest absolute value
    (for the levels), read the first time they are asked for. With ``read`` (how to read the
    spectrum again), the data can be dropped (`unload`) and are read again when needed; the
    noise and largest value are kept.

    ``spectrum`` given: read already. Otherwise ``axes`` and ``read`` are needed. ``noise``
    and ``top`` are measured when the data are first read, unless given.
    """

    def __init__(self, spectrum: Spectrum | None = None, name: str = "", path: str = "",
                 noise: float | None = None, top: float | None = None, *,
                 axes: Sequence[Axis] | None = None,
                 read: Callable[[], Spectrum] | None = None) -> None:  # fmt: skip
        if spectrum is None and (axes is None or read is None):
            raise ValueError("a dataset needs its spectrum, or its axes and how to read it")
        self._spectrum = spectrum
        self.axes: tuple[Axis, ...] = tuple(spectrum.axes if spectrum is not None else axes)
        self.name = name or (spectrum.name if spectrum is not None else "") or Path(path).stem
        self.path = path
        self._noise = noise
        self._top = top
        self._read = read
        self.error = ""  # why the data could not be read (it is not tried again)
        self.used = 0.0  # when the data were last asked for (time.monotonic)
        self.on_read: Callable[[Dataset], None] | None = None  # called after each read

    @classmethod
    def from_spectrum(cls, spectrum: Spectrum, name: str | None = None, path: str = "",
                      read: Callable[[], Spectrum] | None = None) -> Dataset:  # fmt: skip
        """A dataset read already, its noise measured now."""
        d = cls(spectrum, name or spectrum.name or Path(path).stem, path, read=read)
        d._measure()
        return d

    def __repr__(self) -> str:
        return f"Dataset({self.name!r}, {self.describe()}, {'read' if self.loaded else 'not read'})"

    # ---------------------------------------------------------------- data, read when needed

    @property
    def spectrum(self) -> Spectrum:
        """The spectrum with its data, read now if it is not (`UnreadableDataset` if it cannot
        be)."""
        self.used = time.monotonic()
        if self._spectrum is None:
            self._load()
        return self._spectrum

    @property
    def loaded(self) -> bool:
        """Whether the data are in memory."""
        return self._spectrum is not None

    @property
    def nbytes(self) -> int:
        """Bytes of data in memory (0 when not read)."""
        return int(self._spectrum.data.nbytes) if self._spectrum is not None else 0

    def unload(self) -> bool:
        """Drop the data (read again when needed); only when they can be read again."""
        if self._spectrum is None or self._read is None:
            return False
        self._spectrum = None
        return True

    def _load(self) -> None:
        if self.error:
            raise UnreadableDataset(f"{self.name}: {self.error}")
        try:
            spectrum = self._read()
        except Exception as exc:  # noqa: BLE001 (any reader error: the dataset cannot be read)
            self.error = str(exc) or type(exc).__name__
            log.error("%s: cannot be read: %s", self.name, self.error)
            raise UnreadableDataset(f"{self.name}: {self.error}") from exc
        sizes = tuple(ax.size for ax in spectrum.axes)
        if sizes != tuple(ax.size for ax in self.axes):
            self.error = (f"its size changed since it was opened ({self.describe()}; now "
                          f"{' x '.join(map(str, sizes[::-1]))})")  # fmt: skip
            log.error("%s: %s", self.name, self.error)
            raise UnreadableDataset(f"{self.name}: {self.error}")
        self._spectrum = spectrum
        self.axes = tuple(spectrum.axes)
        if self._noise is None or self._top is None:
            self._measure()
        log.debug("%s: read (%.1f MB)", self.name, self.nbytes / 1e6)
        if self.on_read is not None:
            self.on_read(self)

    def _measure(self) -> None:
        spectrum = self._spectrum
        noise = estimate_noise(spectrum).sigma
        top = float(np.nanmax(np.abs(spectrum.data))) if spectrum.data.size else 1.0
        if not noise > 0:
            noise = top / 1000 if top > 0 else 1.0
            log.warning("%s: no noise estimate; levels start from %.3g", self.name, noise)
        self._noise, self._top = noise, top

    @property
    def noise(self) -> float:
        """The noise (read the data first if they have not been)."""
        if self._noise is None:
            self.spectrum  # noqa: B018 (reading measures it)
        return self._noise

    @noise.setter
    def noise(self, value: float) -> None:
        self._noise = value

    @property
    def top(self) -> float:
        """The largest absolute value (read the data first if they have not been)."""
        if self._top is None:
            self.spectrum  # noqa: B018 (reading measures it)
        return self._top

    @top.setter
    def top(self, value: float) -> None:
        self._top = value

    @property
    def noise_known(self) -> bool:
        """Whether the noise is known without reading the data."""
        return self._noise is not None

    # ---------------------------------------------------------------- from the axes alone

    @property
    def ndim(self) -> int:
        return len(self.axes)

    @property
    def nuclei(self) -> tuple[str, ...]:
        return tuple(ax.nucleus or ax.label for ax in self.axes)

    def describe(self) -> str:
        """``1H x 15N, 919 x 256``: the axes from the direct dimension."""
        axes = self.axes[::-1]
        return (" x ".join(ax.nucleus or ax.label for ax in axes) + ", "
                + " x ".join(str(ax.size) for ax in axes))  # fmt: skip


def dim_number(ndim: int, axis: int) -> int:
    """The dimension number of array axis ``axis`` as NMRViewJ and NMRPipe count: 1 is the
    direct dimension (the last array axis), 2 the next, and so on."""
    return ndim - axis


def default_axes(spectrum: Spectrum | Dataset) -> tuple[int, int, int | None]:
    """(x, y, plane) array axes: dimension 1 (the direct one) across, dimension 2 up, and for
    a 3D planes through dimension 3 (owner, 14 Dec 2026: every view is useful, so the default
    follows the dimensions; 13C-1H planes through 15N for an HNCACB, 1H-1H planes through 15N
    for a 15N NOESY, 13C-1H planes through the indirect 1H for an HCCH-TOCSY)."""
    if spectrum.ndim not in (2, 3):
        raise ValueError(f"{spectrum.name or 'spectrum'}: {spectrum.ndim}D data cannot be shown")
    n = spectrum.ndim
    return n - 1, n - 2, (0 if n == 3 else None)


def axis_name(ax: Axis) -> str:
    """An axis by its nucleus (its label when the nucleus is not known)."""
    return ax.nucleus or ax.label


@dataclass
class WindowAxes:
    """A window's axes (docs/GUI.md, "Axes across windows", "3D views"): the nucleus across
    (``x``), up (``y``) and, for 3D data, through the planes (``z``), with the z range in ppm
    (low, high). Every dataset of the window follows them by its own nuclei. A z range within
    one plane shows that plane; a wider one shows every plane in it on top of each other (a
    stack). In ppm, so 3D spectra with different plane spacing stay matched."""

    x: str
    y: str
    z: str | None = None
    z_range: tuple[float, float] | None = None
    links: dict[str, bool] = field(default_factory=dict)  # set by the user; see `linked`

    def linked(self, axis: str) -> bool:
        """Whether ``axis`` ("x" or "y") shares its crosshair position with every window
        showing its nucleus; otherwise the window keeps its own. By default x is linked, and y
        unless it has x's nucleus (a COSY, an HCCH plane: one 1H follows the other windows)."""
        if axis in self.links:
            return self.links[axis]
        return axis == "x" or (axis == "y" and self.y != self.x)

    def set_linked(self, axis: str, on: bool) -> None:
        """Link or unlink ``axis``; linking it unlinks the other axis with the same nucleus
        (one position per nucleus is shared)."""
        other = {"x": "y", "y": "x"}[axis]
        self.links[axis] = on
        if on and getattr(self, other) == getattr(self, axis):
            self.links[other] = False

    def nucleus(self, axis: str) -> str | None:
        return getattr(self, axis)

    @classmethod
    def for_dataset(cls, dataset: Dataset) -> WindowAxes:
        """Dimension 1 across, 2 up, and for a 3D its middle plane through dimension 3
        (`default_axes`)."""
        x, y, p = default_axes(dataset)
        axes = dataset.axes
        out = cls(axis_name(axes[x]), axis_name(axes[y]))
        if p is not None:
            out.add_z(axes[p])
        return out

    def add_z(self, ax: Axis) -> None:
        """Planes through ``ax``'s nucleus, at its middle plane."""
        middle = float(ax.ppm(ax.size // 2))
        self.z, self.z_range = axis_name(ax), (middle, middle)

    def set_z_range(self, low: float, high: float) -> None:
        self.z_range = (min(low, high), max(low, high))

    def step_z(self, ax: Axis, n: int) -> bool:
        """Move the z range ``n`` planes of ``ax`` (towards higher plane numbers: lower ppm),
        keeping its width and staying within ``ax``; returns whether it moved."""
        if self.z_range is None:
            return False
        low, high = self.z_range
        shift = -n * ax.ppm_per_point
        lo_lim, hi_lim = sorted(ax.limits)
        width = min(high - low, hi_lim - lo_lim)
        new_low = float(np.clip(low + shift, lo_lim, hi_lim - width))
        new = (new_low, new_low + width)
        moved = not np.allclose(new, self.z_range)
        self.z_range = new
        return moved


def dataset_dims(dataset: Dataset, axes: WindowAxes) -> list[tuple[int, int, int | None]]:
    """The ways ``dataset`` can show on a window with ``axes``: (x, y, plane) array axes whose
    nuclei match, the default first (for a nucleus that appears twice, as 1H in a 15N NOESY,
    the later array axis, the direct one, goes across). Empty when it cannot (a nucleus
    missing)."""
    names = [axis_name(ax) for ax in dataset.axes]
    ndim = len(names)
    if ndim not in (2, 3):
        return []
    out = []
    for x in reversed(range(ndim)):
        for y in range(ndim):
            if y == x or names[x] != axes.x or names[y] != axes.y:
                continue
            if ndim == 2:
                out.append((x, y, None))
                continue
            z = next(i for i in range(3) if i not in (x, y))
            if axes.z is None or names[z] == axes.z:
                out.append((x, y, z))
    return out


def _valid_dims(dataset: Dataset, dims: tuple[int, int, int | None]) -> bool:
    """Whether ``dims`` puts each array axis of ``dataset`` on one window axis."""
    used = [d for d in dims if d is not None]
    return sorted(used) == list(range(dataset.ndim)) and (dims[2] is None) == (dataset.ndim == 2)


@dataclass
class DatasetView:
    """How one window shows one dataset: the array axes across (``x``) and up (``y``), and for
    a 3D the axis through the planes and the planes shown (first and last, inclusive)."""

    x: int
    y: int
    plane_axis: int | None = None
    planes: tuple[int, int] = (0, 0)

    @classmethod
    def for_axes(cls, dataset: Dataset, axes: WindowAxes,
                 dims: tuple[int, int, int | None] | None = None) -> DatasetView | None:
        """The view of ``dataset`` on a window with ``axes`` (``dims``: a choice from
        `dataset_dims`, else its default); None when the dataset lacks one of the window's
        nuclei."""
        if dims is not None and _valid_dims(dataset, dims):
            x, y, p = dims  # chosen in the view tab: any dimensions, the nuclei need not match
        else:
            options = dataset_dims(dataset, axes)
            if not options:
                return None
            x, y, p = options[0]
        view = cls(x, y, p)
        if p is not None and axes.z_range is not None:
            view.set_z(dataset, *axes.z_range)
        return view

    @classmethod
    def default(cls, dataset: Dataset) -> DatasetView:
        return cls.for_axes(dataset, WindowAxes.for_dataset(dataset))

    def x_axis(self, dataset: Dataset) -> Axis:
        return dataset.axes[self.x]

    def y_axis(self, dataset: Dataset) -> Axis:
        return dataset.axes[self.y]

    def plane_axis_obj(self, dataset: Dataset) -> Axis | None:
        return None if self.plane_axis is None else dataset.axes[self.plane_axis]

    def n_planes(self, dataset: Dataset) -> int:
        ax = self.plane_axis_obj(dataset)
        return 1 if ax is None else ax.size

    def plane_list(self) -> list[int]:
        """The planes shown (one for a 2D)."""
        return list(range(self.planes[0], self.planes[1] + 1)) if self.plane_axis is not None \
            else [0]

    def set_z(self, dataset: Dataset, low: float, high: float) -> None:
        """Show the planes whose shifts lie in [low, high] ppm; the nearest plane to the middle
        when none does."""
        ax = self.plane_axis_obj(dataset)
        if ax is None:
            return
        ppm = ax.ppm_scale()
        tol = 1e-6 * abs(ax.ppm_per_point)
        inside = np.flatnonzero((ppm >= low - tol) & (ppm <= high + tol))
        if inside.size:
            self.planes = (int(inside.min()), int(inside.max()))
        else:
            i = int(np.clip(round(float(ax.index((low + high) / 2))), 0, ax.size - 1))
            self.planes = (i, i)

    def z_ppm(self, dataset: Dataset) -> tuple[float, float] | None:
        """The shifts of the first and last plane shown (low, high)."""
        ax = self.plane_axis_obj(dataset)
        if ax is None:
            return None
        a, b = (float(ax.ppm(i)) for i in self.planes)
        return min(a, b), max(a, b)

    def key(self, plane: int | None = None) -> tuple:
        """What identifies one plane shown (for the contour cache)."""
        return (self.x, self.y, self.plane_axis, 0 if self.plane_axis is None
                else self.planes[0] if plane is None else plane)  # fmt: skip

    def plane_data(self, dataset: Dataset, plane: int | None = None) -> np.ndarray:
        """One 2D array shown (``plane``: the first shown by default), rows along ``y`` and
        columns along ``x``."""
        data = dataset.spectrum.data
        if self.plane_axis is not None:
            data = np.take(data, self.planes[0] if plane is None else plane, axis=self.plane_axis)
            keep = [i for i in range(3) if i != self.plane_axis]
            order = [keep.index(self.y), keep.index(self.x)]
        else:
            order = [self.y, self.x]
        return np.transpose(data, order)

    def value_at(self, dataset: Dataset, x_ppm: float, y_ppm: float) -> float:
        """The value at a position (bilinear between points; NaN outside); in a stack, the
        value of largest size among its planes. Only the points around the position are read,
        however many planes there are."""
        ix = float(self.x_axis(dataset).index(x_ppm))
        iy = float(self.y_axis(dataset).index(y_ppm))
        data = dataset.spectrum.data
        if not (0 <= ix <= data.shape[self.x] - 1 and 0 <= iy <= data.shape[self.y] - 1):
            return float("nan")
        planes = self.plane_list()
        coords = np.zeros((data.ndim, len(planes)))
        coords[self.x], coords[self.y] = ix, iy
        if self.plane_axis is not None:
            coords[self.plane_axis] = planes
        values = ndimage.map_coordinates(data, coords, order=1)
        return float(values[np.argmax(np.abs(values))])

    def value_at_point(self, dataset: Dataset, x_ppm: float, y_ppm: float,
                       z_ppm: float | None = None) -> float:  # fmt: skip
        """The value at one point (bilinear between points; NaN outside): at ``z_ppm`` along
        the plane axis of a 3D (the first plane shown when None)."""
        data = dataset.spectrum.data
        coords = np.zeros((data.ndim, 1))
        coords[self.x] = float(self.x_axis(dataset).index(x_ppm))
        coords[self.y] = float(self.y_axis(dataset).index(y_ppm))
        if self.plane_axis is not None:
            ax = self.plane_axis_obj(dataset)
            coords[self.plane_axis] = self.planes[0] if z_ppm is None else float(ax.index(z_ppm))
        if any(not 0 <= coords[i, 0] <= data.shape[i] - 1 for i in range(data.ndim)):
            return float("nan")
        return float(ndimage.map_coordinates(data, coords, order=1)[0])


AUTO_LEVEL = 5.0  # the automatic level, x the dataset's noise
AUTO_CLIMB = 1.2  # Auto contours' climb, when it reaches the top in MAX_LINES
MAX_LINES = 60  # contour lines drawn at most per dataset and sign
_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def level_exponent(datasets: Sequence[Dataset]) -> int:
    """The power of ten a window shows its levels in (still the spectra's raw intensity units),
    so that the automatic level at the datasets' median noise reads between 1 and 10. Only
    the datasets whose noise is known count (the first is read when none is)."""
    known = [d.noise for d in datasets if d.noise_known]
    if not known and len(datasets):
        known = [datasets[0].noise]
    noise = float(np.median(known)) if known else 1.0
    return int(np.floor(np.log10(AUTO_LEVEL * noise))) if noise > 0 else 0


def power_of_ten(exponent: int) -> str:
    """``×10⁵`` for 5; empty for 0."""
    return f"×10{str(exponent).translate(_SUPERSCRIPT)}" if exponent else ""


@dataclass
class ContourSettings:
    """Contour display of one dataset in one window (docs/GUI.md, "Contour settings").

    ``level``: the lowest contour, in the spectrum's intensity units, so that one value can be
    set for a series and intensities compared directly; `automatic` sets it from the dataset's
    noise. ``climb``: ratio between levels; ``count``: number of contour lines (at most
    `MAX_LINES`); `auto_contours` sets both so that the lines reach the dataset's largest
    value and strong peaks are drawn solid. The climb is never changed otherwise.
    """

    shown: bool = True
    selected: bool = True  # operated on by the panel's buttons and the window's level and
    # plane actions
    pinned: bool = False  # drawn at every step through the datasets (a reference)
    positive: bool = True
    negative: bool = True
    pos_color: str = "#1f3a93"
    neg_color: str = "#8a8a8a"
    width: float = 1.0
    level: float = 1.0
    climb: float = AUTO_CLIMB
    count: int = 20
    # level, climb and lines not set yet: set as `for_dataset` would when the dataset is first
    # drawn (a dataset added hidden is not read until then)
    pending: bool = False

    @classmethod
    def for_dataset(cls, dataset: Dataset, **kwargs) -> ContourSettings:
        """Settings with the automatic level for ``dataset`` and, unless ``climb`` or ``count``
        is given, auto contours from there."""
        s = cls(**kwargs)
        s.automatic(dataset)
        if "climb" not in kwargs and "count" not in kwargs:
            s.auto_contours(dataset)
        return s

    def levels(self, dataset: Dataset) -> np.ndarray:
        """``count`` levels (at most `MAX_LINES`) from the level up by the climb."""
        return contour_levels(1.0, self.level, self.climb, min(self.count, MAX_LINES))

    def auto_contours(self, dataset: Dataset) -> None:
        """Climb and lines set to reach the dataset's largest value from the level (kept):
        `AUTO_CLIMB`, or the smallest climb (to 0.01, up) that reaches it in `MAX_LINES` lines,
        and the number of lines that climb needs. Both are then ordinary settings, shown in the
        table."""
        ratio = dataset.top / self.level
        if ratio <= 1:
            self.climb, self.count = AUTO_CLIMB, 1
            return
        needed = ratio ** (1 / (MAX_LINES - 1))
        self.climb = max(AUTO_CLIMB, float(np.ceil(needed * 100 - 1e-9) / 100))
        self.count = min(MAX_LINES, int(np.log(ratio) / np.log(self.climb)) + 1)

    def step(self, n: int) -> None:
        """The level ``n`` steps of the climb up (towards the peak tops) or down (into the
        noise)."""
        self.level = float(self.level * self.climb**n)

    def automatic(self, dataset: Dataset) -> None:
        """The level to `AUTO_LEVEL` x the dataset's noise; the climb and lines are kept."""
        self.level = AUTO_LEVEL * dataset.noise
        self.pending = False

    def settle(self, dataset: Dataset) -> None:
        """Pending settings (see ``pending``) to the automatic level and auto contours."""
        if self.pending:
            self.automatic(dataset)
            self.auto_contours(dataset)

    def in_noise(self, dataset: Dataset) -> float:
        """The level as a multiple of the dataset's noise."""
        return self.level / dataset.noise


@dataclass
class PlotSettings:
    """How a Spectra window's plot is drawn, on the screen and in figures exported (owner, 16
    Dec 2026: the same for both): an axis line on all four sides (``frame``), ticks on all
    four (numbers on the bottom and left only), and ``padding`` pixels between the axis titles
    and the window's edge. Set in the plot tab when it is built; these are the defaults."""

    frame: bool = True
    ticks_all: bool = True
    padding: int = 12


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


class Workspace:
    """The datasets and peak lists open in the viewer, each opened once (docs/GUI.md,
    "Principles" 7), and the shared crosshairs.

    A dataset's data are read when first needed; ``memory_limit`` bounds the bytes of data
    kept (`trim`). ``on_read`` is called with each dataset after its data are read.
    """

    def __init__(self, memory_limit: int = MEMORY_LIMIT) -> None:
        self.datasets: list[Dataset] = []
        self.peaklists: list[PeakList] = []
        self.crosshairs = Crosshairs()
        self.memory_limit = memory_limit
        self.on_read: Callable[[Dataset], None] | None = None
        self._paths: dict[str, Dataset] = {}  # by real path, so opening many stays quick

    @property
    def nbytes(self) -> int:
        """Bytes of spectrum data in memory."""
        return sum(d.nbytes for d in self.datasets)

    def trim(self, keep: Iterable[Dataset] = ()) -> list[Dataset]:
        """Drop the data of the datasets used least recently, except those in ``keep`` (the
        ones shown), until the data kept fit in ``memory_limit``; returns those dropped. Their
        data are read again when needed."""
        keep_ids = {id(d) for d in keep}
        total = self.nbytes
        dropped = []
        for d in sorted((d for d in self.datasets if d.loaded and id(d) not in keep_ids),
                        key=lambda d: d.used):  # fmt: skip
            if total <= self.memory_limit:
                break
            n = d.nbytes
            if d.unload():
                total -= n
                dropped.append(d)
        if dropped:
            log.debug("dropped the data of %d datasets (%.0f MB kept)", len(dropped), total / 1e6)
        return dropped

    def _read_one(self, dataset: Dataset) -> None:
        if self.on_read is not None:
            self.on_read(dataset)

    def open_peaklists(self, path: str | Path) -> list[PeakList]:
        """The peak lists of ``path`` (one, or several from an NMR-STAR or NEF file), read now
        unless they are open already."""
        key = os.path.realpath(path)
        known = [pl for pl in self.peaklists if pl.path and os.path.realpath(pl.path) == key]
        if known:
            return known
        return [self.add_peaklist(pl) for pl in io.read_peaklists_nd(path)]

    def add_peaklist(self, pl: PeakList) -> PeakList:
        """Add ``pl`` with a name no other open list has (peaks are referred to by list name
        and peak number)."""
        names = {x.name for x in self.peaklists}
        base, n = pl.name, 2
        while pl.name in names:
            pl.name = f"{base} ({n})"
            n += 1
        self.peaklists.append(pl)
        log.info("opened peak list %s: %s", pl.name, pl.describe())
        return pl

    def close_peaklist(self, pl: PeakList) -> None:
        if pl in self.peaklists:
            self.peaklists.remove(pl)

    def peaklist(self, name: str) -> PeakList:
        for pl in self.peaklists:
            if pl.name == name:
                return pl
        raise KeyError(name)

    def open(self, path: str | Path) -> Dataset:
        """The dataset of ``path`` unless it is open already: its axes now, its data when
        first needed (formats whose axes cannot be read alone are read whole now)."""
        key = os.path.realpath(path)
        known = self._paths.get(key)
        if known is not None and known in self.datasets:
            return known
        path_s = str(path)

        def read() -> Spectrum:
            return io.read_spectrum(path_s)

        axes = io.read_spectrum_axes(path)
        if axes is None:
            return self.add(Dataset.from_spectrum(read(), Path(path).stem, path_s, read=read))
        return self.add(Dataset(None, Path(path).stem, path_s, axes=axes, read=read))

    def add(self, dataset: Dataset) -> Dataset:
        names = {d.name for d in self.datasets}
        base, n = dataset.name, 2
        while dataset.name in names:
            dataset.name = f"{base} ({n})"
            n += 1
        self.datasets.append(dataset)
        if dataset.path:
            self._paths.setdefault(os.path.realpath(dataset.path), dataset)
        dataset.on_read = self._read_one
        if dataset.noise_known:
            log.info("opened %s: %s, noise %.3g", dataset.name, dataset.describe(), dataset.noise)
        else:
            log.info("opened %s: %s", dataset.name, dataset.describe())
        return dataset

    def by_name(self, name: str) -> Dataset:
        for d in self.datasets:
            if d.name == name:
                return d
        raise KeyError(name)
