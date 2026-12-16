# SPDX-License-Identifier: GPL-3.0-or-later
"""How a Spectra window shows peak lists, without Qt (docs/GUI.md, "Peak lists"): per list its
display settings, which of its dimensions go on the window's x, y and z, and which peaks a
plane or a stack shows.

A list follows the window's axes by its nuclei, as datasets do. A list with a dimension on the
window's z axis shows its peaks on the planes shown (z within half a plane spacing of them:
"on-plane") and, as set per list, those up to some planes beyond ("off-plane", owner, 15 Dec
2026: the usual convention). Coloured by planes, off-plane peaks have a colour of their own;
coloured by anything else, they are drawn in a paler tint of their group's colour (owner, 15 Dec
2026), so both show at once. A list without a z
dimension (an HSQC list over a 3D) shows all its peaks on every plane, and so does a 3D list on
a window without z.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nmrtools.gui.model import WindowAxes
from nmrtools.peaklists import PeakList

__all__ = [
    "LABELS",
    "LIST_COLORS",
    "MARKS",
    "PeakListView",
    "list_dims",
    "paler",
    "peak_groups",
    "plane_classes",
    "resolve_dims",
]

MARKS = ("cross", "box")  # a cross of fixed size on screen; a box as wide as the linewidths
LABELS = ("label", "x label", "y label", "number", "none")
# colours for lists that match no dataset of the window, in order (colour-blind safe)
LIST_COLORS = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9")
# what a list's peaks can be coloured by (owner, 15 Dec 2026), and the groups of each; each
# group has a colour and can be hidden. The first group takes the list's colour.
GROUPS = {
    "planes": ("on-plane", "off-plane"),
    "one colour": ("all",),
    "assigned": ("assigned", "unassigned"),
    "labelled dimensions": ("all labelled", "some labelled", "none labelled"),
    "sign": ("positive", "negative", "no height"),
}
COLOR_BY = tuple(GROUPS)
# default colours of the other groups (off-plane: a paler tint of the list's colour)
_GROUP_COLORS = {"unassigned": "#808080", "some labelled": "#e69f00",
                 "none labelled": "#808080", "negative": "#d55e00",
                 "no height": "#808080"}  # fmt: skip
_ALTERNATES = ("#808080", "#e69f00", "#cc79a7", "#009e73", "#56b4e9")


@dataclass
class PeakListView:
    """How one window shows one peak list. ``size``: the cross's arm in pixels; ``label_size``:
    the labels' font size in points (per list for now; a default for new lists goes in the
    general settings when those are built, owner, 16 Dec 2026); ``dims``: the list's
    dimensions on x, y and z chosen in the Peaks tab (None: by nucleus); ``planes``:
    off-plane peaks shown up to this many planes beyond the planes shown (0: on-plane peaks
    only). ``color_by`` sorts the peaks into groups (`GROUPS`): the first is drawn in
    ``color``, the others in ``group_colors`` (by group name; defaults where not set,
    off-plane ``off_color`` or a paler tint of ``color``), and a group in ``hidden`` is not
    drawn. ``alias``: peaks outside the spectrum's window drawn where they alias into it (owner,
    16 Dec 2026; off: where the list puts them)."""

    shown: bool = True
    color: str = LIST_COLORS[0]
    mark: str = "cross"
    size: int = 6
    labels: str = "label"
    label_size: float = 8.0
    dims: tuple[int, int, int | None] | None = None
    planes: int = 2
    off_color: str | None = None
    color_by: str = "planes"
    group_colors: dict[str, str] = field(default_factory=dict)
    hidden: list[str] = field(default_factory=list)
    alias: bool = False

    @property
    def off(self) -> str:
        """The colour of off-plane peaks."""
        return self.off_color or paler(self.color)

    @property
    def groups(self) -> tuple[str, ...]:
        return GROUPS.get(self.color_by, GROUPS["one colour"])

    def group_color(self, group: str) -> str:
        """The colour of ``group``: the list's for the first group, else the one chosen, else
        a default unlike the list's colour."""
        if group == self.groups[0]:
            return self.color
        if group == "off-plane":
            return self.off
        if group in self.group_colors:
            return self.group_colors[group]
        default = _GROUP_COLORS.get(group, _ALTERNATES[0])
        if default.lower() != self.color.lower():
            return default
        return next(c for c in _ALTERNATES if c.lower() != self.color.lower())

    def set_group_color(self, group: str, color: str) -> None:
        if group == self.groups[0]:
            self.color = color
        elif group == "off-plane":
            self.off_color = color
        else:
            self.group_colors[group] = color

    def group_shown(self, group: str) -> bool:
        return group not in self.hidden

    def show_group(self, group: str, on: bool) -> None:
        if on and group in self.hidden:
            self.hidden.remove(group)
        elif not on and group not in self.hidden:
            self.hidden.append(group)


def paler(color: str, amount: float = 0.6) -> str:
    """``color`` (``#rrggbb``) mixed with white."""
    c = color.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return "#" + "".join(f"{int(v + (255 - v) * amount):02x}" for v in (r, g, b))


def list_dims(pl: PeakList, axes: WindowAxes) -> list[tuple[int, int, int | None]]:
    """The ways ``pl`` can show on a window with ``axes``: (x, y, z) dimensions of the list
    whose nuclei match the window's, z None where the list or the window has no third axis.
    Empty when it cannot show (a nucleus missing, or a third dimension that is not the window's
    z)."""
    nuclei = pl.nuclei
    out = []
    for x in range(pl.ndim):
        for y in range(pl.ndim):
            if x == y or nuclei[x] != axes.x or nuclei[y] != axes.y:
                continue
            rest = [i for i in range(pl.ndim) if i not in (x, y)]
            if not rest or axes.z is None:
                out.append((x, y, None))
                continue
            for z in rest:
                if nuclei[z] == axes.z:
                    out.append((x, y, z))
    return out


def _valid(pl: PeakList, dims) -> bool:
    if dims is None or len(dims) != 3:
        return False
    used = [d for d in dims if d is not None]
    return len(set(used)) == len(used) and all(0 <= d < pl.ndim for d in used) \
        and dims[0] is not None and dims[1] is not None  # fmt: skip


def resolve_dims(pl: PeakList, axes: WindowAxes,
                 chosen: tuple[int, int, int | None] | None = None
                 ) -> tuple[int, int, int | None] | None:  # fmt: skip
    """The dimensions to show ``pl`` with: ``chosen`` when it is a valid choice (any
    dimensions; the nuclei need not match), else the first of `list_dims`; None when the list
    cannot show."""
    if chosen is not None and _valid(pl, chosen):
        return tuple(chosen)
    options = list_dims(pl, axes)
    return options[0] if options else None


def shown_positions(pl: PeakList, dims: tuple[int, int, int | None], axes,
                    alias: bool) -> tuple[list, list]:  # fmt: skip
    """Where the peaks of ``pl`` are drawn on x, y and z (``dims``; None for no z), and their
    folds there: as the list writes them (folds 0), or with ``alias``, aliased into the windows
    of ``axes`` (a spectrum `nmrtools.spectrum.Axis` per window axis; None: not folded on it),
    so that written = drawn + fold x the spectral width. Peaks with no shift stay NaN."""
    pos, folds = [], []
    for d, ax in zip(dims, axes, strict=True):
        if d is None:
            pos.append(None)
            folds.append(None)
            continue
        p = pl.ppm(d).astype(float)
        k = np.zeros(len(p), int)
        if alias and ax is not None:
            ok = np.isfinite(p)
            p = p.copy()
            p[ok], k[ok] = ax.fold(p[ok])
        pos.append(p)
        folds.append(k)
    return pos, folds


def fold_text(folds: list) -> list[str]:
    """Per peak, its folds on the axes it was folded on (``"+1"``, ``"-1,+2"``), else ""."""
    ks = [k for k in folds if k is not None]
    if not ks:
        return []
    return [",".join(f"{int(k):+d}" for k in row if k) for row in zip(*ks, strict=True)]


def plane_classes(pl: PeakList, dims: tuple[int, int, int | None],
                  z_range: tuple[float, float] | None, spacing: float = 0.0,
                  planes: int = 0, zs: np.ndarray | None = None,
                  ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Which peaks of ``pl`` a window shows, and which of them are on-plane. ``z_range``: the
    shifts (low, high) of the first and last plane shown, None without planes. Shown: peaks
    with x and y shifts and, when the list has a dimension on z, a z shift within ``z_range``
    widened by half a plane spacing (``spacing``, ppm) plus ``planes`` planes. On-plane: within
    it widened by half a plane only. Without a z dimension every peak shown is on-plane.
    ``zs``: the z shifts drawn (aliased), else the list's."""
    x, y, z = dims
    shown = np.isfinite(pl.ppm(x)) & np.isfinite(pl.ppm(y))
    if z is None or z_range is None:
        return shown, shown.copy()
    low, high = z_range
    zs = pl.ppm(z) if zs is None else zs
    half = abs(spacing) / 2
    on = shown & (zs >= low - half) & (zs <= high + half)
    reach = half + max(0, int(planes)) * abs(spacing)
    return shown & (zs >= low - reach) & (zs <= high + reach), on


def peak_groups(pl: PeakList, mode: str, on: np.ndarray) -> np.ndarray:
    """The group (index into `GROUPS` [``mode``]) of each peak of ``pl``; ``on``: which are
    on-plane (`plane_classes`).

    - planes: on-plane, off-plane;
    - assigned: a label in any dimension, or none;
    - labelled dimensions: a label in every dimension, in some, in none (what is filled in,
      not what it means);
    - sign: positive or negative height, or no height in the list."""
    n = len(pl.peaks)
    if mode == "planes":
        return np.where(np.asarray(on, bool), 0, 1)
    if mode in ("assigned", "labelled dimensions"):
        labelled = np.column_stack([pl.labels(i).to_numpy(str) != "" for i in range(pl.ndim)]) \
            if pl.ndim else np.zeros((n, 0), bool)  # fmt: skip
        count = labelled.sum(axis=1)
        if mode == "assigned":
            return np.where(count > 0, 0, 1)
        return np.where(count == pl.ndim, 0, np.where(count > 0, 1, 2))
    if mode == "sign":
        h = pl.peaks["intensity"].to_numpy(float)
        return np.where(np.isnan(h), 2, np.where(h < 0, 1, 0))
    return np.zeros(n, int)
