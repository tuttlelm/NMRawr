# SPDX-License-Identifier: GPL-3.0-or-later
"""Processed (frequency-domain) spectra: an array of real intensities and the axes that give its
chemical-shift scale.

Array order follows NMRPipe and nmrglue: the last array axis is the direct (acquired) dimension,
so a 2D HSQC has shape ``(n_x, n_h)``. ``axes[i]`` describes array axis ``i``.

Shift scale of an axis, with ``i`` a 0-based point index::

    ppm(i) = ref_ppm + (ref_point - i) * sw / (sf * size)

which is NMRPipe's convention (``ORIG``, ``SW``, ``OBS``) and NMRViewJ's (``ref``, ``refpt``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np

from nmrtools.folding import fold_shift
from nmrtools.peaks import normalize_nucleus

log = logging.getLogger(__name__)

# spectrometer frequency of a nucleus relative to 1H (IUPAC Xi values / 100)
_FREQ_RATIO = {
    "1H": 1.0,
    "13C": 0.25145020,
    "15N": 0.10136767,
    "19F": 0.94094011,
    "31P": 0.40480742,
}


def axis_nucleus(name: object) -> str | None:
    """``"1H"``, ``"15N"`` or ``"13C"`` from a dimension label or nucleus name (``HN``, ``1H``,
    ``H1``, ``N``, ``15N``, ``N15``, ``13C``, ``C13``...), else None."""
    if not isinstance(name, str):
        return None
    n = name.strip().upper().lstrip("0123456789")
    if n.startswith("H"):
        return "1H"
    if n.startswith("F"):
        return "19F"
    if n.startswith("P"):
        return "31P"
    return normalize_nucleus(name)


@dataclass(frozen=True)
class Axis:
    """One dimension of a spectrum.

    ``sf`` is the spectrometer frequency of the nucleus in MHz, ``sw`` the spectral width in Hz,
    ``ref_ppm`` the shift at the 0-based point ``ref_point``. ``nucleus`` is ``"1H"``, ``"15N"``,
    ``"13C"``... or None when unknown.
    """

    label: str
    size: int
    sf: float
    sw: float
    ref_ppm: float
    ref_point: float = 0.0
    nucleus: str | None = None

    @property
    def ppm_per_point(self) -> float:
        return self.sw / (self.sf * self.size)

    @property
    def hz_per_point(self) -> float:
        return self.sw / self.size

    def ppm(self, index):
        """Shift (ppm) at a point index (scalar or array; fractional indices allowed)."""
        return self.ref_ppm + (self.ref_point - np.asarray(index, dtype=float)) * self.ppm_per_point

    def index(self, ppm):
        """Fractional point index of a shift (ppm)."""
        return self.ref_point + (self.ref_ppm - np.asarray(ppm, dtype=float)) / self.ppm_per_point

    def ppm_scale(self) -> np.ndarray:
        """Shifts of all points, from the first point (highest ppm) to the last."""
        return self.ppm(np.arange(self.size))

    @property
    def limits(self) -> tuple[float, float]:
        """(highest, lowest) shift of the points."""
        return float(self.ppm(0)), float(self.ppm(self.size - 1))

    @property
    def sw_ppm(self) -> float:
        """Spectral width in ppm: the period with which peaks outside the window fold in."""
        return self.sw / self.sf

    @property
    def top(self) -> float:
        """Upper edge of the window (half a point above the first point); the window is
        ``(top - sw_ppm, top]``."""
        return float(self.ppm(-0.5))

    def fold(self, ppm):
        """Where true shifts appear in this window, and the folds: ``(observed, k)`` with
        ``ppm = observed + k * sw_ppm`` (see `nmrtools.folding.fold_shift`)."""
        return fold_shift(ppm, self.top, self.sw_ppm)


@dataclass
class Spectrum:
    """A real, frequency-domain spectrum.

    ``data`` has one array axis per entry of ``axes`` (``data.shape[i] == axes[i].size``), the
    direct dimension last. ``properties`` holds named values stored with the spectrum (NMRViewJ
    dataset properties such as concentrations); ``metadata`` holds other format-specific values
    (contour level, colours...). Both are strings as read.
    """

    data: np.ndarray
    axes: tuple[Axis, ...]
    name: str = ""
    source: str = ""
    properties: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.axes = tuple(self.axes)
        if self.data.ndim != len(self.axes):
            raise ValueError(f"{self.data.ndim}D data with {len(self.axes)} axes")
        for i, (n, ax) in enumerate(zip(self.data.shape, self.axes, strict=True)):
            if n != ax.size:
                raise ValueError(f"axis {i} ({ax.label}): {n} points, axis says {ax.size}")
        self.axes = _fill_nuclei(self.axes)

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def axis_of(self, nucleus: str) -> int:
        """Index of the one array axis with this nucleus (``"1H"``, ``"15N"``, ``"13C"``)."""
        found = [i for i, ax in enumerate(self.axes) if ax.nucleus == nucleus]
        if len(found) != 1:
            labels = [(ax.label, ax.nucleus) for ax in self.axes]
            raise ValueError(f"{self.name or 'spectrum'}: {len(found)} {nucleus} axes in {labels}")
        return found[0]

    def hsqc_axes(self) -> tuple[int, int]:
        """(proton axis, heteronucleus axis) of a 2D spectrum with one 1H dimension."""
        if self.ndim != 2:
            raise ValueError(f"{self.name or 'spectrum'} is {self.ndim}D, not 2D")
        h = self.axis_of("1H")
        return h, 1 - h

    @property
    def nucleus_x(self) -> str | None:
        """The heteronucleus of a 2D 1H-X spectrum (as in the ``nucleus_x`` peak-table column)."""
        h, x = self.hsqc_axes()
        return self.axes[x].nucleus

    def with_reference(self, axis: int, ref_ppm: float, ref_point: float = 0.0) -> Spectrum:
        """A copy (sharing the data) with one axis re-referenced."""
        axes = list(self.axes)
        axes[axis] = replace(axes[axis], ref_ppm=ref_ppm, ref_point=ref_point)
        return replace(self, axes=tuple(axes))


def infer_nuclei(
    labels: list[str], sfs: list[float], known: list[str | None] | None = None
) -> list[str | None]:
    """The nucleus of each dimension: ``known`` where given, else from its label (``HN``,
    ``13C``, ``N``...), else from the ratio of its spectrometer frequency ``sfs`` (MHz) to the
    highest one when that dimension is 1H (a label such as ``X`` or ``w1`` says nothing). None
    where it cannot be told."""
    known = list(known) if known is not None else [None] * len(labels)
    nuclei = [k or axis_nucleus(lab) for k, lab in zip(known, labels, strict=True)]
    if all(nuclei) or not sfs or len(sfs) != len(labels):
        return nuclei
    sfs = [float(s) if s is not None and np.isfinite(s) else 0.0 for s in sfs]
    top = int(np.argmax(sfs))
    if nuclei[top] not in (None, "1H") or sfs[top] <= 0:
        return nuclei
    for i, n in enumerate(nuclei):
        if n is None and sfs[i] > 0:
            ratio = sfs[i] / sfs[top]
            guess = min(_FREQ_RATIO, key=lambda k: abs(_FREQ_RATIO[k] - ratio))
            if abs(_FREQ_RATIO[guess] - ratio) < 0.002:
                log.info("dimension %s taken as %s from its frequency (%.4f of 1H)",
                         labels[i], guess, ratio)  # fmt: skip
                nuclei[i] = guess
    return nuclei


def _fill_nuclei(axes: tuple[Axis, ...]) -> tuple[Axis, ...]:
    """Nuclei from labels, else from the frequency ratio (`infer_nuclei`)."""
    nuclei = infer_nuclei([ax.label for ax in axes], [ax.sf for ax in axes],
                          [ax.nucleus for ax in axes])  # fmt: skip
    return tuple(replace(ax, nucleus=n) if n != ax.nucleus else ax
                 for ax, n in zip(axes, nuclei, strict=True))  # fmt: skip
