# SPDX-License-Identifier: GPL-3.0-or-later
"""Peak lists with every dimension kept (docs/GUI.md, "Library work the GUI needs", item 11).

The peak table (`nmrtools.peaks`) holds two dimensions, a proton and a heteronucleus, which is
what the comparisons and the tracker work on. Showing a list over a 3D spectrum, or a list of a
3D spectrum, needs all of its dimensions, so a `PeakList` keeps them: per dimension its name as
the list gives it, its nucleus and spectrometer frequency, and per peak a label, shift and width
in each. The peak table of the list rides along (``table``) where the list has a proton and a
heteronucleus dimension.

``peaks`` has one row per peak, in the list's order:

=============  ========  ===============================================================
column         dtype     meaning
=============  ========  ===============================================================
peak           Int64     peak number in the list
label_<i>      str       label in dimension ``i`` as written ("" if none)
ppm_<i>        float     shift in dimension ``i`` as written (folded peaks where seen)
width_<i>      float     linewidth in dimension ``i`` in ppm (NaN if absent)
intensity      float     peak height (NaN if absent)
volume         float     peak volume (NaN if absent)
status         Int64     NMRViewJ ``stat`` field (NA if absent)
comment        str       comment ("" if absent)
=============  ========  ===============================================================

Dimensions are numbered from 0 in the list's order (for ``.xpk``, the order of its dataset's
dimensions, the direct one first).

Labels are kept per dimension as written, so a label in the heteronucleus column only (which
the peak table, labelled from the proton column, reads as unassigned) is kept and can be shown.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nmrtools import peaks as pk

log = logging.getLogger(__name__)

__all__ = ["ListDim", "PeakList", "SHARED_COLUMNS"]

SHARED_COLUMNS = {"intensity": float, "volume": float, "status": "Int64", "comment": str}


@dataclass(frozen=True)
class ListDim:
    """One dimension of a peak list: its name as the list gives it (``HN``, ``13C``, ``w1``),
    its nucleus (``1H``, ``13C``, ``15N``... or None when it cannot be told), and the
    spectrometer frequency (MHz) and spectral width (Hz) where the list records them."""

    name: str
    nucleus: str | None
    sf: float = float("nan")
    sw: float = float("nan")

    @property
    def sw_ppm(self) -> float:
        return self.sw / self.sf if self.sf and np.isfinite(self.sf) else float("nan")


@dataclass(eq=False)
class PeakList:
    """A peak list with every dimension: ``dims``, ``peaks`` (see the module notes), the file
    it came from, its peak table (None when it has no proton and heteronucleus dimension, as a
    1H-1H list), and ``source``: what the reader kept of the file as read (for ``.xpk``, its
    `nmrtools.io.xpk.XpkFile` header and raw fields), for writing it back."""

    name: str
    dims: tuple[ListDim, ...]
    peaks: pd.DataFrame
    path: str = ""
    table: pd.DataFrame | None = None
    source: object = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.dims = tuple(self.dims)
        self.peaks = self.normalized(self.peaks, len(self.dims))

    @staticmethod
    def normalized(peaks: pd.DataFrame, ndim: int) -> pd.DataFrame:
        """``peaks`` with every column present and of its type."""
        df = peaks.copy().reset_index(drop=True)
        n = len(df)
        if "peak" not in df.columns:
            df["peak"] = range(n)
        df["peak"] = pd.to_numeric(df["peak"], errors="coerce").astype("Int64")
        for i in range(ndim):
            for col, kind in ((f"label_{i}", str), (f"ppm_{i}", float), (f"width_{i}", float)):
                if col not in df.columns:
                    df[col] = "" if kind is str else np.nan
                if kind is str:
                    df[col] = df[col].fillna("").astype(str)
                else:
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        for col, kind in SHARED_COLUMNS.items():
            if col not in df.columns:
                df[col] = "" if kind is str else np.nan
            if kind is str:
                df[col] = df[col].fillna("").astype(str)
            elif kind == "Int64":
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        order = ["peak", *(f"{c}_{i}" for i in range(ndim) for c in ("label", "ppm", "width")),
                 *SHARED_COLUMNS]  # fmt: skip
        return df[order + [c for c in df.columns if c not in order]]

    @property
    def ndim(self) -> int:
        return len(self.dims)

    @property
    def nuclei(self) -> tuple[str | None, ...]:
        return tuple(d.nucleus for d in self.dims)

    def ppm(self, dim: int) -> np.ndarray:
        return self.peaks[f"ppm_{dim}"].to_numpy(float)

    def width(self, dim: int) -> np.ndarray:
        return self.peaks[f"width_{dim}"].to_numpy(float)

    def labels(self, dim: int) -> pd.Series:
        return self.peaks[f"label_{dim}"]

    def label(self) -> pd.Series:
        """One label per peak for showing it: that of the first proton dimension that has one,
        else of the first dimension that has one ("" when none has)."""
        order = [i for i, n in enumerate(self.nuclei) if n == "1H"]
        order += [i for i in range(self.ndim) if i not in order]
        out = pd.Series("", index=self.peaks.index, dtype=object)
        for i in reversed(order):
            lab = self.labels(i)
            out = out.where(lab == "", lab)
        return out.astype(str)

    def describe(self) -> str:
        names = " x ".join(d.nucleus or d.name for d in self.dims)
        return f"{names}, {len(self.peaks)} peaks"

    @classmethod
    def from_table(cls, table: pd.DataFrame, name: str | None = None,
                   path: str = "") -> PeakList:  # fmt: skip
        """A two-dimensional list (1H, then the heteronucleus) from a peak table of one list,
        with the raw labels of each column (the normalised label where the proton one is
        empty)."""
        table = pk.peaklist_column(table)
        if table["peaklist"].nunique() > 1:
            raise ValueError("from_table takes one peak list; select its rows first")
        if name is None:
            name = str(table["peaklist"].iloc[0]) if len(table) else ""
        nucleus_x = table["nucleus_x"].dropna().iloc[0] if table["nucleus_x"].notna().any() \
            else None  # fmt: skip

        def raw(col: str, fallback: str | None = None) -> pd.Series:
            if col not in table:
                return pd.Series("", index=table.index)
            s = table[col].fillna("").astype(str)
            if fallback is not None:
                s = s.where(s != "", table[fallback].fillna("").astype(str))
            return s

        peaks = pd.DataFrame({
            "peak": table["peak"],
            "label_0": raw("label_h_raw", "label"),
            "ppm_0": table["ppm_h"],
            "width_0": table["width_h"],
            "label_1": raw("label_x_raw"),
            "ppm_1": table["ppm_x"],
            "width_1": table["width_x"],
            **{c: table[c] for c in SHARED_COLUMNS if c in table},
        })  # fmt: skip
        dims = (ListDim("1H", "1H"), ListDim(nucleus_x or "X", nucleus_x))
        return cls(name, dims, peaks, path, table)
