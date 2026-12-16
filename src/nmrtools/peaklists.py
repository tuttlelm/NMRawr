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
bounds_<i>     float     width of the peak's box in dimension ``i`` in ppm (``.xpk`` ``.B``;
                         NaN if absent)
intensity      float     peak height (NaN if absent)
volume         float     peak volume (NaN if absent)
status         Int64     NMRViewJ ``stat`` field (NA if absent)
comment        str       comment ("" if absent)
fixed          bool      kept where it is by re-centring (docs/GUI.md, "Fixed peaks"); saved
                         in NEF, not in ``.xpk`` or Sparky
=============  ========  ===============================================================

Dimensions are numbered from 0 in the list's order (for ``.xpk``, the order of its dataset's
dimensions, the direct one first).

Labels are kept per dimension as written, so a label in the heteronucleus column only (which
the peak table, labelled from the proton column, reads as unassigned) is kept and can be shown.

Editing (`PeakList.add`, `delete`, `update`) keeps peak numbers: a peak keeps its number
through every change, and a new one takes the next after the highest in the list. The peak
table is made again from the edited peaks (`to_table`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nmrtools import peaks as pk

log = logging.getLogger(__name__)

__all__ = ["ListDim", "PeakList", "SHARED_COLUMNS"]

SHARED_COLUMNS = {"intensity": float, "volume": float, "status": "Int64", "comment": str,
                  "fixed": bool}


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
            for col, kind in ((f"label_{i}", str), (f"ppm_{i}", float), (f"width_{i}", float),
                              (f"bounds_{i}", float)):
                if col not in df.columns:
                    df[col] = "" if kind is str else np.nan
                if kind is str:
                    df[col] = df[col].fillna("").astype(str)
                else:
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        for col, kind in SHARED_COLUMNS.items():
            if col not in df.columns:
                df[col] = "" if kind is str else False if kind is bool else np.nan
            if kind is str:
                df[col] = df[col].fillna("").astype(str)
            elif kind is bool:
                df[col] = df[col].astype(object).where(df[col].notna(), False).astype(bool)
            elif kind == "Int64":
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        order = ["peak", *(f"{c}_{i}" for i in range(ndim)
                           for c in ("label", "ppm", "width", "bounds")),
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

    def box(self, dim: int) -> np.ndarray:
        """The width of each peak's box in ``dim`` (ppm): its bounds where the list has them,
        else its linewidth (NaN where neither)."""
        b = self.peaks[f"bounds_{dim}"].to_numpy(float)
        return np.where(np.isfinite(b) & (b > 0), b, self.width(dim))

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

    def rows(self, numbers) -> np.ndarray:
        """Row positions of the peaks ``numbers`` (those in the list)."""
        return np.flatnonzero(np.isin(self.peaks["peak"].to_numpy(), list(numbers)))

    # ---------------------------------------------------------------- editing

    def next_number(self) -> int:
        """The number a new peak takes: one after the highest in the list (0 when empty)."""
        numbers = self.peaks["peak"].dropna()
        return int(numbers.max()) + 1 if len(numbers) else 0

    def add(self, peaks: pd.DataFrame | list[dict]) -> list[int]:
        """Add peaks (columns as in `peaks`; ``peak`` is ignored) with new numbers, in order;
        returns their numbers."""
        new = pd.DataFrame(peaks).copy()
        start = self.next_number()
        numbers = list(range(start, start + len(new)))
        new["peak"] = numbers
        if len(new):
            new = self.normalized(new, self.ndim)
            self.peaks = pd.concat([self.peaks, new[self.peaks.columns.intersection(new.columns)]],
                                   ignore_index=True)  # fmt: skip
            self.peaks = self.normalized(self.peaks, self.ndim)
            self.refresh_table()
        return numbers

    def delete(self, numbers) -> int:
        """Remove the peaks ``numbers``; returns how many were removed."""
        rows = self.rows(numbers)
        if len(rows):
            self.peaks = self.peaks.drop(index=self.peaks.index[rows]).reset_index(drop=True)
            self.refresh_table()
        return len(rows)

    def update(self, number: int, **values) -> None:
        """Set columns of peak ``number`` (``ppm_0=8.1``, ``label_1="12.N"``, ``comment=...``)."""
        rows = self.rows([number])
        if not len(rows):
            raise KeyError(f"{self.name}: no peak {number}")
        unknown = set(values) - set(self.peaks.columns)
        if unknown:
            raise KeyError(f"{self.name}: no column {sorted(unknown)}")
        for col, value in values.items():
            self.peaks.loc[self.peaks.index[rows[0]], col] = value
        self.refresh_table()

    def proton_and_x(self) -> tuple[int, int] | None:
        """The dimensions the peak table uses: the first 1H and the first 15N, else the first
        other dimension whose nucleus is known; None without such a pair."""
        nuclei = self.nuclei
        protons = [i for i, n in enumerate(nuclei) if n == "1H"]
        others = [i for i, n in enumerate(nuclei) if n not in (None, "1H")]
        if not protons or not others:
            return None
        x = next((i for i in others if nuclei[i] == "15N"), others[0])
        return protons[0], x

    def to_table(self) -> pd.DataFrame | None:
        """The peak table (`nmrtools.peaks`) of the peaks as they are now, from the dimensions
        `proton_and_x` gives; None without them."""
        pair = self.proton_and_x()
        if pair is None:
            return None
        h, x = pair
        d = self.peaks
        return pk.make_table(pd.DataFrame({
            "peaklist": self.name,
            "peak": d["peak"],
            "ppm_h": d[f"ppm_{h}"],
            "ppm_x": d[f"ppm_{x}"],
            "nucleus_x": pk.normalize_nucleus(self.dims[x].nucleus),
            "sw_x": self.dims[x].sw_ppm,
            "label_h_raw": d[f"label_{h}"],
            "label_x_raw": d[f"label_{x}"],
            "width_h": d[f"width_{h}"],
            "width_x": d[f"width_{x}"],
            "volume": d["volume"],
            "intensity": d["intensity"],
            "status": d["status"],
            "comment": d["comment"],
        }))  # fmt: skip

    def refresh_table(self) -> None:
        """Make the peak table again after the peaks changed."""
        self.table = self.to_table()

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
