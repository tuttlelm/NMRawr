# SPDX-License-Identifier: GPL-3.0-or-later
"""Folded (aliased) heteronucleus shifts.

A peak whose true shift lies outside the heteronucleus window of a spectrum appears inside it,
shifted by a whole number of spectral widths: ``observed = true - k * sw``. Narrow 13C windows
are chosen on purpose (methyl spectra), so folded peaks are common there (in the cnAD/ABD1
CHSQC with a 35 ppm window, 162 of 478 picked peaks are folded once or twice, e.g. Lys CE at
42 ppm seen at 7 ppm). Whether a peak is folded cannot be told from one spectrum: the sign of
folded peaks depends on the experiment (constant-time or not) and is not used.

In a peak table (`nmrtools.peaks`): ``sw_x`` and ``top_x`` give the window, ``fold_x`` the
folds when known. Lists that carry assignments give true shifts; lists of bare positions give
positions as seen. Folds are set explicitly: by hand (`set_folds`), from a full-width list of
the same sample (`folds_from_reference`), or, for assigned peaks, from the window
(`fill_folds`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from nmrtools import peaks as pk
from nmrtools._deprecation import renamed_kwargs

log = logging.getLogger(__name__)


def fold_shift(ppm, top: float, sw: float):
    """``(observed, k)``: where a true shift appears in the window ``(top - sw, top]`` and the
    number of spectral widths it was moved by (``ppm = observed + k * sw``)."""
    ppm = np.asarray(ppm, dtype=float)
    k = np.ceil((ppm - top) / sw - 1e-9)
    observed = ppm - k * sw
    if observed.ndim == 0:
        return float(observed), int(k)
    return observed, k.astype(int)


def _is_assigned(table: pd.DataFrame) -> pd.Series:
    return table["resid"].notna()


def true_shift_known(table: pd.DataFrame) -> pd.Series:
    """Rows whose ``ppm_x`` is the true shift: the fold is set, or the peak is assigned."""
    return table["fold_x"].notna() | _is_assigned(table)


def observed_x(table: pd.DataFrame) -> pd.Series:
    """Heteronucleus position of each peak as seen in its spectrum: ``ppm_x - fold_x * sw_x``
    where the fold is set; for assigned peaks of unknown fold, the true shift folded into the
    window when the window is known; otherwise ``ppm_x``."""
    out = table["ppm_x"].astype(float).copy()
    known = table["fold_x"].notna()
    folds = table.loc[known, "fold_x"].astype(float)
    out[known] = table.loc[known, "ppm_x"] - folds * table.loc[known, "sw_x"]
    fold_in = ~known & _is_assigned(table) & table["sw_x"].notna() & table["top_x"].notna()
    if fold_in.any():
        rows = table[fold_in]
        out[fold_in] = fold_shift(rows["ppm_x"].to_numpy(), rows["top_x"].to_numpy(),
                                  rows["sw_x"].to_numpy())[0]  # fmt: skip
    return out


@renamed_kwargs(samples="peaklists")
def fill_folds(table: pd.DataFrame, peaklists: Sequence[str] | None = None) -> pd.DataFrame:
    """Set ``fold_x`` of assigned peaks (true shifts) from their list's window, where known."""
    out = pk.peaklist_column(table).copy()
    rows = out["fold_x"].isna() & _is_assigned(out) & out["sw_x"].notna() & out["top_x"].notna()
    if peaklists is not None:
        rows &= out["peaklist"].isin(peaklists)
    if rows.any():
        k = fold_shift(out.loc[rows, "ppm_x"].to_numpy(), out.loc[rows, "top_x"].to_numpy(),
                       out.loc[rows, "sw_x"].to_numpy())[1]  # fmt: skip
        out.loc[rows, "fold_x"] = k
    return out


@renamed_kwargs(sample="peaklist")
def set_folds(table: pd.DataFrame, peaklist: str, folds: Mapping[int, int] | int) -> pd.DataFrame:
    """Set the folds of unassigned peaks of ``peaklist``: ``ppm_x`` becomes the true shift,
    ``observed + k * sw_x``. ``folds`` maps peak numbers to folds (a fold already set is
    replaced), or is one number for every unassigned peak whose fold is unknown (0 for a
    spectrum whose window holds all peaks). Assigned peaks carry true shifts already (see
    `fill_folds`)."""
    out = pk.peaklist_column(table).copy()
    in_list = out["peaklist"] == peaklist
    if not in_list.any():
        raise KeyError(f"no peak list {peaklist}")
    if not isinstance(folds, Mapping):
        todo = in_list & out["fold_x"].isna() & ~_is_assigned(out)
        folds = {int(p): int(folds) for p in out.loc[todo, "peak"]}
    observed = observed_x(out)
    for peak, k in folds.items():
        rows = in_list & (out["peak"] == peak)
        if not rows.any():
            raise KeyError(f"no peak {peak} in {peaklist}")
        if _is_assigned(out[rows]).any():
            raise ValueError(f"{peaklist} peak {peak} is assigned: its shift is the true shift")
        sw = out.loc[rows, "sw_x"]
        if sw.isna().any():
            raise ValueError(f"{peaklist}: the spectral width (sw_x) is not known")
        out.loc[rows, "ppm_x"] = observed[rows] + int(k) * sw
        out.loc[rows, "fold_x"] = int(k)
    return out


@renamed_kwargs(sample="peaklist")
def folds_from_reference(
    table: pd.DataFrame,
    peaklist: str,
    reference: str,
    tol_h: float = 0.02,
    tol_x: float = 0.3,
    max_fold: int = 2,
) -> dict[int, int]:
    """Folds of the peaks of ``peaklist`` from a list of the same sample recorded with a wider
    window (``reference``, its shifts taken as true).

    A peak gets fold ``k`` when ``reference`` has a peak within ``tol_h`` (1H) and ``tol_x`` of
    ``observed + k * sw_x`` for exactly one ``k`` in ``-max_fold..max_fold``. Peaks that match
    for several ``k`` are logged and left out, as are peaks without a match. Returns
    ``{peak: k}``, to pass to `set_folds`.
    """
    rows = pk.peaklist_rows(table, peaklist)
    ref = pk.peaklist_rows(table, reference)
    if rows["sw_x"].isna().any():
        raise ValueError(f"{peaklist}: the spectral width (sw_x) is not known")
    obs = observed_x(rows).to_numpy()
    ref_h, ref_x = ref["ppm_h"].to_numpy(), ref["ppm_x"].to_numpy()
    out: dict[int, int] = {}
    ambiguous = []
    for (peak, h, sw), o in zip(rows[["peak", "ppm_h", "sw_x"]].itertuples(index=False), obs,
                                strict=True):  # fmt: skip
        near_h = np.abs(ref_h - h) < tol_h
        ks = [k for k in range(-max_fold, max_fold + 1)
              if (near_h & (np.abs(ref_x - (o + k * sw)) < tol_x)).any()]  # fmt: skip
        if len(ks) == 1:
            out[int(peak)] = ks[0]
        elif len(ks) > 1:
            ambiguous.append((int(peak), ks))
    if ambiguous:
        log.warning("%s: %d peaks match %s for more than one fold (left unset): %s",
                    peaklist, len(ambiguous), reference, ambiguous)  # fmt: skip
    log.info("%s: folds from %s for %d of %d peaks (%d folded)", peaklist, reference, len(out),
             len(rows), sum(1 for k in out.values() if k))  # fmt: skip
    return out


@renamed_kwargs(samples="peaklists")
def check_windows(table: pd.DataFrame, peaklists: Sequence[str]) -> list[str]:
    """Warn (and return the messages) when peak lists about to be compared by position may have
    folded peaks at different places: their windows differ, and some peaks have positions of
    unknown fold; or assigned (true) shifts of one list lie outside the window of a list whose
    peaks have unknown folds."""
    messages = []
    windows = {}
    unknown = {}
    for s in peaklists:
        rows = pk.peaklist_rows(table, s)
        w = rows[["sw_x", "top_x"]].dropna().round(4).drop_duplicates()
        if len(w) == 1:
            windows[s] = (float(w["sw_x"].iloc[0]), float(w["top_x"].iloc[0]))
        n = int((~true_shift_known(rows)).sum())
        if n:
            unknown[s] = n
    if unknown and len(set(windows.values())) > 1:
        messages.append(
            f"peak lists {list(peaklists)} have different heteronucleus windows "
            f"({', '.join(f'{s} {w[1] - w[0]:.2f}-{w[1]:.2f} ppm' for s, w in windows.items())}) "
            f"and peaks of unknown fold ({unknown}): folded peaks may be compared at the "
            "wrong shift"
        )
    for s in unknown:
        if s not in windows:
            continue
        sw, top = windows[s]
        for other in peaklists:
            if other == s:
                continue
            rows = pk.peaklist_rows(table, other)
            true = rows[true_shift_known(rows)]["ppm_x"]
            outside = int(((true > top) | (true <= top - sw)).sum())
            if outside:
                messages.append(
                    f"{outside} true shifts of {other} lie outside the window of {s} "
                    f"({top - sw:.2f}-{top:.2f}), whose peaks have unknown folds"
                )
    for m in messages:
        log.warning("%s", m)
    return messages
