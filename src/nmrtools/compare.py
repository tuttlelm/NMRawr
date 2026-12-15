# SPDX-License-Identifier: GPL-3.0-or-later
"""Comparing peak lists: assigned CSP and assignment-free CSD.

All distances use the combined shift ``sqrt(d_h**2 + (d_x / scale)**2)`` in ppm, where the
divisor ``scale`` weights the heteronucleus against the proton. ``scale_x`` chooses it: by default
from the lists' heteronucleus (15N 5, 13C 1), or a number, or a mapping per nucleus (see
`nmrtools.peaks.resolve_scale`). Lists with different heteronuclei are not compared.
Position-based comparisons (CSD, nearest distances) warn when folded peaks may sit at different
places in the lists (`nmrtools.folding.check_windows`).

- **CSP** (chemical shift perturbation) compares peaks with the same label.
- **CSD** (chemical shift distance) needs no assignments: the peaks of two lists are paired
  one-to-one so that the summed distance is smallest (``scipy.optimize.linear_sum_assignment``
  on Euclidean distances), and the score is the mean paired distance.
- **Nearest distance** (minCSD) is the distance from each reference peak to the closest peak in
  the other list, without one-to-one pairing; a small value means the peak overlaps some peak
  there.

Score matrices are DataFrames with one row per reference list and one column per compared
list: ``score.loc[ref, peaklist]``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from nmrtools import peaks as pk
from nmrtools._deprecation import renamed_kwargs, warn_deprecated
from nmrtools.folding import check_windows

log = logging.getLogger(__name__)


def combined_shift(d_h, d_x, scale: float = 5.0):
    """``sqrt(d_h**2 + (d_x / scale)**2)``, elementwise."""
    return np.sqrt(np.square(d_h) + np.square(np.asarray(d_x) / scale))


def _peaklist_names(table: pd.DataFrame, peaklists: Sequence[str] | None) -> list[str]:
    names = pk.peaklists(table) if peaklists is None else list(peaklists)
    known = set(table["peaklist"])
    missing = [s for s in names if s not in known]
    if missing:
        raise KeyError(f"unknown peak lists {missing}; peak lists are {pk.peaklists(table)}")
    return names


# ----------------------------------------------------------------------------------------------
# Assigned CSP


@renamed_kwargs(samples="peaklists")
def assigned_csp(
    table: pd.DataFrame,
    reference: str,
    peaklists: Sequence[str] | None = None,
    scale_x: pk.ScaleX = None,
    duplicates: str = "skip",
    warn: bool = True,
) -> pd.DataFrame:
    """Per-label CSPs of each peak list against a reference.

    Returns a long table with one row per (list, reference label): ``reference``, ``peaklist``,
    ``label``, ``resid``, ``state``, ``atom``, ``nucleus_x``, ``ppm_h_ref``, ``ppm_x_ref``,
    ``ppm_h``, ``ppm_x``, ``d_h``, ``d_x`` and ``csp``. Labels absent from a list have NaN
    shifts and CSP. Rows are sorted by list (in the given order), then residue number, then
    label (descending, so ``HN`` comes before ``HE1``), as in the notebooks. The reference
    itself is left out of ``peaklists``.

    A label used by more than one peak in a list is left out with a warning by default;
    ``duplicates`` (``"skip"`` or ``"error"``) and ``warn`` are passed to
    `nmrtools.peaks.label_shifts`.
    """
    table = pk.peaklist_column(table)
    names = [s for s in _peaklist_names(table, peaklists) if s != reference]
    scale = pk.resolve_scale(table, [reference, *names], scale_x)
    nucleus = pk.peaklist_nucleus(table, reference)
    ref = pk.label_shifts(table, reference, duplicates, warn)
    ref = ref.reset_index().sort_values(["resid", "label"], ascending=[True, False])
    parts = []
    for s in names:
        other = pk.label_shifts(table, s, duplicates, warn)
        part = pd.DataFrame(
            {
                "reference": reference,
                "peaklist": s,
                "label": ref["label"].to_numpy(),
                "resid": ref["resid"].to_numpy(),
                "state": ref["state"].to_numpy(),
                "atom": ref["atom"].to_numpy(),
                "nucleus_x": nucleus,
                "ppm_h_ref": ref["ppm_h"].to_numpy(float),
                "ppm_x_ref": ref["ppm_x"].to_numpy(float),
                "ppm_h": ref["label"].map(other["ppm_h"]).to_numpy(float),
                "ppm_x": ref["label"].map(other["ppm_x"]).to_numpy(float),
            }
        )
        part["d_h"] = part["ppm_h"] - part["ppm_h_ref"]
        part["d_x"] = part["ppm_x"] - part["ppm_x_ref"]
        part["csp"] = combined_shift(part["d_h"], part["d_x"], scale)
        parts.append(part)
    if not parts:
        return pd.DataFrame(
            columns=[
                "reference",
                "peaklist",
                "label",
                "resid",
                "state",
                "atom",
                "nucleus_x",
                "ppm_h_ref",
                "ppm_x_ref",
                "ppm_h",
                "ppm_x",
                "d_h",
                "d_x",
                "csp",
            ]
        )
    out = pd.concat(parts, ignore_index=True)
    out["resid"] = out["resid"].astype("Int64")
    return out


@renamed_kwargs(samples="peaklists")
def csp_matrix(
    table: pd.DataFrame,
    peaklists: Sequence[str] | None = None,
    scale_x: pk.ScaleX = None,
    penalty: float = 0.0,
    duplicates: str = "skip",
) -> pd.DataFrame:
    """Average assigned CSP for every (reference, peak list) pair.

    With ``penalty`` 0 the score is the mean CSP over labels found in both lists. Otherwise each
    label found in only one of the two lists counts as a CSP of ``penalty`` ppm:
    ``(sum of CSPs over shared labels + penalty * unshared) / (shared + unshared)``. NaN when the
    two lists share no labels. The diagonal is 0. Labels on more than one peak in a list are
    handled as ``duplicates`` says (see `assigned_csp`), with one warning per list.
    """
    table = pk.peaklist_column(table)
    names = _peaklist_names(table, peaklists)
    scale = pk.resolve_scale(table, names, scale_x)
    labels = {s: set(pk.label_shifts(table, s, duplicates).index) for s in names}
    score = pd.DataFrame(np.nan, index=pd.Index(names, name="reference"), columns=names)
    for ref in names:
        score.loc[ref, ref] = 0.0
        if not labels[ref]:
            score.loc[ref, :] = np.nan
            continue
        long = assigned_csp(table, ref, names, scale, duplicates, warn=False)
        for s, grp in long.groupby("peaklist", sort=False):
            vals = grp["csp"].dropna()
            if vals.empty:
                continue
            if penalty:
                unshared = len(labels[ref] ^ labels[s])
                score.loc[ref, s] = (vals.sum() + penalty * unshared) / (len(vals) + unshared)
            else:
                score.loc[ref, s] = vals.mean()
    return score


# ----------------------------------------------------------------------------------------------
# Assignment-free CSD


@dataclass
class Pairing:
    """The optimal one-to-one pairing of two peak lists.

    ``pairs`` has one row per pair: ``peak_ref``, ``peak``, ``distance``, sorted by
    ``peak_ref``. ``unpaired_ref`` and ``unpaired`` are the peak numbers left over in the larger
    list. ``n_ref`` and ``n_peaklist`` count the peaks of ``reference`` and ``peaklist``.
    """

    reference: str
    peaklist: str
    pairs: pd.DataFrame
    unpaired_ref: np.ndarray
    unpaired: np.ndarray
    n_ref: int
    n_peaklist: int

    @property
    def sample(self) -> str:
        """Former name of `peaklist`."""
        warn_deprecated("Pairing.sample is now Pairing.peaklist")
        return self.peaklist

    @property
    def n_sample(self) -> int:
        """Former name of `n_peaklist`."""
        warn_deprecated("Pairing.n_sample is now Pairing.n_peaklist")
        return self.n_peaklist

    @property
    def mean_distance(self) -> float:
        return float(self.pairs["distance"].mean()) if len(self.pairs) else np.nan

    def score(self, penalty: float = 0.0) -> float:
        """Mean paired distance; with ``penalty``, unpaired peaks count as ``penalty`` ppm each:
        ``mean * n_min / n_max + penalty * (n_max - n_min) / n_max``."""
        if not penalty:
            return self.mean_distance
        lo, hi = sorted((self.n_ref, self.n_peaklist))
        return self.mean_distance * lo / hi + penalty * (hi - lo) / hi

    def swapped(self) -> Pairing:
        """The same pairing seen from the other list."""
        pairs = self.pairs.rename(columns={"peak_ref": "peak", "peak": "peak_ref"})
        pairs = pairs[["peak_ref", "peak", "distance"]].sort_values("peak_ref", ignore_index=True)
        return Pairing(
            self.peaklist,
            self.reference,
            pairs,
            self.unpaired,
            self.unpaired_ref,
            self.n_peaklist,
            self.n_ref,
        )


@renamed_kwargs(sample="peaklist")
def pair_peaks(
    table: pd.DataFrame, reference: str, peaklist: str, scale_x: pk.ScaleX = None
) -> Pairing:
    """Pair the peaks of two lists one-to-one, minimising the summed combined-shift distance."""
    table = pk.peaklist_column(table)
    scale = pk.resolve_scale(table, [reference, peaklist], scale_x)
    check_windows(table, [reference, peaklist])
    return _pair(table, reference, peaklist, scale)


def _pair(table: pd.DataFrame, reference: str, peaklist: str, scale: float) -> Pairing:
    a, peaks_a = pk.coordinates(table, reference, scale)
    b, peaks_b = pk.coordinates(table, peaklist, scale)
    dist = cdist(a, b, metric="euclidean")
    rows, cols = linear_sum_assignment(dist)
    pairs = pd.DataFrame(
        {"peak_ref": peaks_a[rows], "peak": peaks_b[cols], "distance": dist[rows, cols]}
    ).sort_values("peak_ref", ignore_index=True)
    return Pairing(
        reference=reference,
        peaklist=peaklist,
        pairs=pairs,
        unpaired_ref=np.setdiff1d(peaks_a, peaks_a[rows]),
        unpaired=np.setdiff1d(peaks_b, peaks_b[cols]),
        n_ref=len(peaks_a),
        n_peaklist=len(peaks_b),
    )


@dataclass
class CsdResult:
    """CSD for every pair of peak lists.

    ``score.loc[ref, peaklist]`` is the (penalised) mean paired distance,
    ``missing.loc[ref, peaklist]`` is ``n_ref - n_peaklist`` (peak counts), and
    ``pairings[(ref, peaklist)]`` holds the pairing.
    """

    peaklists: list[str]
    score: pd.DataFrame
    missing: pd.DataFrame
    pairings: dict[tuple[str, str], Pairing]
    scale_x: float  # the divisor used
    penalty: float

    @property
    def samples(self) -> list[str]:
        """Former name of `peaklists`."""
        warn_deprecated("CsdResult.samples is now CsdResult.peaklists")
        return self.peaklists


@renamed_kwargs(samples="peaklists")
def csd_matrix(
    table: pd.DataFrame,
    peaklists: Sequence[str] | None = None,
    scale_x: pk.ScaleX = None,
    penalty: float = 0.0,
) -> CsdResult:
    """CSD scores for every pair of peak lists (all peaks, labelled or not).

    The optimal pairing is the same in both directions, so each pair of lists is solved once.
    """
    table = pk.peaklist_column(table)
    names = _peaklist_names(table, peaklists)
    scale = pk.resolve_scale(table, names, scale_x)
    check_windows(table, names)
    idx = pd.Index(names, name="reference")
    score = pd.DataFrame(np.nan, index=idx, columns=names)
    missing = pd.DataFrame(0, index=idx, columns=names)
    pairings: dict[tuple[str, str], Pairing] = {}
    for i, ref in enumerate(names):
        for s in names[i:]:
            p = _pair(table, ref, s, scale)
            pairings[(ref, s)] = p
            pairings[(s, ref)] = p.swapped()
            score.loc[ref, s] = score.loc[s, ref] = p.score(penalty)
            missing.loc[ref, s] = p.n_ref - p.n_peaklist
            missing.loc[s, ref] = p.n_peaklist - p.n_ref
    return CsdResult(names, score, missing, pairings, scale, penalty)


# ----------------------------------------------------------------------------------------------
# Per-peak distances


@renamed_kwargs(sample="peaklist")
def peak_distances(
    table: pd.DataFrame,
    reference: str,
    peaklist: str,
    scale_x: pk.ScaleX = None,
    pairing: Pairing | None = None,
) -> pd.DataFrame:
    """For each reference peak, its nearest peak in ``peaklist`` and its CSD partner.

    Returns one row per reference peak (in list order): ``peak``, ``label``, ``resid``,
    ``nearest`` (distance to the closest peak of ``peaklist``: minCSD), ``nearest_peak``, ``paired``
    (distance to its partner in the optimal pairing, NaN if unpaired) and ``paired_peak``.
    The pairing is computed when not given.
    """
    table = pk.peaklist_column(table)
    scale = pk.resolve_scale(table, [reference, peaklist], scale_x)
    check_windows(table, [reference, peaklist])
    rows = pk.peaklist_rows(table, reference)
    rows = rows[rows["ppm_h"].notna() & rows["ppm_x"].notna()]
    a, _ = pk.coordinates(table, reference, scale)
    b, peaks_b = pk.coordinates(table, peaklist, scale)
    dist = cdist(a, b, metric="euclidean")
    nearest = dist.argmin(axis=1)
    out = pd.DataFrame(
        {
            "peak": rows["peak"].to_numpy(),
            "label": rows["label"].to_numpy(),
            "resid": rows["resid"].to_numpy(),
            "nearest": dist[np.arange(len(a)), nearest],
            "nearest_peak": peaks_b[nearest],
        }
    )
    if pairing is None:
        pairing = _pair(table, reference, peaklist, scale)
    partner = pairing.pairs.set_index("peak_ref")
    out["paired"] = out["peak"].map(partner["distance"]).astype(float)
    out["paired_peak"] = out["peak"].map(partner["peak"]).astype("Int64")
    out["resid"] = out["resid"].astype("Int64")
    return out
