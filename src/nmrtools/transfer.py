# SPDX-License-Identifier: GPL-3.0-or-later
"""Assignment transfer: labels from an assigned list carried to the peaks of another spectrum
(a related construct, a mutant, a homolog, other conditions).

Each assigned source peak gives its residue an expected position in the target. The target's
peaks are then assigned to residues all at once (the tracker's cost: a heavy-tailed distance
cost, a residue may get no peak, residues whose expected positions are within ``resolution`` of
one peak may share it). A transfer's confidence is how much worse the best assignment gets
without it (the probability ``1 / (1 + exp(-delta))``): a residue with a near alternative, or one
competing with another residue for its peak, is in doubt. A referencing offset between the two
datasets is estimated from the confident transfers and the assignment repeated.

Where the two are numbered differently, ``mapping`` renumbers the source first (residue numbers,
e.g. from a sequence alignment). Whether shifts carry over is a property of the system: residues
whose environment differs (substitutions, deletions nearby, other domains) need a larger
``spread`` or no transfer, and the confidence only says the transfer is unambiguous given the
spreads.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nmrtools import peaks as pk
from nmrtools._deprecation import warn_deprecated
from nmrtools.folding import fold_shift, true_shift_known
from nmrtools.sites import map_residues, mapping_sites, site_factors
from nmrtools.tracking import _FORBID, _assignment_costs, _solve

log = logging.getLogger(__name__)


@dataclass
class TransferResult:
    """Transferred assignments.

    - ``assignments``: one row per source label: ``label``, ``resid``, the source's raw labels
      (``label_h_raw``, ``label_x_raw``, renumbered), ``peak`` (target peak
      number, NA for none), ``ppm_h``, ``ppm_x`` (of the target peak), ``expected_h``,
      ``expected_x`` (the source position plus ``offset``), ``distance`` (combined ppm),
      ``spread``, ``confidence``, ``near_site`` (within ``site_width`` of a sequence difference),
      ``shared_with`` (other labels on the same peak, comma-separated, empty if none).
    - ``offset``: (1H, X) added to the source positions (the referencing difference found).
    - ``scale_x``: the divisor for X in combined shifts.
    """

    assignments: pd.DataFrame
    offset: tuple[float, float]
    scale_x: float
    target_peaklist: str

    @property
    def target_sample(self) -> str:
        """Former name of `target_peaklist`."""
        warn_deprecated("TransferResult.target_sample is now TransferResult.target_peaklist")
        return self.target_peaklist

    def peak_table(self, target: pd.DataFrame, min_confidence: float = 0.9) -> pd.DataFrame:
        """The target peaks with the confident transfers as their labels (others unlabelled;
        existing labels are replaced). A peak shared by several residues is listed once per
        residue, the extra rows numbered after the target's peaks with a comment naming the peak
        they share."""
        rows = pk.peaklist_rows(target, self.target_peaklist).copy()
        rows["label_h_raw"] = ""
        rows["label_x_raw"] = ""
        rows["resname"] = None
        sure = self.assignments[self.assignments["peak"].notna()
                                & (self.assignments["confidence"] >= min_confidence)]  # fmt: skip
        by_peak = rows.reset_index(drop=True).set_index("peak", drop=False)
        extra = []
        next_peak = int(rows["peak"].max()) + 1 if len(rows) else 1
        taken: set[int] = set()
        for a in sure.itertuples(index=False):
            p = int(a.peak)
            h_raw, x_raw = a.label_h_raw, a.label_x_raw
            if p not in taken:
                by_peak.loc[p, "label_h_raw"] = h_raw
                by_peak.loc[p, "label_x_raw"] = x_raw
                taken.add(p)
            else:
                row = by_peak.loc[p].copy()
                row["peak"] = next_peak
                row["label_h_raw"], row["label_x_raw"] = h_raw, x_raw
                row["comment"] = f"shares peak {p}"
                extra.append(row)
                next_peak += 1
        out = pd.concat([by_peak.reset_index(drop=True), pd.DataFrame(extra)], ignore_index=True)
        drop = ["label", "resid", "state", "atom"]
        return pk.make_table(out.drop(columns=[c for c in drop if c in out.columns]))


def transfer_assignments(
    source: pd.DataFrame,
    target: pd.DataFrame,
    mapping: Mapping[int, int] | Callable[[int], int] | None = None,
    spread: float | str | Mapping[str, float] = "auto",
    scale_x: pk.ScaleX = None,
    gap: float = 15.0,
    resolution: float = 0.02,
    max_cluster: int = 2,
    share_cost: float = 1.0,
    fit_offset: bool = True,
    min_spread: float = 0.005,
    spread_scale: Mapping[str, float] | None = None,
    sites: Iterable[float] = (),
    site_width: float = 4,
    site_factor: float = 4.0,
    site_confidence: float = 0.5,
) -> TransferResult:
    """Transfer the labels of ``source`` (assigned peaks of one list) to the peaks of
    ``target`` (one peak list: picked peaks or a list).

    - ``mapping``: residue numbers of the source to those of the target (a dict or a function,
      as for `peaks.renumber`); residues it leaves out or maps to None are not transferred.
    - ``spread``: how far (combined ppm) a residue may sit from its expected position: one
      value, one per target label (e.g. tighter for identical residues of a homolog, looser
      next to a deletion; labels left out get no transfer), or ``"auto"``: estimated, like the
      offset, from the confident unshared transfers (median distance / 1.177, the median of a
      2D Gaussian's radius; at least ``min_spread``), starting from 0.03.
    - ``spread_scale``: factors per target label on top of ``spread`` (also with ``"auto"``),
      for residues known to differ otherwise (e.g. near a site through space in a folded
      protein).
    - ``sites``: where the target's sequence differs from the source's, in the target's
      numbering (`nmrtools.sites`): mutations, and construct ends the target continues past
      (100.5 for nAD 1-100 carried into 1-134). Junctions implied by ``mapping`` (deletions,
      insertions) are added. Residues within ``site_width`` of a site get ``site_factor``
      times the spread (and do not count when the spread is estimated), and their confidence
      is at most ``site_confidence``: where a residue's surroundings changed, a peak near its
      old position may be another's (cnAD 99, 0.07 ppm from nAD 99, would otherwise go to an
      unassigned peak 0.007 ppm from the expected position, with confidence 1), so these
      transfers are proposals to check.
    - ``resolution``, ``max_cluster``, ``share_cost``, ``gap``: as in `tracking.track_series`.
    - ``fit_offset``: estimate a referencing offset between the datasets from the confident,
      unshared transfers (median), and assign again with it.
    """
    target = pk.peaklist_column(target, "target")
    peaklists = pk.peaklists(target)
    if len(peaklists) != 1:
        raise ValueError(f"the target must be one peak list, not {len(peaklists)}")
    tlist = peaklists[0]
    src = source[source["label"].notna() & source["ppm_h"].notna() & source["ppm_x"].notna()]
    sites = list(sites) + mapping_sites(mapping, src["resid"].dropna().astype(int))
    src = map_residues(src, mapping)
    dup = src["label"].duplicated(keep=False)
    if dup.any():
        log.warning("source labels on more than one peak are left out: %s",
                    ", ".join(sorted(set(src.loc[dup, "label"])))[:200])  # fmt: skip
        src = src[~dup]
    src = src.reset_index(drop=True)
    tgt = target[target["ppm_h"].notna() & target["ppm_x"].notna()].reset_index(drop=True)
    scale = pk.resolve_scale(tgt, [tlist], scale_x)

    # expected positions, folded into the target's window when its positions are as seen
    ex_h = src["ppm_h"].to_numpy(float)
    ex_x = src["ppm_x"].to_numpy(float)
    window = tgt[["sw_x", "top_x"]].dropna()
    if len(window) and not true_shift_known(tgt).any():
        ex_x = fold_shift(ex_x, float(window["top_x"].iloc[0]), float(window["sw_x"].iloc[0]))[0]
    auto = isinstance(spread, str)
    if auto and spread != "auto":
        raise ValueError("spread must be a number, a mapping of labels, or 'auto'")
    if isinstance(spread, Mapping):
        sp = np.array([float(spread.get(lab, np.nan)) for lab in src["label"]])
    else:
        sp = np.full(len(src), 0.03 if auto else float(spread))
    near = site_factors(src["resid"].dropna().astype(int), sites, site_width, site_factor)
    factor = np.array([float((spread_scale or {}).get(lab, 1.0)) * near.get(int(r), 1.0)
                       if pd.notna(r) else 1.0
                       for lab, r in zip(src["label"], src["resid"], strict=True)])  # fmt: skip
    if sites:
        log.info("sites %s: %d residues within %g get %g x the spread",
                 ", ".join(f"{x:g}" for x in sorted(sites)), int(sum(f > 1 for f in near.values())),
                 site_width, site_factor)  # fmt: skip
    pts = np.c_[tgt["ppm_h"].to_numpy(float), tgt["ppm_x"].to_numpy(float) / scale]
    m = len(pts)

    offset = np.zeros(2)
    for _ in range(6):
        expected = np.c_[ex_h, ex_x / scale] + offset
        cost, rows, _chi, _shift = _assignment_costs(expected, sp * factor, pts, gap, resolution,
                                                     max_cluster, share_cost)  # fmt: skip
        choice, total = _solve(cost, m)
        conf = _min_marginals(cost, choice, total, m)
        if not (fit_offset or auto):
            break
        peak_of = np.full(len(src), -1)
        peak_of[rows] = choice
        counts = np.bincount(peak_of[peak_of >= 0], minlength=m)
        ok = np.zeros(len(src), bool)
        ok[rows] = (choice >= 0) & (conf > 0.5)
        ok &= (peak_of >= 0) & (counts[np.maximum(peak_of, 0)] == 1) & (factor == 1.0)
        if ok.sum() < 5:
            break
        diff = pts[peak_of[ok]] - np.c_[ex_h, ex_x / scale][ok]
        new_off = np.median(diff, axis=0) if fit_offset else offset
        new_sp = sp
        if auto:
            dist = np.linalg.norm(diff - new_off, axis=1)
            new_sp = np.full(len(src), max(float(np.median(dist)) / 1.177, min_spread))
        if np.all(np.abs(new_off - offset) < 1e-4) and np.allclose(new_sp, sp, rtol=0.02):
            break
        offset, sp = new_off, new_sp

    peak_of = np.full(len(src), -1)
    peak_of[rows] = choice
    confidence = np.full(len(src), np.nan)
    confidence[rows] = conf
    at_site = np.array([pd.notna(r) and near.get(int(r), 1.0) > 1.0 for r in src["resid"]])
    confidence[at_site] = np.minimum(confidence[at_site], site_confidence)
    expected = np.c_[ex_h, ex_x / scale] + offset
    users: dict[int, list[str]] = {}
    for lab, j in zip(src["label"], peak_of, strict=True):
        if j >= 0:
            users.setdefault(int(j), []).append(lab)
    out = []
    for i, lab in enumerate(src["label"]):
        j = int(peak_of[i])
        row = {"label": lab, "resid": src.at[i, "resid"], "label_h_raw": src.at[i, "label_h_raw"],
               "label_x_raw": src.at[i, "label_x_raw"], "expected_h": expected[i, 0],
               "expected_x": expected[i, 1] * scale, "spread": sp[i] * factor[i],
               "confidence": confidence[i], "near_site": bool(at_site[i])}  # fmt: skip
        if j >= 0:
            t = tgt.iloc[j]
            row.update(peak=int(t["peak"]), ppm_h=float(t["ppm_h"]), ppm_x=float(t["ppm_x"]),
                       distance=float(np.linalg.norm(pts[j] - expected[i])),
                       shared_with=",".join(x for x in users[j] if x != lab))  # fmt: skip
        else:
            row.update(peak=pd.NA, ppm_h=np.nan, ppm_x=np.nan, distance=np.nan, shared_with="")
        out.append(row)
    table = pd.DataFrame(out)
    table["peak"] = table["peak"].astype("Int64")
    table["resid"] = table["resid"].astype("Int64")
    log.info("transferred %d of %d labels to %s (%d with confidence > 0.9); offset %.4f, %.3f; "
             "spread %.4f", int(table["peak"].notna().sum()), len(table), tlist,
             int((table["confidence"] > 0.9).sum()), offset[0], offset[1] * scale,
             float(np.nanmedian(sp)))  # fmt: skip
    return TransferResult(table, (float(offset[0]), float(offset[1] * scale)), scale, tlist)


def _min_marginals(cost: np.ndarray, choice: np.ndarray, total: float, m: int) -> np.ndarray:
    """Per row, the probability of its choice against the best assignment without it:
    ``1 / (1 + exp(-(cost without - cost with)))``."""
    n_rows = cost.shape[0]
    conf = np.full(n_rows, np.nan)
    if cost.shape[1] == 0:
        return conf
    gap_col0 = cost.shape[1] - n_rows
    for ri in range(n_rows):
        c = cost.copy()
        j = choice[ri]
        if j >= 0:
            c[ri, j:gap_col0:m] = _FORBID  # the peak and its shared copies
        else:
            c[ri, gap_col0 + ri] = _FORBID
        _, alt = _solve(c, m)
        conf[ri] = 1.0 / (1.0 + np.exp(-min(alt - total, 700.0)))
    return conf
