# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks of peak lists.

`check_duplicate_labels` finds labels used by more than one peak in the same list. (Overlapped
residues, which are different labels on peaks at the same position, are not duplicates.)
Probable causes are reported, using the same residue in the other lists of the table where
available:

- ``identical``: the peaks have the same position: the label was entered twice.
- ``trp_indole``: one peak lies nearer the residue's ``HE1`` (indole) in the other lists and
  another nearer its ``HN``: a tryptophan indole labelled as the backbone amide (or the
  reverse). Positions in other lists are used rather than a fixed indole region, since indole
  shifts vary widely (FimH W146 HE1 is near 7.1 ppm).
- ``doubling``: the peaks lie within ``doubling_max`` of each other (combined shift): possibly
  one residue in two conformations.
- ``unexplained``: none of these; the note says which peak, if any, matches the label's
  position in the other lists.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd

from nmrtools import peaks as pk
from nmrtools._deprecation import renamed_kwargs
from nmrtools.compare import combined_shift

log = logging.getLogger(__name__)


def _consensus(table: pd.DataFrame, label: str, exclude: str) -> tuple[float, float] | None:
    """Median position of ``label`` in the peak lists other than ``exclude`` that have the same
    heteronucleus."""
    nucleus = pk.peaklist_nucleus(table, exclude)
    rows = table[(table["label"] == label) & (table["peaklist"] != exclude)]
    if nucleus is not None:
        rows = rows[rows["nucleus_x"].isna() | (rows["nucleus_x"] == nucleus)]
    if rows.empty:
        return None
    return float(rows["ppm_h"].median()), float(rows["ppm_x"].median())


def _distance(row: pd.Series, pos: tuple[float, float] | None, scale: float) -> float:
    if pos is None:
        return np.nan
    return float(combined_shift(row["ppm_h"] - pos[0], row["ppm_x"] - pos[1], scale))


@renamed_kwargs(samples="peaklists")
def check_duplicate_labels(
    table: pd.DataFrame,
    peaklists: Iterable[str] | None = None,
    scale_x: pk.ScaleX = None,
    doubling_max: float = 0.15,
) -> pd.DataFrame:
    """Labels used by more than one peak within a list, with a probable cause for each.

    Returns one row per duplicated label: ``peaklist``, ``label``, ``peaks`` (peak numbers),
    ``separation`` (largest combined-shift distance between its peaks), ``cause``
    (``identical``, ``trp_indole``, ``doubling`` or ``unexplained``) and ``note``.
    """
    table = pk.peaklist_column(table)
    names = pk.peaklists(table) if peaklists is None else list(peaklists)
    lab = table[table["label"].notna() & table["peaklist"].isin(set(names))]
    dup = lab[lab.duplicated(["peaklist", "label"], keep=False)]
    out = []
    for (peaklist, label), grp in dup.groupby(["peaklist", "label"], sort=False):
        scale = pk.resolve_scale(table, [peaklist], scale_x)
        h = grp["ppm_h"].to_numpy(float)
        x = grp["ppm_x"].to_numpy(float)
        sep = float(np.max(combined_shift(h[:, None] - h[None, :], x[:, None] - x[None, :], scale)))
        resid, atom = grp["resid"].iloc[0], grp["atom"].iloc[0]
        resname, state = grp["resname"].iloc[0], grp["state"].iloc[0]
        same = _consensus(table, label, peaklist)
        d_same = [_distance(r, same, scale) for _, r in grp.iterrows()]
        peaks = grp["peak"].tolist()
        cause, note = "unexplained", ""

        if sep == 0:
            cause, note = "identical", "same position: label entered twice"
        elif atom in ("HN", "HE1") and resname in (None, "W"):
            other_atom = "HE1" if atom == "HN" else "HN"
            other_label = pk.format_label(resid, other_atom, state)
            other = _consensus(table, other_label, peaklist)
            if other is not None and same is not None:
                d_other = [_distance(r, other, scale) for _, r in grp.iterrows()]
                nearer_other = [p for p, a, b in zip(peaks, d_same, d_other, strict=True) if b < a]
                nearer_same = [p for p, a, b in zip(peaks, d_same, d_other, strict=True) if a <= b]
                if nearer_other and nearer_same:
                    cause = "trp_indole"
                    note = (
                        f"peak {', '.join(map(str, nearer_other))} matches {other_label} "
                        f"in other lists; peak {', '.join(map(str, nearer_same))} matches {label}"
                    )
        if cause == "unexplained" and sep <= doubling_max:
            cause, note = "doubling", f"peaks {sep:.3f} ppm apart: two conformations?"
        if cause == "unexplained" and same is not None:
            best = int(np.nanargmin(d_same))
            note = (
                f"position of {label} in other lists: nearest is peak {peaks[best]} "
                f"({d_same[best]:.3f} ppm); others "
                + ", ".join(
                    f"{p} ({d:.3f})"
                    for i, (p, d) in enumerate(zip(peaks, d_same, strict=True))
                    if i != best
                )
            )
        elif cause == "unexplained":
            note = f"peaks {sep:.3f} ppm apart; label not found in other lists"
        out.append(
            {"peaklist": peaklist, "label": label, "peaks": peaks, "separation": sep,
             "cause": cause, "note": note}
        )  # fmt: skip
    return pd.DataFrame(out, columns=["peaklist", "label", "peaks", "separation", "cause", "note"])


def report_duplicate_labels(table: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Run `check_duplicate_labels` and log one warning per list that has duplicates."""
    found = check_duplicate_labels(table, **kwargs)
    for peaklist, grp in found.groupby("peaklist", sort=False):
        log.warning(
            "%s: %d labels on more than one peak (left out of CSPs and fits by default): %s",
            peaklist,
            len(grp),
            "; ".join(f"{r.label} peaks {r.peaks}: {r.cause}" for r in grp.itertuples()),
        )
    return found
