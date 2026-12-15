# SPDX-License-Identifier: GPL-3.0-or-later
"""Amide proton temperature coefficients.

For each label, the proton shift is fitted as a straight line against temperature; the slope
in ppb/K is the temperature coefficient. Coefficients more positive than about -4.5 ppb/K
suggest a hydrogen-bonded amide (Cierpicki and Otlewski, J Biomol NMR 21:249, 2001).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd
from scipy.stats import linregress

from nmrtools import peaks as pk

HBOND_THRESHOLD = -4.5  # ppb/K


def temperature_coefficients(
    table: pd.DataFrame,
    temperatures: Mapping[str, float],
    labels: Iterable[str] | None = None,
    min_points: int = 2,
    duplicates: str = "skip",
) -> pd.DataFrame:
    """Fit proton shift against temperature for each label across the peak lists in
    ``temperatures``.

    ``temperatures`` maps peak list name to temperature (K or degC; the slope is per degree
    either way). ``labels`` limits the fit to these labels (for example those of the reference
    list); by default every label in any of the lists is fitted. Labels found in fewer than
    ``min_points`` lists are left out. A label on more than one peak in a list is left out of
    that list's points with a warning (``duplicates``, see `nmrtools.peaks.label_shifts`).

    Returns one row per label: ``label``, ``resid``, ``state``, ``atom``, ``n`` (points),
    ``tcoeff`` (ppb/K), ``tcoeff_se`` (standard error, ppb/K), ``intercept`` (ppm) and ``r2``.
    """
    shifts = []
    for peaklist, temp in temperatures.items():
        s = pk.label_shifts(table, peaklist, duplicates)
        shifts.append(
            pd.DataFrame(
                {
                    "label": s.index,
                    "resid": s["resid"].to_numpy(),
                    "state": s["state"].to_numpy(),
                    "atom": s["atom"].to_numpy(),
                    "t": float(temp),
                    "ppm_h": s["ppm_h"].to_numpy(float),
                }
            )
        )
    data = pd.concat(shifts, ignore_index=True).dropna(subset=["ppm_h"])
    if labels is not None:
        data = data[data["label"].isin(set(labels))]

    rows = []
    for label, grp in data.groupby("label", sort=False):
        if len(grp) < min_points or grp["t"].nunique() < 2:
            continue
        fit = linregress(grp["t"].to_numpy(), grp["ppm_h"].to_numpy())
        rows.append(
            {
                "label": label,
                "resid": grp["resid"].iloc[0],
                "state": grp["state"].iloc[0],
                "atom": grp["atom"].iloc[0],
                "n": len(grp),
                "tcoeff": fit.slope * 1000.0,
                "tcoeff_se": fit.stderr * 1000.0,
                "intercept": fit.intercept,
                "r2": fit.rvalue**2,
            }
        )
    out = pd.DataFrame(
        rows,
        columns=["label", "resid", "state", "atom", "n", "tcoeff", "tcoeff_se", "intercept", "r2"],
    )
    out["resid"] = out["resid"].astype("Int64")
    return out.sort_values(["resid", "label"], na_position="last", ignore_index=True)
