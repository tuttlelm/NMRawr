# SPDX-License-Identifier: GPL-3.0-or-later
"""Figures for peak-list comparison. Every function returns a matplotlib Figure and never calls
``show()``; save with ``fig.savefig(path)`` (the format follows the suffix)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure

from nmrtools import peaks as pk
from nmrtools.compare import Pairing
from nmrtools.export import ColorScale
from nmrtools.tcoeff import HBOND_THRESHOLD

_RED_WHITE_RED = LinearSegmentedColormap.from_list(
    "red_white_red", [(0.78, 0.20, 0.15), (1, 1, 1), (0.78, 0.20, 0.15)]
)


def _colors(names: Sequence[str], colors: Mapping[str, object] | None) -> dict[str, object]:
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return {s: (colors or {}).get(s, cycle[i % len(cycle)]) for i, s in enumerate(names)}


_AXIS = {"15N": r"$^{15}$N, ppm", "13C": r"$^{13}$C, ppm"}


def _nucleus(table: pd.DataFrame, samples: Sequence[str]) -> str | None:
    """The heteronucleus of the plotted samples (15N when not recorded, None if mixed)."""
    nuclei = set(table.loc[table["sample"].isin(set(samples)), "nucleus_x"].dropna())
    return "15N" if not nuclei else (nuclei.pop() if len(nuclei) == 1 else None)


def _spectrum_axes(ax, nucleus: str | None = "15N") -> None:
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel(r"$^1$H, ppm")
    ax.set_ylabel(_AXIS.get(nucleus, "heteronucleus, ppm"))


def plot_score_matrix(
    score: pd.DataFrame,
    other: pd.DataFrame | None = None,
    score_label: str = "Average paired CSD, ppm",
    other_label: str = "Difference in number of peaks (row - column)",
    other_is_count: bool = True,
    title: str = "Similarity of spectra",
) -> Figure:
    """Sample-by-sample heatmap: ``score`` below the diagonal and ``other`` above it.

    Rows are references and columns compared samples, as in the score matrices. With
    ``other_is_count`` the upper triangle is shown as integers on a red-white-red scale (as for
    the peak-count differences of `nmrtools.compare.CsdResult.missing`); otherwise it gets its own
    colour bar (for example CSP scores). Cells without a value are marked "nd".
    """
    names = list(score.index)
    n = len(names)
    s = score.loc[names, names].to_numpy(float)
    lower = np.tril(np.ones((n, n), bool), -1)
    upper = np.triu(np.ones((n, n), bool), 1)

    fig, ax = plt.subplots(figsize=(4.0 + 0.8 * n, 2.5 + 0.8 * n), layout="constrained")
    ax.set_facecolor("0.85")
    smax = np.nanmax(np.where(lower, s, np.nan)) if n > 1 else 1.0
    snorm = Normalize(0, smax if np.isfinite(smax) and smax > 0 else 1.0)
    im = ax.imshow(np.ma.masked_where(~lower | np.isnan(s), s), cmap="coolwarm", norm=snorm)
    fig.colorbar(im, ax=ax, label=score_label, fraction=0.046, pad=0.04)

    o = None
    if other is not None:
        o = other.loc[names, names].to_numpy(float)
        if other_is_count:
            omax = max(1.0, float(np.nanmax(np.abs(np.where(upper, o, np.nan))))) if n > 1 else 1.0
            onorm = Normalize(-omax, omax)
            ax.imshow(np.ma.masked_where(~upper | np.isnan(o), o), cmap=_RED_WHITE_RED, norm=onorm)
        else:
            omax = np.nanmax(np.where(upper, o, np.nan)) if n > 1 else 1.0
            onorm = Normalize(0, omax if np.isfinite(omax) and omax > 0 else 1.0)
            im2 = ax.imshow(
                np.ma.masked_where(~upper | np.isnan(o), o), cmap="coolwarm", norm=onorm
            )
            fig.colorbar(im2, ax=ax, label=other_label, fraction=0.046, pad=0.12)

    for i in range(n):
        for j in range(n):
            if i == j:
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5), 1, 1, fill=False, hatch="xxx", edgecolor="0.5", lw=0
                    )
                )
                continue
            if i > j:
                v, text = s[i, j], f"{s[i, j]:.2f}"
            elif o is not None:
                v = o[i, j]
                text = f"{int(v)}" if other_is_count and np.isfinite(v) else f"{v:.2f}"
            else:
                continue
            ax.text(j, i, text if np.isfinite(v) else "nd", ha="center", va="center", fontsize=9)

    ax.set_xticks(range(n), names, rotation=45, ha="right")
    ax.set_yticks(range(n), names)
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="k", lw=0.5)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("compared sample")
    ax.set_ylabel("reference")
    ax.set_title(title)
    if other is not None and other_is_count:
        fig.supxlabel(f"above diagonal: {other_label}", fontsize=8)
    return fig


def plot_overlay(
    table: pd.DataFrame,
    samples: Sequence[str] | None = None,
    colors: Mapping[str, object] | None = None,
    labels: bool = False,
) -> Figure:
    """Peak positions of several lists overlaid; with ``labels`` each peak is annotated."""
    names = pk.samples(table) if samples is None else list(samples)
    cmap = _colors(names, colors)
    fig, ax = plt.subplots(figsize=(8, 6))
    for s in names:
        rows = pk.sample_rows(table, s)
        ax.scatter(rows["ppm_h"], rows["ppm_x"], s=16, alpha=0.6, color=cmap[s], label=s)
        if labels:
            for x, y, t in zip(rows["ppm_h"], rows["ppm_x"], rows["label"], strict=True):
                if t:
                    ax.annotate(
                        t,
                        (x, y),
                        xytext=(2, 2),
                        textcoords="offset points",
                        fontsize=6,
                        color=cmap[s],
                        alpha=0.7,
                    )
    _spectrum_axes(ax, _nucleus(table, names))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    return fig


def plot_pair(
    table: pd.DataFrame,
    reference: str,
    sample: str,
    pairing: Pairing,
    colors: tuple[object, object] = ("tab:red", "tab:blue"),
) -> Figure:
    """Two panels for one pair of lists: lines between peaks with the same label (assigned),
    and lines between CSD partners (paired). Filled markers are connected peaks; open markers
    show every peak."""
    ref = pk.sample_rows(table, reference)
    oth = pk.sample_rows(table, sample)
    cr, co = colors
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    def _all(ax):
        ax.scatter(ref["ppm_h"], ref["ppm_x"], s=30, facecolors="none", edgecolors=cr)
        ax.scatter(oth["ppm_h"], oth["ppm_x"], s=30, facecolors="none", edgecolors=co)

    ax = axes[0]
    _all(ax)
    a = pk.label_shifts(table, reference)
    b = pk.label_shifts(table, sample)
    common = a.index.intersection(b.index)
    for lab in common:
        ax.plot(
            [a.at[lab, "ppm_h"], b.at[lab, "ppm_h"]],
            [a.at[lab, "ppm_x"], b.at[lab, "ppm_x"]],
            "k-",
            lw=0.8,
        )
    ax.scatter(a.loc[common, "ppm_h"], a.loc[common, "ppm_x"], s=30, color=cr, label=reference)
    ax.scatter(b.loc[common, "ppm_h"], b.loc[common, "ppm_x"], s=30, color=co, label=sample)
    ax.set_title(f"{reference} vs. {sample}\nassigned ({len(common)} labels)", fontsize=10)
    _spectrum_axes(ax, _nucleus(table, [reference, sample]))

    ax = axes[1]
    _all(ax)
    ra = ref.set_index("peak")
    ob = oth.set_index("peak")
    p = pairing.pairs
    xa, ya = ra.loc[p["peak_ref"], "ppm_h"].to_numpy(), ra.loc[p["peak_ref"], "ppm_x"].to_numpy()
    xb, yb = ob.loc[p["peak"], "ppm_h"].to_numpy(), ob.loc[p["peak"], "ppm_x"].to_numpy()
    for i in range(len(p)):
        ax.plot([xa[i], xb[i]], [ya[i], yb[i]], "k-", lw=0.8)
    ax.scatter(xa, ya, s=30, color=cr, label=reference)
    ax.scatter(xb, yb, s=30, color=co, label=sample)
    ax.scatter([], [], s=30, facecolors="none", edgecolors="k", label="unpaired")
    ax.set_title(
        f"{reference} vs. {sample}\nunassigned paired (CSD {pairing.mean_distance:.3f})",
        fontsize=10,
    )
    _spectrum_axes(ax, _nucleus(table, [reference, sample]))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 0.9), frameon=False)
    fig.tight_layout()
    return fig


def _label_order(labels: pd.DataFrame) -> list[str]:
    labels = labels.dropna(subset=["label"]).drop_duplicates("label")
    labels = labels.sort_values(["resid", "label"], ascending=[True, False])
    return list(labels["label"])


def plot_residue_bars(
    csp: pd.DataFrame | None = None,
    distances: pd.DataFrame | None = None,
    sample: str | None = None,
    pairing: Pairing | None = None,
    missing_value: float = -0.05,
) -> Figure:
    """Per-residue bars: the assigned CSP of ``sample`` (from `nmrtools.compare.assigned_csp`) and
    the nearest-peak distance (minCSD, from `nmrtools.compare.peak_distances`) of labelled peaks.

    Labels without a CSP are drawn at ``missing_value``. With ``pairing``, dashed lines mark the
    mean (the CSD score), minimum and maximum paired distance.
    """
    if csp is None and distances is None:
        raise ValueError("give csp, distances or both")
    parts = []
    if csp is not None:
        if sample is not None:
            csp = csp[csp["sample"] == sample]
        parts.append(csp[["label", "resid"]])
    if distances is not None:
        parts.append(distances[["label", "resid"]])
    order = _label_order(pd.concat(parts))
    pos = {lab: i for i, lab in enumerate(order)}

    fig, ax = plt.subplots(figsize=(max(8, 0.14 * len(order) + 2), 4))
    if csp is not None:
        c = csp.dropna(subset=["label"]).drop_duplicates("label")
        y = c["csp"].fillna(missing_value)
        ref = c["reference"].iloc[0] if len(c) else ""
        ax.bar(c["label"].map(pos), y, width=0.8, label=f"CSP {sample or ''} vs. {ref}".strip())
    if distances is not None:
        d = distances.dropna(subset=["label"]).drop_duplicates("label")
        ax.bar(
            d["label"].map(pos),
            d["nearest"],
            width=0.8,
            color="red",
            alpha=0.5,
            label="min CSD per residue",
        )
    if pairing is not None and len(pairing.pairs):
        dist = pairing.pairs["distance"]
        ax.axhline(dist.mean(), ls="--", color="#FF000080", label="CSD score", zorder=0)
        for v in (dist.min(), dist.max()):
            ax.axhline(v, ls="--", color="#80808080", zorder=0)
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=7)
    ax.set_xlim(-1, len(order))
    ax.set_ylabel(r"$\Delta\delta_{HN,avg}$, ppm")
    ax.set_xlabel("residue")
    ax.legend(framealpha=1.0)
    fig.tight_layout()
    return fig


def plot_csp_vs_nearest(
    csp: pd.DataFrame,
    distances: pd.DataFrame,
    sample: str | None = None,
    csp_cutoff: float = 0.1,
    nearest_cutoff: float = 0.05,
) -> Figure:
    """Assigned CSP against nearest-peak distance (minCSD) for each label.

    Points at or below ``nearest_cutoff`` overlap some peak of the other list, so the
    assignment-free comparison cannot see their change; those with a CSP above ``csp_cutoff``
    are the significant CSPs it misses.
    """
    if sample is not None:
        csp = csp[csp["sample"] == sample]
    m = (
        csp.dropna(subset=["label"])
        .merge(distances.dropna(subset=["label"])[["label", "nearest"]], on="label")
        .dropna(subset=["csp", "nearest"])
    )
    hidden = m["nearest"] <= nearest_cutoff
    missed = hidden & (m["csp"] > csp_cutoff)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(
        m.loc[~hidden, "csp"], m.loc[~hidden, "nearest"], s=18, color="tab:blue", label="separated"
    )
    ax.scatter(
        m.loc[hidden & ~missed, "csp"],
        m.loc[hidden & ~missed, "nearest"],
        s=18,
        color="tab:purple",
        label=f"overlapping, CSP <= {csp_cutoff}",
    )
    ax.scatter(
        m.loc[missed, "csp"],
        m.loc[missed, "nearest"],
        s=18,
        color="tab:red",
        label=f"overlapping, CSP > {csp_cutoff}",
    )
    top = float(m["csp"].max()) if len(m) else 1.0
    ax.plot([0, top], [0, top], color="k", lw=0.8, zorder=0)
    ax.axhline(nearest_cutoff, ls="--", color="grey")
    ax.axvline(csp_cutoff, ls=":", color="grey")
    ax.set_xlabel("assigned CSP, ppm")
    ax.set_ylabel("min CSD, ppm")
    if len(m):
        ax.set_title(
            f"{m['sample'].iloc[0]} vs. {m['reference'].iloc[0]}: {int(missed.sum())} missed"
        )
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_tcoeff(
    tcoeff: pd.DataFrame,
    threshold: float = HBOND_THRESHOLD,
    side_chains: bool = False,
    minor_states: bool = False,
) -> Figure:
    """Temperature coefficients per label with standard errors and the H-bond threshold.

    Backbone amides of the major state are coloured by the threshold (blue above it: probably
    hydrogen-bonded), which was established for backbone amides. ``side_chains`` and
    ``minor_states`` add those labels, hatched and not coloured by the threshold.
    """
    backbone = (tcoeff["atom"] == "HN") & tcoeff["state"].isna()
    keep = backbone.copy()
    if side_chains:
        keep |= (tcoeff["atom"] != "HN") & tcoeff["state"].isna()
    if minor_states:
        keep |= tcoeff["state"].notna() & ((tcoeff["atom"] == "HN") | side_chains)
    sel = tcoeff[keep]
    order = _label_order(sel)
    t = sel.set_index("label").loc[order]
    is_bb = (t["atom"] == "HN") & t["state"].isna()
    above = t["tcoeff"] > threshold
    colors = np.where(~is_bb, "white", np.where(above, "tab:blue", "tab:gray"))
    fig, ax = plt.subplots(figsize=(max(8, 0.14 * len(order) + 2), 4))
    x = np.arange(len(order))
    bars = ax.bar(x, t["tcoeff"], yerr=t["tcoeff_se"], width=0.8, color=colors,
                  edgecolor=np.where(is_bb, "none", "0.3"), error_kw={"lw": 0.6})  # fmt: skip
    for bar, bb in zip(bars, is_bb, strict=True):
        if not bb:
            bar.set_hatch("///")
    ax.axhline(threshold, ls="--", color="k", lw=0.8, label=f"{threshold} ppb/K (backbone)")
    if (~is_bb).any():
        ax.bar(
            [], [], color="white", edgecolor="0.3", hatch="///", label="side chain / minor state"
        )
    ax.set_xticks(x, order, rotation=90, fontsize=7)
    ax.set_xlim(-1, len(order))
    ax.set_ylabel(r"$T_{coeff}$, ppb/K")
    ax.set_xlabel("residue")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_colorbar(scale: ColorScale, label: str = "", horizontal: bool = True) -> Figure:
    """A colour bar for a `nmrtools.export.ColorScale`, for example the one returned by
    `nmrtools.export.write_pymol_script`, to go with a structure figure."""
    size = (4, 0.9) if horizontal else (1.2, 4)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    mappable = ScalarMappable(norm=scale.norm(), cmap=mpl.colormaps[scale.cmap])
    fig.colorbar(
        mappable,
        cax=ax,
        orientation="horizontal" if horizontal else "vertical",
        label=label,
        extend="both",
    )
    return fig
