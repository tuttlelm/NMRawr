# SPDX-License-Identifier: GPL-3.0-or-later
"""Figures for peak-list comparison. Every function returns a matplotlib Figure and never calls
``show()``; save with ``fig.savefig(path)`` (the format follows the suffix)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
from matplotlib.figure import Figure

from nmrtools import peaks as pk
from nmrtools._deprecation import renamed_kwargs
from nmrtools.compare import Pairing
from nmrtools.export import ColorScale
from nmrtools.tcoeff import HBOND_THRESHOLD

log = logging.getLogger(__name__)

_RED_WHITE_RED = LinearSegmentedColormap.from_list(
    "red_white_red", [(0.78, 0.20, 0.15), (1, 1, 1), (0.78, 0.20, 0.15)]
)


def _colors(names: Sequence[str], colors: Mapping[str, object] | None) -> dict[str, object]:
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return {s: (colors or {}).get(s, cycle[i % len(cycle)]) for i, s in enumerate(names)}


_AXIS = {"15N": r"$^{15}$N, ppm", "13C": r"$^{13}$C, ppm"}


def _nucleus(table: pd.DataFrame, peaklists: Sequence[str]) -> str | None:
    """The heteronucleus of the plotted lists (15N when not recorded, None if mixed)."""
    nuclei = set(table.loc[table["peaklist"].isin(set(peaklists)), "nucleus_x"].dropna())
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
    """List-by-list heatmap: ``score`` below the diagonal and ``other`` above it.

    Rows are references and columns compared lists, as in the score matrices. With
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
    ax.set_xlabel("compared list")
    ax.set_ylabel("reference")
    ax.set_title(title)
    if other is not None and other_is_count:
        fig.supxlabel(f"above diagonal: {other_label}", fontsize=8)
    return fig


@renamed_kwargs(samples="peaklists")
def plot_overlay(
    table: pd.DataFrame,
    peaklists: Sequence[str] | None = None,
    colors: Mapping[str, object] | None = None,
    labels: bool = False,
) -> Figure:
    """Peak positions of several lists overlaid; with ``labels`` each peak is annotated."""
    table = pk.peaklist_column(table)
    names = pk.peaklists(table) if peaklists is None else list(peaklists)
    cmap = _colors(names, colors)
    fig, ax = plt.subplots(figsize=(8, 6))
    for s in names:
        rows = pk.peaklist_rows(table, s)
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


@renamed_kwargs(sample="peaklist")
def plot_pair(
    table: pd.DataFrame,
    reference: str,
    peaklist: str,
    pairing: Pairing,
    colors: tuple[object, object] = ("tab:red", "tab:blue"),
) -> Figure:
    """Two panels for one pair of lists: lines between peaks with the same label (assigned),
    and lines between CSD partners (paired). Filled markers are connected peaks; open markers
    show every peak."""
    table = pk.peaklist_column(table)
    ref = pk.peaklist_rows(table, reference)
    oth = pk.peaklist_rows(table, peaklist)
    cr, co = colors
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    def _all(ax):
        ax.scatter(ref["ppm_h"], ref["ppm_x"], s=30, facecolors="none", edgecolors=cr)
        ax.scatter(oth["ppm_h"], oth["ppm_x"], s=30, facecolors="none", edgecolors=co)

    ax = axes[0]
    _all(ax)
    a = pk.label_shifts(table, reference)
    b = pk.label_shifts(table, peaklist)
    common = a.index.intersection(b.index)
    for lab in common:
        ax.plot(
            [a.at[lab, "ppm_h"], b.at[lab, "ppm_h"]],
            [a.at[lab, "ppm_x"], b.at[lab, "ppm_x"]],
            "k-",
            lw=0.8,
        )
    ax.scatter(a.loc[common, "ppm_h"], a.loc[common, "ppm_x"], s=30, color=cr, label=reference)
    ax.scatter(b.loc[common, "ppm_h"], b.loc[common, "ppm_x"], s=30, color=co, label=peaklist)
    ax.set_title(f"{reference} vs. {peaklist}\nassigned ({len(common)} labels)", fontsize=10)
    _spectrum_axes(ax, _nucleus(table, [reference, peaklist]))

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
    ax.scatter(xb, yb, s=30, color=co, label=peaklist)
    ax.scatter([], [], s=30, facecolors="none", edgecolors="k", label="unpaired")
    ax.set_title(
        f"{reference} vs. {peaklist}\nunassigned paired (CSD {pairing.mean_distance:.3f})",
        fontsize=10,
    )
    _spectrum_axes(ax, _nucleus(table, [reference, peaklist]))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 0.9), frameon=False)
    fig.tight_layout()
    return fig


def _label_order(labels: pd.DataFrame) -> list[str]:
    labels = labels.dropna(subset=["label"]).drop_duplicates("label")
    labels = labels.sort_values(["resid", "label"], ascending=[True, False])
    return list(labels["label"])


@renamed_kwargs(sample="peaklist")
def plot_residue_bars(
    csp: pd.DataFrame | None = None,
    distances: pd.DataFrame | None = None,
    peaklist: str | None = None,
    pairing: Pairing | None = None,
    missing_value: float = -0.05,
) -> Figure:
    """Per-residue bars: the assigned CSP of ``peaklist`` (from `nmrtools.compare.assigned_csp`) and
    the nearest-peak distance (minCSD, from `nmrtools.compare.peak_distances`) of labelled peaks.

    Labels without a CSP are drawn at ``missing_value``. With ``pairing``, dashed lines mark the
    mean (the CSD score), minimum and maximum paired distance.
    """
    if csp is None and distances is None:
        raise ValueError("give csp, distances or both")
    parts = []
    if csp is not None:
        csp = pk.peaklist_column(csp, "CSP table")
        if peaklist is not None:
            csp = csp[csp["peaklist"] == peaklist]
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
        ax.bar(c["label"].map(pos), y, width=0.8, label=f"CSP {peaklist or ''} vs. {ref}".strip())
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


@renamed_kwargs(sample="peaklist")
def plot_csp_vs_nearest(
    csp: pd.DataFrame,
    distances: pd.DataFrame,
    peaklist: str | None = None,
    csp_cutoff: float = 0.1,
    nearest_cutoff: float = 0.05,
) -> Figure:
    """Assigned CSP against nearest-peak distance (minCSD) for each label.

    Points at or below ``nearest_cutoff`` overlap some peak of the other list, so the
    assignment-free comparison cannot see their change; those with a CSP above ``csp_cutoff``
    are the significant CSPs it misses.
    """
    csp = pk.peaklist_column(csp, "CSP table")
    if peaklist is not None:
        csp = csp[csp["peaklist"] == peaklist]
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
            f"{m['peaklist'].iloc[0]} vs. {m['reference'].iloc[0]}: {int(missed.sum())} missed"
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


# Ordered series colours as the owner uses them in NMRViewJ overlays, blue first (cold) to red
# last (hot): neighbours contrast (lightness alternates), so adjacent spectra stay apart where
# their peaks overlap.
SERIES_COLORS = ("#0032f0", "#1e96ff", "#009694", "#00c43c", "#000000", "#c8c400", "#f5a09a",
                 "#d40000")  # fmt: skip

# The owner's titration colours (high contrast between points), taken in order: black, red,
# green, blue, orange-yellow, cyan from the owner's overlays; purple and magenta next, as the
# owner adds them; the last four are contrasting additions of ours for longer series.
TITRATION_COLORS = ("#000000", "#ff0000", "#00cc33", "#0000ff", "#ffcc00", "#00cccc", "#9933ff",
                    "#ff00ff", "#996633", "#808080", "#006600", "#ff6600")  # fmt: skip

# Named palettes for overlays: "temperature" spreads along its colours (both ends kept, cold
# blue to hot red), "titration" takes its colours in order.
PALETTES = {"temperature": SERIES_COLORS, "titration": TITRATION_COLORS}
_IN_ORDER = {"titration"}


def palette_colors(name: str, n: int) -> list[str]:
    """``n`` colours (hex) from the palette ``name`` in `PALETTES`, for spectra in series
    order. A palette taken in order starts again from its first colour past its end (with a
    warning); the others are spread along, as `series_colors`."""
    try:
        palette = PALETTES[name]
    except KeyError:
        raise ValueError(f"palette {name!r}: one of {sorted(PALETTES)}") from None
    if name in _IN_ORDER:
        if n > len(palette):
            log.warning("palette %s: %d colours for %d spectra; colours repeat", name,
                        len(palette), n)  # fmt: skip
        return [palette[i % len(palette)] for i in range(n)]
    picked = series_colors([str(i) for i in range(n)], palette=palette)
    return [to_hex(c) for c in picked.values()]


@renamed_kwargs(samples="peaklists")
def series_colors(
    peaklists: Sequence[str],
    colors: Mapping[str, object] | None = None,
    palette: Sequence[object] = SERIES_COLORS,
) -> dict[str, object]:
    """A colour per peak list in series order: evenly spaced picks from ``palette`` (both ends
    kept) when it has enough colours, otherwise interpolated along it; ``colors`` overrides
    single lists."""
    peaklists = list(peaklists)
    n, m = len(peaklists), len(palette)
    if n <= m:
        picked = [palette[i] for i in np.round(np.linspace(0, m - 1, n)).astype(int)] if n > 1 \
            else [palette[0]] * n
    else:
        cm = LinearSegmentedColormap.from_list("series", list(palette))
        picked = [cm(t) for t in np.linspace(0, 1, n)]
    return {s: (colors or {}).get(s, c) for s, c in zip(peaklists, picked, strict=True)}


def _full_window(sp) -> tuple[tuple[float, float], tuple[float, float]]:
    """Centre and half width covering the whole of ``sp``."""
    h_ax, x_ax = sp.hsqc_axes()
    (h0, h1), (x0, x1) = (sp.axes[a].ppm(np.array([0, sp.axes[a].size - 1])) for a in (h_ax, x_ax))
    return ((h0 + h1) / 2, (x0 + x1) / 2), (abs(h0 - h1) / 2, abs(x0 - x1) / 2)


def _region(sp, centre: tuple[float, float], half_width: tuple[float, float]):
    """1H ppm, heteronucleus ppm and data (rows: heteronucleus) of one region of ``sp``, with
    the heteronucleus axis (for folding peak positions)."""
    h_ax, x_ax = sp.hsqc_axes()
    ah, axx = sp.axes[h_ax], sp.axes[x_ax]
    data = sp.data if h_ax == 1 else sp.data.T
    (ch, cx), (wh, wx) = centre, half_width
    ih = np.sort(np.clip(np.round(ah.index([ch + wh, ch - wh])).astype(int), 0, ah.size - 1))
    ix = np.sort(np.clip(np.round(axx.index([cx + wx, cx - wx])).astype(int), 0, axx.size - 1))
    block = np.asarray(data[ix[0] : ix[1] + 1, ih[0] : ih[1] + 1], dtype=float)
    return ah.ppm(np.arange(ih[0], ih[1] + 1)), axx.ppm(np.arange(ix[0], ix[1] + 1)), block, axx


def contour_levels(
    sigma: float,
    floor: float = 5.0,
    factor: float = 1.2,
    count: int | None = None,
    levels: Sequence[float] | None = None,
    top: float | None = None,
    max_levels: int = 60,
) -> np.ndarray:
    """Contour levels in data units: ``levels`` x ``sigma`` when given; otherwise from
    ``floor`` x ``sigma`` up by ``factor``, ``count`` levels, or (``count`` None) up to ``top``
    so that strong peaks are drawn solid, at most ``max_levels`` (the step widens when the range
    needs more)."""
    if levels is not None:
        return sigma * np.asarray(levels, dtype=float)
    lo = floor * sigma
    if count is not None:
        return lo * factor ** np.arange(count)
    if top is None or not np.isfinite(top) or top <= lo:
        return np.array([lo])
    n = int(np.log(top / lo) / np.log(factor)) + 1
    if n > max_levels:
        factor, n = (top / lo) ** (1 / (max_levels - 1)), max_levels
    return lo * factor ** np.arange(n)


def _region_contours(ax, hs, xs, block, lv, color, negative: bool, lw: float = 0.5) -> None:
    if block.size and block.shape[0] > 1 and block.shape[1] > 1:
        ax.contour(hs, xs, block, levels=lv, colors=[color], linewidths=lw)
        if negative:
            ax.contour(hs, xs, -block, levels=lv, colors=[color], linewidths=lw * 0.8,
                       linestyles="dashed", alpha=0.5)  # fmt: skip


def _region_finish(fig: Figure, ax, centre, half_width, nucleus: str) -> None:
    (ch, cx), (wh, wx) = centre, half_width
    ax.set_xlim(ch + wh, ch - wh)
    ax.set_ylim(cx + wx, cx - wx)
    fig.supxlabel(r"$^1$H, ppm", fontsize=9)
    fig.supylabel(_AXIS.get(nucleus, "heteronucleus, ppm"), fontsize=9)


def _region_links(links, peaklists, centre, half_width, labels) -> pd.DataFrame:
    """The track peaks to draw: those of ``labels``, or of every labelled track with a peak
    in the region at any of ``peaklists``."""
    if links is None:
        return pd.DataFrame(columns=["peaklist", "label", "ppm_h", "ppm_x", "confidence"])
    links = pk.peaklist_column(links, "links table")
    (ch, cx), (wh, wx) = centre, half_width
    lk = links[links["peaklist"].isin(set(peaklists)) & links["peak"].notna()
               & links["label"].notna()]  # fmt: skip
    if labels is None:
        inside = ((lk["ppm_h"] - ch).abs() <= wh) & ((lk["ppm_x"] - cx).abs() <= wx)
        labels = set(lk.loc[inside, "label"])
    return lk[lk["label"].isin(set(labels))]


def _region_hand(hand, s, axx, centre, half_width, labels):
    """Hand peaks of list ``s`` in the region, or those of ``labels`` when given
    (heteronucleus folded into the window): label, 1H, heteronucleus."""
    if hand is None or s not in hand:
        return []
    (ch, cx), (wh, wx) = centre, half_width
    hd = hand[s]
    hx = axx.fold(hd["ppm_x"].to_numpy(float))[0]
    sel = ((hd["ppm_h"] - ch).abs() <= wh).to_numpy() & (np.abs(hx - cx) <= wx)
    if labels is not None:
        sel = hd["label"].isin(set(labels)).to_numpy()
    return list(zip(hd["label"][sel], hd["ppm_h"][sel], hx[sel], strict=True))


@renamed_kwargs(samples="peaklists")
def plot_track_region(
    spectra: Mapping[str, object],
    peaklists: Sequence[str],
    centre: tuple[float, float],
    half_width: tuple[float, float] = (0.15, 1.2),
    links: pd.DataFrame | None = None,
    labels: Sequence[str] | None = None,
    hand: Mapping[str, pd.DataFrame] | None = None,
    levels: Sequence[float] | None = None,
    floor: float = 5.0,
    factor: float = 1.2,
    count: int | None = None,
    linewidth: float = 0.5,
    ncols: int = 4,
) -> Figure:
    """One region (``centre`` 1H, heteronucleus ppm, ± ``half_width``) of each spectrum in
    ``peaklists``, side by side, for checking tracks by eye (:func:`plot_track_overlay` draws
    them on top of each other). Contours (positive black, negative grey) as in
    :func:`contour_levels`, from each spectrum's noise. ``links`` (a tracking result's links):
    each track's peak at that point, with its label, for the tracks in ``labels`` (default:
    every labelled track with a peak in the region), open where its confidence is below 0.5.
    ``hand``: peak tables per list (assigned lists), drawn as red crosses with their labels.
    Positions are where the peaks appear in each spectrum (heteronucleus shifts folded into its
    window)."""
    from nmrtools.picking import estimate_noise

    peaklists = list(peaklists)
    ncols = max(1, min(ncols, len(peaklists)))
    nrows = -(-len(peaklists) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows), squeeze=False,
                             sharex=True, sharey=True)  # fmt: skip
    lk_all = _region_links(links, peaklists, centre, half_width, labels)
    for n, s in enumerate(peaklists):
        ax = axes[n // ncols][n % ncols]
        hs, xs, block, axx = _region(spectra[s], centre, half_width)
        sigma = estimate_noise(spectra[s]).sigma
        top = float(np.abs(block).max(initial=0))
        lv = contour_levels(sigma, floor, factor, count, levels, top)
        _region_contours(ax, hs, xs, block, lv, "k", False, linewidth)
        _region_contours(ax, hs, xs, -block, lv, "0.6", False, linewidth)
        for row in lk_all[lk_all["peaklist"] == s].itertuples():
            sure = row.confidence >= 0.5
            ax.plot(row.ppm_h, row.ppm_x, "o", ms=5, mfc="tab:blue" if sure else "none",
                    mec="tab:blue")  # fmt: skip
            ax.annotate(row.label, (row.ppm_h, row.ppm_x), xytext=(3, 3),
                        textcoords="offset points", fontsize=6, color="tab:blue")  # fmt: skip
        for lab, h, x in _region_hand(hand, s, axx, centre, half_width, None):
            ax.plot(h, x, "x", ms=5, color="tab:red")
            if isinstance(lab, str):
                ax.annotate(lab, (h, x), xytext=(3, -8), textcoords="offset points",
                            fontsize=6, color="tab:red")  # fmt: skip
        ax.set_title(s, fontsize=8)
        ax.tick_params(labelsize=7)
        _region_finish(fig, ax, centre, half_width, spectra[s].nucleus_x)
    for n in range(len(peaklists), nrows * ncols):
        axes[n // ncols][n % ncols].set_visible(False)
    fig.tight_layout()
    return fig


@renamed_kwargs(samples="peaklists")
def plot_track_overlay(
    spectra: Mapping[str, object],
    peaklists: Sequence[str],
    centre: tuple[float, float] | None = None,
    half_width: tuple[float, float] = (0.15, 1.2),
    links: pd.DataFrame | None = None,
    labels: Sequence[str] | None = None,
    hand: Mapping[str, pd.DataFrame] | None = None,
    levels: Sequence[float] | None = None,
    floor: float = 5.0,
    factor: float = 1.2,
    count: int | None = None,
    linewidth: float = 0.45,
    colors: Mapping[str, object] | None = None,
    palette: Sequence[object] = SERIES_COLORS,
    negative: bool = True,
    first_on_top: bool = False,
    legend: bool = True,
    ax=None,
    figsize: tuple[float, float] = (7.0, 6.0),
) -> Figure:
    """The spectra in ``peaklists`` overlaid, one colour each in series order
    (:func:`series_colors`: ``palette``, or ``colors`` per list), for following peaks through
    the series. One region (``centre`` 1H, heteronucleus ppm, ± ``half_width``) or, with
    ``centre`` None, the whole spectrum. Spectra are drawn in series order, the last on top
    (``first_on_top``: the reverse). Contours as in :func:`contour_levels`: by default tight
    and up to the top of each peak, so peaks are drawn solid; negative ones dashed and faint.
    ``links`` (a tracking result's links): each track as a line through its peaks, with a dot
    per point in that point's colour (open where the confidence is below 0.5) and its label at
    the first point it has, for the tracks in ``labels`` (default: every labelled track with a
    peak in the view). ``hand`` (peak tables per list): the hand list's path for the same
    labels (every hand peak in the view when ``labels`` is not given) as crosses in each point's
    colour on a dashed red line, its label in red at the end. ``ax``: draw into these axes (for
    several regions in one figure); the figure is returned either way."""
    from matplotlib import patheffects

    from nmrtools.picking import estimate_noise

    peaklists = list(peaklists)
    if centre is None:
        centre, half_width = _full_window(spectra[peaklists[0]])
    col = series_colors(peaklists, colors, palette)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    halo = [patheffects.withStroke(linewidth=2.5, foreground="white")]
    axx_of = {}
    for s in peaklists[::-1] if first_on_top else peaklists:
        hs, xs, block, axx_of[s] = _region(spectra[s], centre, half_width)
        sigma = estimate_noise(spectra[s]).sigma
        top = float(np.abs(block).max(initial=0))
        lv = contour_levels(sigma, floor, factor, count, levels, top)
        _region_contours(ax, hs, xs, block, lv, col[s], negative, linewidth)
    order = {s: i for i, s in enumerate(peaklists)}
    lk = _region_links(links, peaklists, centre, half_width, labels)
    lk = lk.assign(_o=lk["peaklist"].map(order)).sort_values("_o")
    for lab, t in lk.groupby("label", sort=False):
        ax.plot(t["ppm_h"], t["ppm_x"], "-", color="0.25", lw=1.0, zorder=3, path_effects=halo)
        for row in t.itertuples():
            sure = row.confidence >= 0.5
            ax.plot(row.ppm_h, row.ppm_x, "o", ms=5, mfc=col[row.peaklist] if sure else "white",
                    mec="0.25" if sure else col[row.peaklist], mew=1.0, zorder=4)  # fmt: skip
        first = t.iloc[0]
        ax.annotate(lab, (first["ppm_h"], first["ppm_x"]), xytext=(4, 4), zorder=5,
                    textcoords="offset points", fontsize=7, color="k",
                    path_effects=halo)  # fmt: skip
    paths: dict[str, list] = {}
    for s in peaklists:
        for lab, h, x in _region_hand(hand, s, axx_of[s], centre, half_width, labels):
            if isinstance(lab, str):
                paths.setdefault(lab, []).append((h, x, col[s]))
    for lab, pts in paths.items():
        h, x = [p[0] for p in pts], [p[1] for p in pts]
        ax.plot(h, x, "--", color="tab:red", lw=0.9, zorder=3, path_effects=halo)
        for hh, xx, c in pts:
            ax.plot(hh, xx, "x", ms=6, mew=1.5, color=c, zorder=4, path_effects=halo)
        ax.annotate(lab, (h[-1], x[-1]), xytext=(4, -10), textcoords="offset points",
                    fontsize=7, color="tab:red", zorder=5, path_effects=halo)  # fmt: skip
    if legend:
        handles = [mpl.lines.Line2D([], [], color=col[s], lw=3, label=s) for s in peaklists]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False,
                  fontsize=7)  # fmt: skip
    (ch, cx), (wh, wx) = centre, half_width
    ax.set_xlim(ch + wh, ch - wh)
    ax.set_ylim(cx + wx, cx - wx)
    ax.tick_params(labelsize=7)
    ax.set_xlabel(r"$^1$H, ppm", fontsize=8)
    ax.set_ylabel(_AXIS.get(spectra[peaklists[0]].nucleus_x, "heteronucleus, ppm"), fontsize=8)
    fig.tight_layout()
    return fig
