# SPDX-License-Identifier: GPL-3.0-or-later
"""Noise estimation and peak picking in processed spectra.

Noise: the spectrum is cut into tiles, the noise of each tile is estimated robustly (median
absolute deviation x 1.4826), and the lower quartile over tiles is taken. Tiles holding peaks,
peak tails or t1 noise have larger values, so the lower part of the distribution is the noise.
On the FimH 15N-HSQCs this agrees within 2% with the standard deviation of an empty strip
(1H 11.0-11.7 ppm), where the MAD of the whole spectrum is 25-35% too high.

Picking: points that are the largest in their neighbourhood and above ``threshold`` x noise.
Positions and heights are refined by a Gaussian through the maximum and its two neighbours
along each axis (`_vertex`); widths are the full widths at half height along each axis, interpolated
linearly between points.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage

from nmrtools import peaks as pk
from nmrtools._deprecation import renamed_kwargs
from nmrtools.spectrum import Spectrum

log = logging.getLogger(__name__)

SIGNS = ("positive", "negative", "both")


@dataclass(frozen=True)
class NoiseEstimate:
    """``sigma``: noise standard deviation; ``offset``: baseline level (median of the quietest
    tiles); ``n_tiles``: tiles used."""

    sigma: float
    offset: float
    n_tiles: int


def _mad(x: np.ndarray) -> tuple[float, float]:
    med = float(np.median(x))
    return 1.4826 * float(np.median(np.abs(x - med))), med


def estimate_noise(
    spectrum: Spectrum | np.ndarray,
    tile: int | tuple[int, ...] | None = None,
    quantile: float = 0.25,
) -> NoiseEstimate:
    """Noise level of a spectrum (or array): the ``quantile`` of tile-wise robust noise.

    ``tile`` gives the tile edge in points (one number for every axis, or one per axis); by
    default each axis is cut into 16 tiles of at least 8 points.
    """
    data = spectrum.data if isinstance(spectrum, Spectrum) else np.asarray(spectrum)
    if tile is None:
        edges = tuple(max(8, n // 16) for n in data.shape)
    elif isinstance(tile, int):
        edges = (tile,) * data.ndim
    else:
        edges = tuple(tile)
    if len(edges) != data.ndim:
        raise ValueError(f"{len(edges)} tile edges for {data.ndim}D data")
    counts = [max(1, n // e) for n, e in zip(data.shape, edges, strict=True)]
    sigmas, offsets = [], []
    for idx in np.ndindex(*counts):
        sl = tuple(slice(i * e, (i + 1) * e) for i, e in zip(idx, edges, strict=True))
        s, m = _mad(data[sl])
        sigmas.append(s)
        offsets.append(m)
    sigmas_a, offsets_a = np.array(sigmas), np.array(offsets)
    sigma = float(np.quantile(sigmas_a, quantile))
    quiet = sigmas_a <= sigma
    offset = float(np.median(offsets_a[quiet])) if quiet.any() else float(np.median(offsets_a))
    return NoiseEstimate(sigma=sigma, offset=offset, n_tiles=len(sigmas))


def _vertex(ym: float, y0: float, yp: float) -> tuple[float, float]:
    """(offset of the maximum from the middle point, height at the maximum) from three points.

    A Gaussian through the points (a parabola through their logarithms) when all are positive,
    else a parabola. For apodized lines (sine-bell squared, as in NMRPipe processing) with 2.5-6
    points per half-height width, the Gaussian height is within 0.5% of the true maximum, where
    a parabola is up to 4% low and the grid value up to 11% low.
    """
    if ym > 0 and y0 > 0 and yp > 0:
        lm, l0, lp = np.log(ym), np.log(y0), np.log(yp)
        den = lm - 2.0 * l0 + lp
        if den < 0:
            delta = float(np.clip(0.5 * (lm - lp) / den, -0.5, 0.5))
            return delta, float(np.exp(l0 - 0.25 * (lm - lp) * delta))
    den = ym - 2.0 * y0 + yp
    if den >= 0:  # not a maximum along this axis
        return 0.0, y0
    delta = float(np.clip(0.5 * (ym - yp) / den, -0.5, 0.5))
    return delta, y0 - 0.25 * (ym - yp) * delta


def _half_width(profile: np.ndarray, centre: int, half: float) -> float:
    """Distance (points) from ``centre`` to where ``profile`` first falls to ``half``, or NaN if
    it rises again (a neighbouring peak) or reaches the edge first."""
    prev = profile[centre]
    k = centre
    while True:
        k_next = k + 1
        if k_next >= len(profile):
            return np.nan
        y = profile[k_next]
        if y <= half:
            return (k - centre) + (prev - half) / (prev - y)
        if y > prev:
            return np.nan
        prev, k = y, k_next


def _width(line: np.ndarray, centre: int, half: float) -> float:
    right = _half_width(line, centre, half)
    left = _half_width(line[::-1], len(line) - 1 - centre, half)
    if np.isnan(right) and np.isnan(left):
        return np.nan
    if np.isnan(right):
        return 2.0 * left
    if np.isnan(left):
        return 2.0 * right
    return left + right


@renamed_kwargs(sample="peaklist")
def pick_peaks(
    spectrum: Spectrum,
    peaklist: str | None = None,
    threshold: float = 10.0,
    noise: NoiseEstimate | float | None = None,
    sign: str = "positive",
    neighbourhood: int | tuple[int, ...] = 3,
    limits: dict[str, tuple[float, float]] | None = None,
    exclude: dict[str, Sequence[tuple[float, float]]] | None = None,
    ridge_snr: float = 5.0,
    ridge_ratio: float = 8.0,
    reject_ridges: bool = False,
) -> pd.DataFrame:
    """Pick peaks in a 2D 1H-X spectrum and return them as a peak table.

    - ``threshold``: in multiples of the noise standard deviation.
    - ``noise``: a `NoiseEstimate`, a standard deviation, or None to estimate it.
    - ``sign``: ``"positive"``, ``"negative"`` or ``"both"``.
    - ``neighbourhood``: points (odd) along each axis within which a peak must be the maximum.
    - ``limits``: shift ranges keyed by nucleus to pick in, e.g. ``{"1H": (6.0, 10.5)}``.
    - ``exclude``: shift ranges keyed by nucleus to leave out, e.g. the water line and its t1
      noise, ``{"1H": [(4.65, 4.85)]}``.

    Positions are as seen in the spectrum (folded peaks are not unfolded); ``sw_x`` and
    ``top_x`` record the heteronucleus window and ``fold_x`` is left unknown
    (`nmrtools.folding`).

    The table has the usual peak-table columns (``intensity`` is the interpolated height, where
    NMRViewJ reports the value at the grid point,
    ``width_h``/``width_x`` full widths at half height in ppm, ``volume`` empty) and ``snr``
    (height / noise). Peaks are numbered from 1 in order of decreasing absolute height.

    Ridges (t1 noise, truncation) are flagged, not dropped: ``snr_column`` is the height over
    the noise of the peak's own 1H column (the X trace at its 1H position: robust standard
    deviation), and ``ridge`` is True where that is below ``ridge_snr`` and a peak at least
    ``ridge_ratio`` times stronger lies on the same 1H line (within half its 1H width); their
    ``comment`` says "possible t1 ridge". ``reject_ridges`` drops them instead. (On the owner's
    spectra this flags 0-51 peaks per spectrum, mostly not in the hand lists: 1 assigned peak
    in each of two cnAD spectra, none elsewhere; peaks in the lists stand 8-80 times above
    their column noise.)
    """
    if sign not in SIGNS:
        raise ValueError(f"sign must be one of {SIGNS}")
    h_ax, x_ax = spectrum.hsqc_axes()
    data = spectrum.data
    if noise is None:
        noise = estimate_noise(spectrum)
    sigma = noise.sigma if isinstance(noise, NoiseEstimate) else float(noise)
    offset = noise.offset if isinstance(noise, NoiseEstimate) else 0.0
    if not sigma > 0:
        raise ValueError(f"noise level {sigma} is not positive")
    size = (neighbourhood,) * data.ndim if isinstance(neighbourhood, int) else neighbourhood
    work = data - offset
    signs = {"positive": (1.0,), "negative": (-1.0,), "both": (1.0, -1.0)}[sign]
    rows = []
    for s in signs:
        d = s * work
        peaks_mask = (d == ndimage.maximum_filter(d, size=size, mode="nearest")) & (
            d > threshold * sigma
        )
        # adjacent maxima of equal height (a plateau) give one peak
        lab, n = ndimage.label(peaks_mask, structure=np.ones((3,) * d.ndim, bool))
        if n == 0:
            continue
        for idx in ndimage.maximum_position(d, lab, np.arange(1, n + 1)):
            rows.append(_refine(d, tuple(int(i) for i in idx), s))
    if not rows:
        return pk.make_table([])
    picked = pd.DataFrame(rows, columns=["i0", "i1", "height"])
    # widths at half height along each axis (on the sign-corrected data)
    widths = {0: [], 1: []}
    for r in picked.itertuples():
        d = np.sign(r.height) * work
        c0, c1 = int(round(r.i0)), int(round(r.i1))
        half = abs(r.height) / 2.0
        widths[0].append(_width(d[:, c1], c0, half))
        widths[1].append(_width(d[c0, :], c1, half))
    ah, ax = spectrum.axes[h_ax], spectrum.axes[x_ax]
    idx_h = picked["i1" if h_ax == 1 else "i0"].to_numpy()
    idx_x = picked["i0" if h_ax == 1 else "i1"].to_numpy()
    w_h = np.array(widths[h_ax]) * ah.ppm_per_point
    w_x = np.array(widths[x_ax]) * ax.ppm_per_point
    table = pd.DataFrame(
        {
            "peaklist": peaklist if peaklist is not None else spectrum.name,
            "ppm_h": ah.ppm(idx_h),
            "ppm_x": ax.ppm(idx_x),
            "nucleus_x": ax.nucleus,
            "sw_x": ax.sw_ppm,
            "top_x": ax.top,
            "width_h": w_h,
            "width_x": w_x,
            "intensity": picked["height"].to_numpy(),
            "snr": picked["height"].to_numpy() / sigma,
            "label": "",
        }
    )
    # ridges: weak against the noise of their own 1H column, under a much stronger peak
    col_sigma = np.empty(len(table))
    for n_, i in enumerate(np.round(idx_h).astype(int)):
        trace = work[:, i] if h_ax == 1 else work[i, :]
        col_sigma[n_] = 1.4826 * np.median(np.abs(trace - np.median(trace)))
    height = np.abs(table["intensity"].to_numpy())
    table["snr_column"] = height / np.where(col_sigma > 0, col_sigma, sigma)
    hh = table["ppm_h"].to_numpy()
    reach = np.maximum(0.5 * np.nan_to_num(table["width_h"].to_numpy()), ah.ppm_per_point)
    under = np.array([np.any((np.abs(hh - hh[q]) < reach) & (height > ridge_ratio * height[q]))
                      for q in range(len(table))], dtype=bool)  # fmt: skip
    table["ridge"] = (table["snr_column"].to_numpy() < ridge_snr) & under
    table["comment"] = np.where(table["ridge"], "possible t1 ridge", "")

    def column(nucleus: str) -> str:
        if nucleus == "1H":
            return "ppm_h"
        if nucleus == ax.nucleus:
            return "ppm_x"
        raise ValueError(f"no {nucleus} axis (axes are 1H and {ax.nucleus})")

    keep = np.ones(len(table), bool)
    for nucleus, (lo, hi) in (limits or {}).items():
        keep &= table[column(nucleus)].between(min(lo, hi), max(lo, hi)).to_numpy()
    for nucleus, ranges in (exclude or {}).items():
        for lo, hi in ranges:
            keep &= ~table[column(nucleus)].between(min(lo, hi), max(lo, hi)).to_numpy()
    n_ridge = int((keep & table["ridge"].to_numpy()).sum())
    if reject_ridges:
        keep &= ~table["ridge"].to_numpy()
    table = table[keep]
    table = table.sort_values("intensity", key=np.abs, ascending=False, kind="stable")
    table["peak"] = np.arange(1, len(table) + 1)
    log.info("%s: %d peaks above %g x noise (%.3g), %d possible ridges%s", spectrum.name,
             len(table), threshold, sigma, n_ridge,
             " (dropped)" if reject_ridges else "")  # fmt: skip
    return pk.make_table(table)


def _refine(d: np.ndarray, idx: tuple[int, ...], s: float) -> tuple[float, float, float]:
    """Interpolated position (fractional indices) and signed height of a maximum of ``d``."""
    pos = [float(i) for i in idx]
    y0 = float(d[idx])
    ratio = 1.0
    for axis, i in enumerate(idx):
        if 0 < i < d.shape[axis] - 1:
            lo = list(idx)
            hi = list(idx)
            lo[axis] -= 1
            hi[axis] += 1
            delta, top = _vertex(float(d[tuple(lo)]), y0, float(d[tuple(hi)]))
            pos[axis] += delta
            ratio *= top / y0
    # the axes are refined independently; for a separable line shape the heights multiply
    return pos[0], pos[1], s * y0 * ratio


def value_at(spectrum: Spectrum, ppm_h, ppm_x, offset: float = 0.0) -> np.ndarray:
    """The spectrum's value at shifts (bilinear interpolation between points), minus ``offset``
    (the baseline, `NoiseEstimate.offset`). Shifts outside the spectrum give NaN. Used for
    placeholders: the intensity where a peak is expected but none is found."""
    h_ax, x_ax = spectrum.hsqc_axes()
    ih = np.atleast_1d(spectrum.axes[h_ax].index(ppm_h)).astype(float)
    ix = np.atleast_1d(spectrum.axes[x_ax].index(ppm_x)).astype(float)
    coords = np.vstack([ix, ih] if x_ax == 0 else [ih, ix])
    out = ndimage.map_coordinates(spectrum.data, coords, order=1, mode="constant", cval=np.nan)
    inside = np.all([(c >= 0) & (c <= n - 1) for c, n in zip(coords, spectrum.data.shape,
                                                               strict=True)], axis=0)  # fmt: skip
    out = np.where(inside, out - offset, np.nan)
    return out if np.ndim(ppm_h) else out[0]


def pick_near(
    spectrum: Spectrum,
    ppm_h: float,
    ppm_x: float,
    radius_h: float,
    radius_x: float,
    threshold: float,
    noise: NoiseEstimate | float,
    sign: float = 1.0,
) -> pd.DataFrame:
    """Local maxima (of ``sign`` x data) above ``threshold`` x noise within an ellipse of radii
    ``radius_h``, ``radius_x`` (ppm) around a position: the search for a peak where one is
    predicted. A low threshold is safe here because the region is small.

    Returns ``ppm_h``, ``ppm_x``, ``intensity`` (signed, interpolated), ``snr`` and ``distance``
    (from the position, in units of the radii), closest first.
    """
    h_ax, x_ax = spectrum.hsqc_axes()
    ah, ax = spectrum.axes[h_ax], spectrum.axes[x_ax]
    sigma = noise.sigma if isinstance(noise, NoiseEstimate) else float(noise)
    offset = noise.offset if isinstance(noise, NoiseEstimate) else 0.0
    ch, cx = float(ah.index(ppm_h)), float(ax.index(ppm_x))
    rh, rx = radius_h / ah.ppm_per_point, radius_x / ax.ppm_per_point
    lo = {h_ax: int(np.floor(ch - rh)) - 1, x_ax: int(np.floor(cx - rx)) - 1}
    hi = {h_ax: int(np.ceil(ch + rh)) + 2, x_ax: int(np.ceil(cx + rx)) + 2}
    sl = tuple(slice(max(0, lo[a]), min(spectrum.data.shape[a], hi[a])) for a in (0, 1))
    columns = ["ppm_h", "ppm_x", "intensity", "snr", "distance"]
    sub = sign * (spectrum.data[sl] - offset)
    if sub.size == 0:
        return pd.DataFrame(columns=columns)
    peak_like = sub == ndimage.maximum_filter(sub, size=3, mode="nearest")
    is_max = peak_like & (sub > threshold * sigma)
    rows = []
    for idx in zip(*np.nonzero(is_max), strict=True):
        if any(i in (0, n - 1) for i, n in zip(idx, sub.shape, strict=True)):
            continue  # on the window's margin (or the spectrum's edge): not refined here
        i0, i1, height = _refine(sub, idx, 1.0)
        pos = (i0 + sl[0].start, i1 + sl[1].start)
        ph, px = float(ah.ppm(pos[h_ax])), float(ax.ppm(pos[x_ax]))
        dist = float(np.hypot((ph - ppm_h) / radius_h, (px - ppm_x) / radius_x))
        if dist <= 1.0:
            rows.append((ph, px, sign * height, height / sigma, dist))
    return pd.DataFrame(rows, columns=columns).sort_values("distance", ignore_index=True)


def widths_at(spectrum: Spectrum, ppm_h: float, ppm_x: float,
              offset: float = 0.0) -> tuple[float, float]:  # fmt: skip
    """Full widths at half height (ppm) along the 1H and heteronucleus axes of the peak whose
    top is at (``ppm_h``, ``ppm_x``), read at the nearest grid point, as `pick_peaks` reads
    them; NaN along an axis where the line does not fall to half (a neighbour, the edge)."""
    h_ax, x_ax = spectrum.hsqc_axes()
    ah, ax = spectrum.axes[h_ax], spectrum.axes[x_ax]
    idx = {h_ax: int(round(float(ah.index(ppm_h)))), x_ax: int(round(float(ax.index(ppm_x))))}
    shape = spectrum.data.shape
    if not all(0 <= idx[a] < shape[a] for a in (0, 1)):
        return np.nan, np.nan
    d = spectrum.data - offset
    top = float(d[idx[0], idx[1]])
    if top == 0:
        return np.nan, np.nan
    d = np.sign(top) * d
    half = abs(top) / 2.0
    w0 = _width(d[:, idx[1]], idx[0], half)
    w1 = _width(d[idx[0], :], idx[1], half)
    widths = {0: w0, 1: w1}
    return widths[h_ax] * ah.ppm_per_point, widths[x_ax] * ax.ppm_per_point


def peak_at(
    spectrum: Spectrum,
    ppm_h: float,
    ppm_x: float,
    noise: NoiseEstimate | float,
    radius: int = 6,
    threshold: float = 4.0,
) -> dict | None:
    """The peak nearest a position, for picking one peak by hand: the closest local maximum
    within ``radius`` points along each axis, of the sign of the spectrum there (positive at
    zero), above ``threshold`` x noise; its refined position and height, widths at half height
    (`widths_at`) and signal-to-noise. None when there is none. (At 2 x noise a maximum of the
    noise is nearly always found within 6 points; at 4 x, rarely.)"""
    h_ax, x_ax = spectrum.hsqc_axes()
    ah, ax = spectrum.axes[h_ax], spectrum.axes[x_ax]
    offset = noise.offset if isinstance(noise, NoiseEstimate) else 0.0
    here = value_at(spectrum, ppm_h, ppm_x, offset)
    sign = -1.0 if np.isfinite(here) and here < 0 else 1.0
    found = pick_near(spectrum, ppm_h, ppm_x, radius * ah.ppm_per_point,
                      radius * ax.ppm_per_point, threshold, noise, sign)  # fmt: skip
    if found.empty:
        return None
    best = found.iloc[0]
    w_h, w_x = widths_at(spectrum, best["ppm_h"], best["ppm_x"], offset)
    return {"ppm_h": float(best["ppm_h"]), "ppm_x": float(best["ppm_x"]),
            "intensity": float(best["intensity"]), "width_h": w_h, "width_x": w_x,
            "snr": float(best["snr"])}  # fmt: skip


def recentre(
    spectrum: Spectrum,
    ppm_h,
    ppm_x,
    noise: NoiseEstimate | float,
    radius: int = 4,
    threshold: float = 5.0,
    ids=None,
) -> pd.DataFrame:
    """Peaks moved to the nearest local maximum within ``radius`` points along each axis (of
    the sign of the spectrum at each), one row per position given, in order; ``ids`` names
    them in the notes (peak numbers; their order by default).

    Two peaks are never moved onto one maximum (a peak on a shoulder may be placed there on
    purpose): the one nearest the maximum moves, the others stay, and say so. A peak with no
    maximum above ``threshold`` x noise nearby stays (a placeholder is not moved onto the
    noise). Returns
    ``ppm_h``, ``ppm_x`` (new, or as given when not moved), ``intensity`` (at the maximum, NaN
    when not moved), ``moved`` and ``note`` (why one was not moved)."""
    h_ax, x_ax = spectrum.hsqc_axes()
    ah, ax = spectrum.axes[h_ax], spectrum.axes[x_ax]
    offset = noise.offset if isinstance(noise, NoiseEstimate) else 0.0
    ppm_h = np.atleast_1d(np.asarray(ppm_h, float))
    ppm_x = np.atleast_1d(np.asarray(ppm_x, float))
    ids = list(range(len(ppm_h))) if ids is None else list(ids)
    best: list[tuple | None] = []
    for h, x in zip(ppm_h, ppm_x, strict=True):
        here = value_at(spectrum, h, x, offset)
        sign = -1.0 if np.isfinite(here) and here < 0 else 1.0
        found = pick_near(spectrum, h, x, radius * ah.ppm_per_point, radius * ax.ppm_per_point,
                          threshold, noise, sign)  # fmt: skip
        if found.empty:
            best.append(None)
            continue
        f = found.iloc[0]
        key = (int(round(float(ah.index(f["ppm_h"])))), int(round(float(ax.index(f["ppm_x"])))))
        best.append((key, float(f["ppm_h"]), float(f["ppm_x"]), float(f["intensity"]),
                     float(f["distance"])))  # fmt: skip
    out = pd.DataFrame({"ppm_h": ppm_h, "ppm_x": ppm_x, "intensity": np.nan,
                        "moved": False, "note": ""})  # fmt: skip
    claims: dict[tuple, list[int]] = {}
    for i, b in enumerate(best):
        if b is None:
            out.loc[i, "note"] = f"no maximum within {radius} points"
        else:
            claims.setdefault(b[0], []).append(i)
    for rows in claims.values():
        rows = sorted(rows, key=lambda i: best[i][4])
        keep = rows[0]
        _, h, x, height, _ = best[keep]
        out.loc[keep, ["ppm_h", "ppm_x", "intensity", "moved"]] = [h, x, height, True]
        for i in rows[1:]:
            out.loc[i, "note"] = f"shares its maximum with peak {ids[keep]}: left in place"
    moved = int(out["moved"].sum())
    log.info("%s: %d of %d peaks re-centred", spectrum.name, moved, len(out))
    return out
