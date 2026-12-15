# SPDX-License-Identifier: GPL-3.0-or-later
"""Tracking peaks through a series of spectra (a titration, a temperature or pH series).

Design and the data behind it: ``docs/TRACKER.md``. In short:

- Peaks are linked into **tracks**, one per resonance, seeded from a reference point (an
  assigned list, or the picked peaks of one spectrum).
- A track's position at a point is **predicted locally** from its own nearest linked points
  before and after (interpolation in the progress ``g``; extrapolation from the last two points
  at the ends of the series). Paths may curve.
- The **progress** ``g`` is shared: estimated from the data (the fraction of the way along each
  track's end-to-end line, a median over the tracks that move most), or given (temperatures, pH,
  concentrations), or the point index.
- Every point is re-linked against the predictions from all other points, by one optimal
  assignment per point (Hungarian) in which a track may also take no peak (a gap) or share a
  peak with other tracks whose predictions lie within the resolution (a **cluster**, as in
  FuDA). Repeated until the links stop changing.
- With spectra, a track left without a peak is searched for a local maximum near its prediction
  at a lower threshold (**re-picked**), and failing that gets a **placeholder** at the
  prediction with the spectrum's value there.
- Optionally, **anchors**: expected positions from outside the series (e.g. a related
  construct's titration, `anchors_from_template`), as soft observations of labelled tracks.

Distances are combined shifts, ``sqrt(dH**2 + (dX/scale)**2)`` (`nmrtools.peaks.resolve_scale`).

**Folding.** A peak is seen whole spectral widths away from its true heteronucleus shift when it
lies outside the window (`nmrtools.folding`). Each track keeps its positions in its own frame,
and is compared with the peaks of a point at their nearest image, one spectral width of that
point at a time. So a peak that moves across the window edge is followed, and the spectra of a
series may have different windows and different spectral widths.

- Assigned seeds, and seeds whose fold is set, give the true shift: the track's frame is
  absolute and every link knows its fold.
- The fold of an unassigned seed cannot be told from spectra of one width: every image fits
  equally well. Where the series mixes widths it can be told, because only the right fold
  finds the peak at a point with another width. It is inferred at the nearest such point
  (`_infer_seed_folds`). Where it stays ambiguous, the fold is left unknown and the track's
  links at points of another width are doubted.
- The links table gives positions as seen in each spectrum, with ``fold_x`` where the fold is
  known. `TrackResult.peak_table` gives true shifts there, as peak tables do.
- ``fold_rel`` is the fold relative to the track's at the reference, at points with the
  reference's width. It is known for every track, so a track crossing the window edge shows
  even where its absolute fold is not: seeing a crossing tells the change, not the fold.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from nmrtools import peaks as pk
from nmrtools._deprecation import renamed_kwargs, warn_deprecated
from nmrtools.folding import fold_shift, observed_x, true_shift_known
from nmrtools.picking import estimate_noise, pick_near, value_at
from nmrtools.sites import Residues, map_residues, mapping_sites, site_factors
from nmrtools.spectrum import Spectrum

log = logging.getLogger(__name__)

_FORBID = 1e9
SOURCES = ("picked", "cluster", "repicked", "placeholder", "gap", "fixed", "leftover")


@dataclass
class TrackResult:
    """The tracks of a series.

    - ``peaklists``: the points of the series (peak list names), in order; ``progress``: ``g``
      per point (0 at the first point, 1 at the last, unless given).
    - ``links``: one row per track and point: ``track``, ``label``, ``peaklist``, ``point``,
      ``peak`` (number of the picked peak, NA otherwise), ``ppm_h``, ``ppm_x`` (of the peak,
      or the prediction for placeholders and gaps), ``intensity``, ``source`` (picked,
      cluster, repicked, placeholder, gap, fixed, leftover), ``cluster`` (number shared by the
      tracks on one peak, NA if alone), ``confidence`` (the lowest link confidence from the
      reference out to this point: doubt is carried along the track), ``confidence_link``
      (this link's own), ``pred_h``, ``pred_x``, ``fold_x`` (positions are as seen in the
      spectrum, the prediction too; the true shift is ``ppm_x + fold_x * sw``, NA where the
      track's fold is not known), ``fold_rel`` (the fold relative to the track's at the
      reference, known for every track at points with the reference's spectral width: a
      change marks the track crossing the window edge; NA at points of another width),
      ``ridge`` (the picker flagged the peak as a possible t1 ridge), ``nhd`` (the peak looks
      like the NHD isotopomer of a side-chain NH2: confidence at most 0.5 from there outward).
      Tracks after the seeded ones (``label`` empty, source
      ``leftover``, confidence not assessed: NaN) are runs of peaks no seeded track claims,
      linked between neighbouring points: side chains, residues missing from the seeds, a peak
      appearing (slow exchange), or where a wrong track's peaks went.
    - ``tracks``: one row per track: ``track``, ``label``, counts per source, ``shift``
      (combined shift between the first and last points with a peak), ``curvature`` (largest
      sideways deviation from that line / shift), ``off_progress`` (largest departure of the
      track's own progress from ``g``), and for leftover tracks ``kind`` ("NH2": one of a
      side-chain NH2 pair, whose other track is ``pair``; "ridge": mostly peaks the picker
      flagged as possible t1 ridges; else empty), ``fold`` (the seed's fold at the reference,
      NA where unknown) and ``fold_source``
      ("given", "inferred" from points of another spectral width, or empty).
    - ``sigma``: spread of the predictions (combined ppm); ``scale_x``: the divisor used;
      ``resolution``: the overlap distance used; ``windows``: (spectral width, top) of the
      heteronucleus window per point, where known.
    """

    peaklists: list[str]
    progress: np.ndarray
    links: pd.DataFrame
    tracks: pd.DataFrame
    sigma: float
    scale_x: float
    iterations: int
    resolution: float
    windows: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def samples(self) -> list[str]:
        """Former name of `peaklists`."""
        warn_deprecated("TrackResult.samples is now TrackResult.peaklists")
        return self.peaklists

    def peak_table(
        self, include_gaps: bool = False, include_leftover: bool = False
    ) -> pd.DataFrame:
        """The links as a peak table, one peak list per point: picked, re-picked and placeholder
        peaks (gaps and leftover tracks too if asked), with ``track``, ``source``, ``cluster``
        and ``confidence`` as extra columns. Placeholders and re-picked peaks are numbered after
        the picked ones; their ``comment`` says what they are. ``sw_x`` and ``top_x`` give each
        point's window; where a link's fold is known, ``fold_x`` is set and ``ppm_x`` is the
        true shift (as in any peak table), else ``ppm_x`` is the position as seen."""
        rows = self.links
        if not include_leftover:
            leftover_tracks = set(self.links.loc[self.links["source"] == "leftover", "track"])
            rows = rows[~rows["track"].isin(leftover_tracks)]
        if not include_gaps:
            rows = rows[rows["source"] != "gap"]
        out = []
        for _, grp in rows.groupby("peaklist", sort=False):
            grp = grp.copy()
            new = grp["peak"].isna()
            start = int(grp["peak"].max()) + 1 if grp["peak"].notna().any() else 1
            grp.loc[new, "peak"] = np.arange(start, start + int(new.sum()))
            grp["comment"] = grp["source"].map(
                {"placeholder": "placeholder (no peak found)", "repicked": "re-picked",
                 "gap": "gap", "leftover": "leftover (not from a seed)"}).fillna("")  # fmt: skip
            if "ridge" in grp.columns:
                ridge = grp["ridge"].fillna(False).astype(bool)
                grp.loc[ridge, "comment"] = (grp.loc[ridge, "comment"] + "; possible t1 ridge"
                                             ).str.lstrip("; ")  # fmt: skip
            out.append(grp)
        if not out:
            return pk.make_table([])
        df = pd.concat(out, ignore_index=True)
        sw = df["peaklist"].map({s: w[0] for s, w in self.windows.items()}).astype(float)
        top = df["peaklist"].map({s: w[1] for s, w in self.windows.items()}).astype(float)
        fold = (df["fold_x"] if "fold_x" in df else pd.Series(pd.NA, index=df.index)
                ).astype("Int64")  # fmt: skip
        ppm_x = df["ppm_x"].astype(float) + fold.astype(float).fillna(0.0) * sw.fillna(0.0)
        table = pk.make_table(
            pd.DataFrame(
                {
                    "peaklist": df["peaklist"],
                    "peak": df["peak"],
                    "label_h_raw": df["label"].fillna(""),
                    "ppm_h": df["ppm_h"],
                    "ppm_x": ppm_x,
                    "sw_x": sw,
                    "top_x": top,
                    "fold_x": fold,
                    "intensity": df["intensity"],
                    "comment": df["comment"],
                    "track": df["track"],
                    "source": df["source"],
                    "cluster": df["cluster"],
                    "confidence": df["confidence"],
                }
            )
        )
        return table


# ------------------------------------------------------------------------------------------------
# folded positions: a peak may be seen whole spectral widths from where a track has it


def _wrap(d, w: float) -> np.ndarray:
    """Differences (..., 2) in combined coordinates with the heteronucleus part taken to its
    nearest image, period ``w`` (the spectral width over the scale; NaN: no folding)."""
    d = np.asarray(d, dtype=float)
    if not np.isfinite(w) or w <= 0:
        return d
    out = d.copy()
    out[..., 1] = out[..., 1] - w * np.round(out[..., 1] / w)
    return out


def _pair_dist(a, b, w: float) -> np.ndarray:
    """Distances between the rows of ``a`` and ``b`` (combined coordinates), each pair at its
    nearest image (period ``w``)."""
    a = np.asarray(a, dtype=float).reshape(-1, 2)
    b = np.asarray(b, dtype=float).reshape(-1, 2)
    if not np.isfinite(w) or w <= 0:
        return cdist(a, b)
    return np.linalg.norm(_wrap(a[:, None, :] - b[None, :, :], w), axis=2)


def _image(p, near, w: float) -> np.ndarray:
    """The image of the position(s) ``p`` nearest ``near`` (period ``w``); ``p`` itself where
    ``near`` is not finite."""
    p = np.asarray(p, dtype=float)
    near = np.broadcast_to(np.asarray(near, dtype=float), p.shape)
    out = near + _wrap(p - near, w)
    return np.where(np.isfinite(near[..., :1]), out, p)


def _seen(p, win) -> np.ndarray:
    """Positions (..., 2) as seen through the window ``win`` = (width, top), both over the
    scale: the heteronucleus folded into it (unchanged where the window is unknown)."""
    p = np.array(p, dtype=float, copy=True)
    w, top = win
    if not (np.isfinite(w) and np.isfinite(top) and w > 0):
        return p
    x = p[..., 1]
    k = np.ceil((x - top) / w - 1e-9)
    p[..., 1] = np.where(np.isfinite(x), x - k * w, x)
    return p


def _same_fold(q, ref, win) -> np.ndarray:
    """Positions ``q`` as seen, moved into the frame of ``ref`` at the same fold: the image a
    track at ``ref`` has when it has not crossed the window edge. ``q`` where ``ref`` is not
    finite."""
    q = np.asarray(q, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if not np.isfinite(ref[..., 0]).all():
        return q.copy()
    shift = ref[..., 1] - _seen(ref, win)[..., 1]
    out = q.copy()
    out[..., 1] = out[..., 1] + shift
    return out


def _nearest_linked(xk: np.ndarray, i: int) -> np.ndarray:
    """A track's position at its linked point nearest ``i`` (other than ``i``); NaN if none."""
    linked = np.nonzero(np.isfinite(xk[:, 0]))[0]
    linked = linked[linked != i]
    if not len(linked):
        return np.array([np.nan, np.nan])
    return xk[linked[np.argmin(np.abs(linked - i))]]


def _placed(k: int, j: int, pts_i, win, near, X, i: int) -> np.ndarray:
    """Position in track ``k``'s frame of peak ``j`` at point ``i`` (a link not chosen by cost,
    such as a fixed one): the image at the fold of ``near`` (the prediction), else of the
    track's closest linked point."""
    ref = near if near is not None and np.isfinite(near[0]) else _nearest_linked(X[k], i)
    return _same_fold(pts_i[j], ref, win)


def _frame_positions(xk, P, peaks, pts, wins) -> np.ndarray:
    """Positions of the peaks ``peaks`` at the points ``P`` (in order) in a track's frame: each
    at the fold of the track's own position at that point, else of the position just placed,
    else of the track's nearest linked point."""
    out, prev = [], None
    for i, j in zip(P, peaks, strict=True):
        if np.isfinite(xk[i, 0]):
            ref = xk[i]
        elif prev is not None:
            ref = prev
        else:
            ref = _nearest_linked(xk, i)
        q = _same_fold(pts[i][j], ref, wins[i])
        out.append(q)
        prev = q
    return np.array(out).reshape(-1, 2)


# a link through the other side of the window edge (the true shift crossed it), or to an image
# the prediction's own fold does not give, costs this much more (about a 2% prior)
_EDGE = 4.0


def _link_costs(pred, pts, spread, win, rho=None, edge_cost: float = _EDGE):
    """(cost, chi, shift) per prediction (rows) and peak: the link cost, the normalised
    distance, and the heteronucleus shift (over the scale) from the peak as seen to the image
    used. A peak is taken at the image with the prediction's own fold, or at its nearest image
    for ``edge_cost`` more where that is cheaper (the track crossed the window edge)."""
    pred = np.asarray(pred, dtype=float).reshape(-1, 2)
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    spread = np.asarray(spread, dtype=float).reshape(-1, 1)
    seen = _seen(pred, win)
    with np.errstate(invalid="ignore"):
        chi = cdist(seen, pts) / spread
        cost = _cost(chi, rho)
        shift = np.broadcast_to((pred[:, 1] - seen[:, 1])[:, None], chi.shape).copy()
        w = win[0]
        if np.isfinite(w) and w > 0 and len(pts):
            dx = pred[:, None, 1] - pts[None, :, 1]
            kn = np.round(dx / w) * w
            chi_n = np.hypot(pred[:, None, 0] - pts[None, :, 0], dx - kn) / spread
            c_n = _cost(chi_n, rho) + edge_cost
            use = (np.abs(kn - shift) > 1e-6 * w) & (c_n < cost)
            cost = np.where(use, c_n, cost)
            chi = np.where(use, chi_n, chi)
            shift = np.where(use, kn, shift)
    return cost, chi, shift


def _windows(tables, peaklists, spectra) -> list[tuple[float, float]]:
    """(spectral width, top) of each point's heteronucleus window, in ppm: from its peaks'
    ``sw_x`` and ``top_x``, else from its spectrum; NaN where unknown."""
    out = []
    for t, s in zip(tables, peaklists, strict=True):
        w = t[["sw_x", "top_x"]].dropna()
        if len(w):
            out.append((float(w["sw_x"].iloc[0]), float(w["top_x"].iloc[0])))
        elif spectra and s in spectra and spectra[s].ndim == 2:
            ax = spectra[s].axes[spectra[s].hsqc_axes()[1]]
            out.append((float(ax.sw_ppm), float(ax.top)))
        else:
            out.append((np.nan, np.nan))
    return out


def _mixed_widths(sw: np.ndarray) -> bool:
    known = sw[np.isfinite(sw)]
    return bool(len(known)) and (known.max() - known.min()) > 1e-3 * known.max()


def _infer_seed_folds(seed_pos, known, pts, wins, r, resolution, max_fold, alpha=0.01):
    """Folds of unassigned seeds (``known`` False), told apart by the nearest point whose
    spectral width differs from the reference's.

    Each such seed is tried at ``j`` = -max_fold..max_fold reference widths from where it is
    seen. All seeds are paired with that point's peaks in one optimal assignment, each pair at
    its best fold, within ``max(resolution, 3 x the median distance from a peak at the reference
    to the nearest peak at that point)``.
    A seed's fold is inferred when its pair is within reach at one fold only (no other fold
    reaches its own peak or a peak no other seed took). A fold other than 0 is inferred only
    where a match by chance is unlikely: the expected number of peaks within reach of a random
    place, over the 2 x ``max_fold`` other folds, below ``alpha`` (noise picks have no partner
    at their own position, and a crowded spectrum often has some peak a width away). Returns
    (seed positions in their frames, fold per seed: 0 where given, inferred, or NA)."""
    k_n = len(seed_pos)
    folds = pd.array([0 if kn else pd.NA for kn in known], dtype="Int64")
    pos = seed_pos.copy()
    widths = wins[:, 0]
    w_r = widths[r]
    if known.all() or not np.isfinite(w_r) or not len(pts[r]):
        return pos, folds
    other = [i for i in range(len(pts)) if np.isfinite(widths[i])
             and abs(widths[i] - w_r) > 1e-3 * w_r and len(pts[i])]  # fmt: skip
    if not other:
        return pos, folds
    i = min(other, key=lambda q: (abs(q - r), q))
    m = len(pts[i])
    # how far peaks move between the two points (as seen; most lie inside both windows): the
    # median distance to the nearest peak, which unpaired picks (noise) do not inflate
    reach = max(resolution, 3.0 * float(np.median(cdist(pts[r], pts[i]).min(axis=1))))
    # chance of a peak within reach of a random place at point i, over the other folds
    area = float(np.ptp(pts[i][:, 0])) * widths[i] if m > 1 else np.inf
    chance = 2 * max_fold * (1.0 - np.exp(-m * np.pi * reach**2 / area))
    folded_ok = chance < alpha
    js = np.arange(-max_fold, max_fold + 1)
    # distance of each seed at each fold to each peak (true-shift candidate, as seen there)
    d = np.full((k_n, len(js), m), np.inf)
    for a, j in enumerate(js):
        if j == 0:
            d[:, a] = cdist(_seen(seed_pos, wins[i]), pts[i])
        else:
            cand = seed_pos + np.array([0.0, j * w_r])
            d[~known, a] = cdist(_seen(cand[~known], wins[i]), pts[i])
    best = d.min(axis=1)
    cost = np.where(best < reach, (best / reach) ** 2, _FORBID)
    full = np.hstack([cost, np.full((k_n, k_n), _FORBID)])
    full[np.arange(k_n), m + np.arange(k_n)] = 1.0
    rr, cc = linear_sum_assignment(full)
    taken = {int(c): int(x) for x, c in zip(rr, cc, strict=True) if c < m}
    peak_of = {v: c for c, v in taken.items()}
    unclear = rare = 0
    for k in np.nonzero(~known)[0]:
        if k not in peak_of:
            unclear += 1
            continue
        p = peak_of[k]
        a_best = int(np.argmin(d[k, :, p]))
        free = np.array([q == p or q not in taken for q in range(m)])
        rivals = [a for a in range(len(js)) if a != a_best and (d[k, a, free] < reach).any()]
        if rivals:
            unclear += 1
            continue
        if js[a_best] != 0 and not folded_ok:
            rare += 1
            continue
        folds[k] = int(js[a_best])
        pos[k, 1] = seed_pos[k, 1] + js[a_best] * w_r
    inferred = folds[~known]
    log.info("seed folds from point %d (another spectral width; reach %.3f, chance match %.3f): "
             "%d inferred (%d folded), %d unclear, %d folded matches not trusted (chance)", i,
             reach, chance, int((~pd.isna(inferred)).sum()), int((inferred.fillna(0) != 0).sum()),
             unclear, rare)  # fmt: skip
    return pos, folds


# ------------------------------------------------------------------------------------------------
# progress and prediction


def _estimate_progress(X: np.ndarray, sigma: float) -> np.ndarray | None:
    """Shared progress from tracks linked at the first and last points that move well beyond
    the noise: per point, the median fraction of the way along their end-to-end lines."""
    n = X.shape[1]
    ok = np.isfinite(X[:, 0, 0]) & np.isfinite(X[:, -1, 0])
    v = X[:, -1] - X[:, 0]
    length = np.linalg.norm(v, axis=1)
    use = ok & (length > max(10 * sigma, 1e-6))
    if use.sum() < 5:
        return None
    big = np.nan_to_num(length[use]) >= np.median(length[use])
    idx = np.nonzero(use)[0][big]
    u = v[idx] / length[idx, None]
    g = np.zeros(n)
    for i in range(n):
        d = X[idx, i] - X[idx, 0]
        frac = np.einsum("rk,rk->r", d, u) / length[idx]
        frac = frac[np.isfinite(frac)]
        g[i] = np.median(frac) if len(frac) else np.nan
    g[0], g[-1] = 0.0, 1.0
    # fill unknown points by interpolation, then make monotonic
    known = np.isfinite(g)
    g = np.interp(np.arange(n), np.nonzero(known)[0], g[known])
    return np.maximum.accumulate(g)


def _predict(xk: np.ndarray, i: int, g: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Prediction for one track at point ``i`` from its other linked points ``xk`` (n x 2, NaN
    where not linked), an uncertainty factor (in units of the prediction spread; negative: in
    units of the typical step, when the track has a single point) and the local span (distance
    between the points the prediction comes from, which scales the error of curved paths)."""
    p, f, span, _ = _predict_along(xk, i, g)
    return p, f, span


def _predict_along(xk: np.ndarray, i: int, g: np.ndarray):
    """`_predict`, and the unit direction of the local path (None where it does not move)."""
    linked = np.nonzero(np.isfinite(xk[:, 0]))[0]
    linked = linked[linked != i]
    before = linked[linked < i]
    after = linked[linked > i]
    if len(before) and len(after):
        b, a = before[-1], after[0]
        span = g[a] - g[b]
        w = 0.5 if span == 0 else (g[i] - g[b]) / span
        factor = 1.0 + 0.5 * max(0, (a - b) - 2)
        v = xk[a] - xk[b]
        dist = float(np.linalg.norm(v))
        return xk[b] + w * v, factor, dist, (v / dist if dist > 0 else None)
    side = before[::-1] if len(before) else after
    if len(side) >= 2:
        p, q = side[0], side[1]
        span = g[p] - g[q]
        w = 0.0 if span == 0 else (g[i] - g[p]) / span
        move = xk[p] - xk[q]
        dist = float(np.linalg.norm(move))
        return (xk[p] + w * move, 1.5 + 0.5 * (abs(i - p) - 1), float(abs(w) * dist),
                (move / dist if dist > 0 else None))  # fmt: skip
    if len(side) == 1:
        return xk[side[0]].copy(), -abs(i - side[0]), 0.0, None
    return np.array([np.nan, np.nan]), np.nan, 0.0, None


# error of the local prediction grows with the distance a track moves between its neighbours
_CURVE = 0.05
# in the doubt check for shared tracks, a residue may lead or lag the shared progress along its
# own path by this fraction of the local span (its own binding curve); across it, only the spread
_OWN = 0.5
# heavy-tailed link likelihood: a fraction _TAIL of links is _WIDE times less precise
_TAIL, _WIDE = 0.1, 5.0
# fast movers: weight of the broad component whose width is the series' large end-to-end move
# times the progress since the track's nearest linked point (binding residues step 15-50 times
# further than the median residue: nAD + ABD1)
_FAST = 0.05
# runs of unclaimed peaks (offshoots) may step this many fast-mover widths between points
_FAST_REACH = 3.0


def _spread(pred_sigma: float, factor: float, step: float, span: float = 0.0) -> float:
    if not np.isfinite(factor):
        return np.nan
    if factor < 0:  # a single linked point: the motion is unknown
        return max(step * -factor, pred_sigma)
    return float(np.hypot(pred_sigma * factor, _CURVE * span))


def _cost(chi, rho=None):
    """Negative log-likelihood of a normalised distance under the heavy-tailed model (0 at 0).
    ``rho``: where given (finite), the fast-mover component's width in units of the spread: a
    broad term of weight `_FAST` added for residues that move much further than the rest."""
    chi = np.asarray(chi, dtype=float)
    core = np.log(1 - _TAIL) - 0.5 * chi**2
    tail = np.log(_TAIL / _WIDE**2) - 0.5 * (chi / _WIDE) ** 2
    mix = np.logaddexp(core, tail)
    if rho is not None:
        rho = np.broadcast_to(np.asarray(rho, dtype=float), chi.shape)
        ok = np.isfinite(rho) & (rho > 1.0)
        if ok.any():
            r = np.where(ok, rho, 1.0)
            fast = np.where(ok, np.log(_FAST) - 2 * np.log(r) - 0.5 * (chi / r) ** 2, -np.inf)
            mix = np.logaddexp(mix, fast)
    return np.logaddexp(np.log(1 - _TAIL), np.log(_TAIL / _WIDE**2)) - mix


def _fast_width(xk: np.ndarray, i: int, g: np.ndarray, fast_scale: float | None) -> float:
    """The fast-mover width at point ``i`` of a track: ``fast_scale`` (the large end-to-end moves
    of the series) times the progress to its nearest linked point; NaN without one."""
    if fast_scale is None or not np.isfinite(fast_scale):
        return np.nan
    linked = np.nonzero(np.isfinite(xk[:, 0]))[0]
    linked = linked[linked != i]
    if not len(linked):
        return np.nan
    return float(fast_scale * np.min(np.abs(g[linked] - g[i])))


# ------------------------------------------------------------------------------------------------
# assignment of one point


def _assignment_costs(
    pred: np.ndarray,
    spread: np.ndarray,
    pts: np.ndarray,
    gap: float,
    resolution: float,
    max_cluster: int,
    share_cost: float,
    fast: np.ndarray | None = None,
    window=(np.nan, np.nan),
    edge_cost: float = _EDGE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The cost matrix of assigning the peaks ``pts`` to the active tracks (rows; those with a
    prediction): one column per peak, ``max_cluster - 1`` further copies of each peak for tracks
    sharing it (within ``resolution`` of their predictions, at ``share_cost`` extra), and one
    "no peak" column per row. A link is allowed where it costs less than no peak. ``fast``:
    per track, the fast-mover width (NaN for none). ``window``: the point's (spectral width,
    top) over the scale, for the image each peak is taken at (`_link_costs`). Returns the
    matrix, the active rows, the normalised distances and the image shifts (rows x peaks)."""
    m = len(pts)
    active = np.isfinite(pred[:, 0]) & np.isfinite(spread)
    rows = np.nonzero(active)[0]
    if not len(rows) or m == 0:
        return np.zeros((len(rows), 0)), rows, np.zeros((len(rows), m)), np.zeros((len(rows), m))
    rho = None if fast is None else (fast[rows] / spread[rows])[:, None]
    link_cost, chi, shift = _link_costs(pred[rows], pts, spread[rows], window, rho, edge_cost)
    d = chi * spread[rows, None]
    copies = max_cluster - 1
    cost = np.full((len(rows), m * (1 + copies) + len(rows)), _FORBID)
    allowed = link_cost < _cost(gap)
    cost[:, :m] = np.where(allowed, link_cost, _FORBID)
    shared = np.where(allowed & (d < resolution), link_cost + share_cost, _FORBID)
    for c in range(copies):
        cost[:, m * (1 + c) : m * (2 + c)] = shared
    cost[np.arange(len(rows)), m * (1 + copies) + np.arange(len(rows))] = _cost(gap)
    return cost, rows, chi, shift


def _solve(cost: np.ndarray, m: int) -> tuple[np.ndarray, float]:
    """Optimal assignment of a cost matrix from `_assignment_costs`: per row the peak index (-1
    for none), and the total cost."""
    choice = np.full(cost.shape[0], -1)
    if cost.shape[1] == 0:
        return choice, 0.0
    r, c = linear_sum_assignment(cost)
    for ri, ci in zip(r, c, strict=True):
        if ci < cost.shape[1] - cost.shape[0] and cost[ri, ci] < _FORBID:
            choice[ri] = ci % m
    return choice, float(cost[r, c].sum())


def _assign(
    pred: np.ndarray,
    spread: np.ndarray,
    pts: np.ndarray,
    gap: float,
    resolution: float,
    max_cluster: int,
    share_cost: float,
    fast: np.ndarray | None = None,
    window=(np.nan, np.nan),
    edge_cost: float = _EDGE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optimal assignment of the peaks ``pts`` of one point to tracks with predictions
    ``pred`` and spreads ``spread``. Returns, per track, the peak index (-1 for none), the
    normalised distance to it and the position of the image used (NaN for none)."""
    k_n, m = len(pred), len(pts)
    choice = np.full(k_n, -1)
    chi_out = np.full(k_n, np.nan)
    pos = np.full((k_n, 2), np.nan)
    cost, rows, chi, shift = _assignment_costs(pred, spread, pts, gap, resolution, max_cluster,
                                               share_cost, fast, window, edge_cost)  # fmt: skip
    if not len(rows) or m == 0:
        return choice, chi_out, pos
    sub, _ = _solve(cost, m)
    for ri, j in enumerate(sub):
        if j >= 0:
            choice[rows[ri]] = j
            chi_out[rows[ri]] = chi[ri, j]
            pos[rows[ri]] = pts[j] + np.array([0.0, shift[ri, j]])
    return choice, chi_out, pos


def _confidence(costs: np.ndarray, chosen: int, gap: float) -> float:
    """Probability of the chosen option (peak index, or -1 for no peak) among the peaks that
    cost less than no peak and "no peak", from the link costs (`_link_costs`)."""
    costs = np.asarray(costs, dtype=float)
    gap_cost = float(_cost(gap))
    w = np.exp(-costs[costs < gap_cost])
    w_gap = float(np.exp(-gap_cost))
    total = w.sum() + w_gap
    if chosen < 0:
        return float(w_gap / total)
    return float(np.exp(-costs[chosen]) / total)


# ------------------------------------------------------------------------------------------------
# the tracker


@renamed_kwargs(samples="peaklists")
def track_series(
    peaks: pd.DataFrame,
    peaklists: Sequence[str],
    reference: str,
    seeds: pd.DataFrame | None = None,
    progress: str | Sequence[float] = "shared",
    spectra: Mapping[str, Spectrum] | None = None,
    scale_x: pk.ScaleX = None,
    resolution: float = 0.02,
    max_cluster: int = 4,
    gap: float = 15.0,
    share_cost: float = 1.0,
    max_iter: int = 15,
    repick_threshold: float = 3.0,
    fixed: pd.DataFrame | None = None,
    anchors: pd.DataFrame | None = None,
    anchor_spread: float = 0.03,
    fast_scale: float | str | None = None,
    doubt_shared: bool = True,
    leftover: bool = True,
    min_left: int | None = None,
    starts: int | Sequence[str] = 1,
    intensity_doubt: bool = True,
    weak_fraction: float = 0.25,
    max_fold: int = 2,
    fold_doubt: float = 0.5,
    edge_cost: float = _EDGE,
) -> TrackResult:
    """Track peaks through a series.

    - ``peaks``: picked peaks of every point (a peak table; ``peaklist`` names the point).
    - ``peaklists``: the points in series order; ``reference``: the point the seeds belong to.
    - ``seeds``: a peak table of one list at ``reference`` (an assigned list: its labels travel
      along the tracks); by default the peaks of ``reference`` in ``peaks`` (no labels).
    - ``progress``: ``"shared"`` (estimated), ``"index"`` (equal steps), or values per point
      (temperature, pH, concentration...).
    - ``spectra``: spectra by point, for re-picking near predictions (``repick_threshold``
      x noise) and placeholder intensities. Without them, unlinked points are gaps.
    - ``resolution``: combined shift (ppm) below which peaks are taken as unresolved: tracks
      whose predictions lie this close to one peak may share it (up to ``max_cluster``). On the
      FimH series 0.02 tracked better than half the line width (0.04).
    - ``gap``: largest normalised distance for a link (in units of the prediction spread;
      links far out are possible because the error model has a heavy tail), and the point at
      which no peak becomes as likely as a peak.
    - ``fixed``: links to keep (columns ``track``, ``peaklist``, ``peak``), e.g. from hand lists.
    - ``anchors`` (optional mode): expected positions of labelled tracks at some points, from
      outside the series (columns ``label``, ``peaklist``, ``ppm_h``, ``ppm_x``, optionally
      ``spread`` in combined ppm, default ``anchor_spread``), e.g. from a related construct's
      titration (`anchors_from_template`). An anchor is a soft observation: at its point it is
      combined with the track's own prediction (inverse-variance), where the track is not
      linked there it stands in for interpolation at the points around it, and path
      comparisons (swap tests) count the distance from it. It never fixes a link. Useful where
      a track's own path cannot predict across a large step, as when residues do not share one
      binding curve (fuzzy binders, several sites, flexibly linked domains).
    - ``fast_scale``: how far the residues that move most go over the whole series (combined
      ppm); ``"auto"``: the 99th percentile of the end-to-end CSD (optimal pairing of the first
      and last points' peaks; its upper tail matches the large moves of hand-assigned series,
      and the 99th tracked them better than the 95th); None (default): off. A link may also
      follow a broad, low-weight component as wide as this times the progress since the track's
      nearest linked point, so residues that step far further than the rest (binding regions)
      are not held on a static neighbour's peak or left without one. For titrations with
      binding regions (it helped ABD1 + cAD, nAD + ABD1 and cnAD with anchors); not for series
      where every residue moves a little and evenly (FimH temperature: slightly worse).
    - ``doubt_shared``: lower the confidence of tracks held on a shared peak (or without one)
      while another path, through peaks no track explains, would continue them about as well
      (a binding residue leaving a static neighbour's peak); changes no link.
    - ``leftover``: add tracks for runs of peaks no seeded track claims, linked between
      neighbouring points (within twice the typical step or the resolution), at ``min_left``
      or more points (default: half the series, at least 3); unlabelled, source "leftover".
    - ``starts`` (optional): refine from several first arrangements (a number, the first of
      `STARTS` that apply, or their names): "reference" (outward from the seeds), "steps"
      (progress first from the steps between neighbouring points; estimated progress only),
      "ends" (seeds first paired with the end points' peaks). The cheapest run is kept; where
      another run's path for a track is about as cheap, the differing links lose confidence.
      On the test series the reference start was always kept; the others cut FimH's confident
      errors from 7 to 1 and changed little elsewhere, for about twice the time.
    - ``intensity_doubt``: lower the confidence of a link to a weak peak (below
      ``weak_fraction`` of the upper quartile of the track's peak intensities, each scaled by
      its spectrum's median) and of tracks on a shared peak
      that loses about one member's share of its intensity, beyond how the series' unshared
      peaks change (`_intensity_doubt`); changes no link.
    - ``max_fold``, ``fold_doubt``: for series whose spectra have different spectral widths.
      The fold of each unassigned seed is tried up to ``max_fold`` widths either way
      (`_infer_seed_folds`). Where it stays unknown, the track's links at points of another
      width have confidence at most ``fold_doubt``.
    - ``edge_cost``: extra link cost for a peak taken across the window edge (the track's true
      shift crossed it) rather than at the fold its prediction has (`_link_costs`).

    The spectra may have different heteronucleus windows and spectral widths (see the module
    notes on folding); the windows come from the peaks' ``sw_x`` and ``top_x``, else from
    ``spectra``.
    """
    peaks = pk.peaklist_column(peaks)
    if fixed is not None:
        fixed = pk.peaklist_column(fixed, "fixed links table")
    if anchors is not None:
        anchors = pk.peaklist_column(anchors, "anchors table")
    peaklists = list(peaklists)
    if reference not in peaklists:
        raise ValueError(f"reference {reference} is not among the peak lists")
    n = len(peaklists)
    r = peaklists.index(reference)
    scale = pk.resolve_scale(peaks, peaklists, scale_x)

    # peaks of each point, in combined-shift coordinates (positions as given: a fold set in the
    # table makes ppm_x the true shift, which is one image like any other)
    tables = [pk.peaklist_rows(peaks, s) for s in peaklists]
    tables = [t[t["ppm_h"].notna() & t["ppm_x"].notna()].reset_index(drop=True) for t in tables]
    pts = [np.c_[t["ppm_h"].to_numpy(float), t["ppm_x"].to_numpy(float) / scale] for t in tables]
    windows = _windows(tables, peaklists, spectra)
    sw = np.array([w[0] for w in windows])
    wins = np.c_[sw, [w[1] for w in windows]] / scale  # (width, top) over the scale
    mixed = _mixed_widths(sw)
    if mixed:
        log.info("the series has spectral widths %s ppm: folds are followed per point",
                 sorted({round(float(v), 3) for v in sw[np.isfinite(sw)]}))  # fmt: skip
    tops = np.array([w[1] for w in windows])
    if np.isfinite(tops).sum() > 1 and np.nanmax(tops) - np.nanmin(tops) > 0:
        log.info("window edges differ by %.3f ppm across the series",
                 np.nanmax(tops) - np.nanmin(tops))  # fmt: skip

    # seeds: assigned ones, and ones whose fold is set, give the true shift
    if seeds is None:
        seeds = tables[r]
    seeds = pk.make_table(seeds[seeds["ppm_h"].notna() & seeds["ppm_x"].notna()]
                          .reset_index(drop=True))  # fmt: skip
    known = true_shift_known(seeds).to_numpy()
    seed_pos = np.c_[seeds["ppm_h"].to_numpy(float), seeds["ppm_x"].to_numpy(float) / scale]
    labels = seeds["label"].tolist()
    k_n = len(seeds)

    # progress
    if isinstance(progress, str):
        if progress not in ("shared", "index"):
            raise ValueError("progress must be 'shared', 'index' or values per point")
        g = np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(1)
    else:
        vals = np.asarray(progress, dtype=float)
        if len(vals) != n:
            raise ValueError(f"{len(vals)} progress values for {n} points")
        g = vals.copy()

    # typical step between neighbouring points: median optimal-pairing distance
    step = _typical_step(pts, r)
    big_move = _end_to_end_scale(pts)
    seed_fold = pd.array([0 if kn else pd.NA for kn in known], dtype="Int64")
    if mixed:
        seed_pos, seed_fold = _infer_seed_folds(seed_pos, known, pts, wins, r, resolution,
                                                max_fold)  # fmt: skip
    # the frame of each track: true shifts where the seed's fold is known
    frame_known = ~np.asarray(pd.isna(seed_fold))
    # each track's fold at the reference in its frame (0 where the frame is the reference as
    # seen; the true fold where the frame is known)
    ref_fold = np.zeros(k_n, dtype=int)
    sw_r, top_r = windows[r]
    if np.isfinite(sw_r) and np.isfinite(top_r) and k_n:
        ref_fold = fold_shift(np.nan_to_num(seed_pos[:, 1] * scale, nan=top_r), top_r, sw_r)[1]

    fixed_links = _fixed_links(fixed, peaklists, tables)
    anc = _anchor_arrays(anchors, anchor_spread, labels, peaklists, tables, scale, seed_pos,
                         wins, frame_known)  # fmt: skip
    if isinstance(fast_scale, str):
        if fast_scale != "auto":
            raise ValueError("fast_scale must be a number, 'auto' or None")
        fast_scale = big_move
        log.info("fast movers: end-to-end scale %.3f", fast_scale)
    pred_sigma = max(step / 4.0, 1e-3)

    ctx = _Ctx(pts, seed_pos, r, step, gap, resolution, max_cluster, share_cost, fixed_links,
               anc, fast_scale, progress if isinstance(progress, str) else None,
               wins, edge_cost)  # fmt: skip
    runs = []
    for start in _start_kinds(starts, ctx, g):
        g0 = _start_progress(start, ctx, g)
        link, X = _initial_links(ctx, g0, pred_sigma, start)
        runs.append(_refine(ctx, link, X, g0, pred_sigma, max_iter, start))
    link, X, g, pred_sigma, stability, iterations = _best_run(runs, ctx)

    X, link, branch_conf = _offshoots(X, link, pts, g, pred_sigma, step, resolution, share_cost,
                                      fixed_links, wins, anchors=anc,
                                      fast_scale=fast_scale)  # fmt: skip
    X, link, swap_conf = _swap_tests(X, link, g, pred_sigma, step, resolution, fixed_links, r,
                                     seed_pos, wins, anchors=anc,
                                     fast_scale=fast_scale)  # fmt: skip
    shared_doubt = np.ones(link.shape)
    if doubt_shared:
        shared_doubt = _doubt_shared(X, link, pts, g, pred_sigma, step, resolution,
                                     share_cost, gap, r, seed_pos, big_move, fast_scale,
                                     fixed_links, wins)  # fmt: skip
    swap_conf = np.minimum(np.minimum(np.minimum(swap_conf, branch_conf), stability),
                           shared_doubt)  # fmt: skip
    links = _build_links(
        X, link, g, step, pred_sigma, r, seed_pos, pts, tables, peaklists, labels, scale, gap,
        fixed_links, spectra, repick_threshold, windows, frame_known, ref_fold, anc, fast_scale,
        edge_cost,
    )  # fmt: skip
    links["confidence"] = links["confidence"] * swap_conf[links["track"], links["point"]]
    if mixed:
        links = _fold_doubt(links, frame_known, wins[:, 0], r, fold_doubt)
    if intensity_doubt:
        links = _intensity_doubt(links, r, weak_fraction)
    links = _carry_doubt(links, r)
    if leftover:
        extra, X_left = _leftover_tracks(link, pts, tables, peaklists, step, resolution, k_n,
                                         min_left, wins, r)  # fmt: skip
        if len(extra):
            links = pd.concat([links, extra], ignore_index=True)
            for c in ("peak", "cluster", "fold_x", "fold_rel"):
                links[c] = links[c].astype("Int64")
            X = np.concatenate([X, X_left])
            labels = list(labels) + [None] * len(X_left)
            log.info("%d leftover tracks (unclaimed peaks at %d or more points)", len(X_left),
                     min_left or max(3, (n + 1) // 2))  # fmt: skip
    links["ridge"] = _ridge_flags(links, tables, peaklists)
    tracks = _summarise(links, X, g, labels, peaklists)
    fold = [int(f) if kn else pd.NA for f, kn in zip(ref_fold, frame_known, strict=True)]
    tracks["fold"] = pd.array(fold + [pd.NA] * (len(tracks) - k_n), dtype="Int64")
    source = ["given" if kn else ("inferred" if pd.notna(f) else "")
              for kn, f in zip(known, seed_fold, strict=True)]  # fmt: skip
    tracks["fold_source"] = source + [""] * (len(tracks) - k_n)
    tracks = _leftover_kinds(tracks, links, scale)
    links = _nhd_doubt(links, tracks, r)
    return TrackResult(peaklists, g, links, tracks, pred_sigma, scale, iterations, resolution,
                       {s: w for s, w in zip(peaklists, windows, strict=True)
                        if np.isfinite(w[0])})  # fmt: skip


@dataclass
class _Ctx:
    """What every run of the refinement shares."""

    pts: list
    seed_pos: np.ndarray
    r: int
    step: float
    gap: float
    resolution: float
    max_cluster: int
    share_cost: float
    fixed_links: dict
    anchors: tuple | None
    fast_scale: float | None
    mode: str | None  # "shared", "index", or None (progress given)
    wins: np.ndarray  # per point: (spectral width, top) over the scale (NaN: unknown)
    edge_cost: float

    @property
    def n(self) -> int:
        return len(self.pts)

    @property
    def order(self) -> list[int]:
        return list(range(self.r, self.n)) + list(range(self.r - 1, -1, -1))


STARTS = ("reference", "steps", "ends")


def _start_kinds(starts, ctx: _Ctx, g: np.ndarray) -> list[str]:
    """The starts to run: a number (the first that many of `STARTS` that apply) or names.
    "steps" applies only to estimated progress; "ends" needs a point beyond the reference."""
    if isinstance(starts, int | np.integer):
        if starts < 1:
            raise ValueError("starts must be at least 1")
        usable = [s for s in STARTS if _start_applies(s, ctx)]
        return usable[: int(starts)]
    names = list(starts)
    bad = [s for s in names if s not in STARTS]
    if bad or not names:
        raise ValueError(f"unknown starts {bad}; choose from {STARTS}")
    return [s for s in names if _start_applies(s, ctx)] or ["reference"]


def _start_applies(start: str, ctx: _Ctx) -> bool:
    if start == "steps":
        return ctx.mode == "shared" and ctx.n > 2
    if start == "ends":
        return ctx.n > 1
    return True


def _step_progress(pts: list[np.ndarray], quantile: float = 0.9) -> np.ndarray | None:
    """Progress from the steps between neighbouring points: the cumulative ``quantile`` of
    their optimal-pairing distances (the residues that move; most move little), from 0 to 1."""
    steps = []
    for a, b in zip(pts, pts[1:], strict=False):
        if not len(a) or not len(b):
            return None
        d = cdist(a, b)
        ri, ci = linear_sum_assignment(d)
        steps.append(np.quantile(d[ri, ci], quantile))
    c = np.r_[0.0, np.cumsum(steps)]
    return c / c[-1] if c[-1] > 0 else None


def _start_progress(start: str, ctx: _Ctx, g: np.ndarray) -> np.ndarray:
    if start == "steps":
        gs = _step_progress(ctx.pts)
        if gs is not None:
            return gs
    return g.copy()


def _initial_links(ctx: _Ctx, g, pred_sigma, start: str) -> tuple[np.ndarray, np.ndarray]:
    """First links, outward from the reference, each point from the points already linked.
    "ends" first pairs the seeds with the peaks of the series' end point(s) beyond the
    reference (one assignment, nearest overall, pairs no further apart than the end-to-end
    scale), so the points between are interpolated rather than extrapolated."""
    k_n, n, r = len(ctx.seed_pos), ctx.n, ctx.r
    X = np.full((k_n, n, 2), np.nan)
    link = np.full((k_n, n), -1)
    X[:, r] = ctx.seed_pos
    preset = set()
    if start == "ends":
        reach = _end_to_end_scale(ctx.pts)
        for e in {0, n - 1} - {r}:
            if not len(ctx.pts[e]) or not k_n:
                continue
            d = cdist(_seen(ctx.seed_pos, ctx.wins[e]), ctx.pts[e])
            ri, ci = linear_sum_assignment(d)
            near = d[ri, ci] <= (reach if reach else np.inf)
            choice = np.full(k_n, -1)
            choice[ri[near]] = ci[near]
            choice = _apply_fixed(choice, ctx.fixed_links, e)
            link[:, e] = choice
            for k in np.nonzero(choice >= 0)[0]:
                X[k, e] = _placed(k, choice[k], ctx.pts[e], ctx.wins[e], ctx.seed_pos[k], X, e)
            preset.add(e)
    for i in ctx.order:
        if i in preset:
            continue
        pred, spread, fast = _predictions(X, i, g, ctx.step, pred_sigma, r, ctx.seed_pos,
                                          None, ctx.anchors, ctx.fast_scale)  # fmt: skip
        choice, _, pos = _assign(pred, spread, ctx.pts[i], ctx.gap, ctx.resolution,
                                 ctx.max_cluster, ctx.share_cost, fast, ctx.wins[i],
                                 ctx.edge_cost)  # fmt: skip
        link[:, i] = _apply_fixed(choice, ctx.fixed_links, i)
        X[:, i] = _fixed_positions(pos, ctx, i, pred, X)
        if i == r:
            # keep the seed position where the reference spectrum has no peak for a track
            X[:, r] = np.where(choice[:, None] >= 0, X[:, r], ctx.seed_pos)
    return link, X


@dataclass
class _Run:
    start: str
    link: np.ndarray
    X: np.ndarray
    g: np.ndarray
    pred_sigma: float
    stability: np.ndarray
    iterations: int
    settled: bool


def _refine(ctx: _Ctx, link, X, g, pred_sigma, max_iter: int, start: str) -> _Run:
    """Re-link each point against predictions from all the others, using each re-linked point
    at once (in order outward from the reference); stop when nothing changes or the links
    return to an earlier state. Every round is kept: where the rounds do not settle, the
    cheapest one is used and links that kept changing lose confidence."""
    r = ctx.r
    iterations = 0
    seen = {link.tobytes()}
    rounds = [(link.copy(), X.copy())]
    settled = False
    for iterations in range(1, max_iter + 1):
        if ctx.mode == "shared":
            est = _estimate_progress(X, pred_sigma)
            if est is not None:
                g = est
        pred_sigma = _prediction_spread(X, g, pred_sigma)
        before = link.copy()
        for i in ctx.order:
            loose = _shared(link)
            pred, spread, fast = _predictions(X, i, g, ctx.step, pred_sigma, r, ctx.seed_pos,
                                              loose, ctx.anchors, ctx.fast_scale)  # fmt: skip
            choice, _, pos = _assign(pred, spread, ctx.pts[i], ctx.gap, ctx.resolution,
                                     ctx.max_cluster, ctx.share_cost, fast, ctx.wins[i],
                                     ctx.edge_cost)  # fmt: skip
            link[:, i] = _apply_fixed(choice, ctx.fixed_links, i)
            X[:, i] = _fixed_positions(pos, ctx, i, pred, X)
            if i == r:
                X[:, r] = np.where(np.isfinite(X[:, r]), X[:, r], ctx.seed_pos)
        changed = int((link != before).sum())
        log.debug("%s start, iteration %d: %d links changed, spread %.4f", start, iterations,
                  changed, pred_sigma)  # fmt: skip
        rounds.append((link.copy(), X.copy()))
        key = link.tobytes()
        if changed == 0:
            settled = True
            break
        if key in seen:
            log.info("tracking (%s start): links repeat an earlier state after %d iterations",
                     start, iterations)  # fmt: skip
            break
        seen.add(key)
    else:
        log.warning("tracking (%s start) did not settle in %d iterations", start, max_iter)
    stability = np.ones(link.shape)
    if not settled:
        link, X, stability = _cheapest_round(rounds, g, pred_sigma, ctx.step, ctx.resolution,
                                             ctx.share_cost, ctx.gap, ctx.anchors,
                                             ctx.fast_scale)  # fmt: skip
    return _Run(start, link, X, g, pred_sigma, stability, iterations, settled)


def _best_run(runs: list[_Run], ctx: _Ctx):
    """The cheapest run (each costed with its own progress and the first run's spread, so a
    looser arrangement does not look cheaper for widening its own spread), and per link its
    stability within that run times the fraction of runs that agree with it."""
    if len(runs) == 1:
        b = runs[0]
        return b.link, b.X, b.g, b.pred_sigma, b.stability, b.iterations
    sigma = runs[0].pred_sigma
    costs = [_total_cost(u.link, u.X, u.g, sigma, ctx.step, ctx.resolution, ctx.share_cost,
                         ctx.gap, ctx.anchors, ctx.fast_scale) for u in runs]  # fmt: skip
    j = int(np.argmin(costs))
    b = runs[j]
    doubt = _start_doubt([u for i, u in enumerate(runs) if i != j], b, ctx)
    log.info("tracking starts: %s; kept %s; %d links differ between starts, %d doubted below "
             "0.9", ", ".join(f"{u.start} {c:.1f}{'' if u.settled else ' (unsettled)'}"
                              for u, c in zip(runs, costs, strict=True)),
             b.start, int(sum((u.link != b.link).sum() for u in runs)),
             int((doubt < 0.9).sum()))  # fmt: skip
    return b.link, b.X, b.g, b.pred_sigma, np.minimum(b.stability, doubt), b.iterations


def _track_cost(xk, lk, loose, ctx: _Ctx, g, sigma, k) -> float:
    """One track's share of `_total_cost`."""
    return (_path_cost(xk, loose, g, sigma, ctx.step, ctx.resolution,
                       _track_anchor(ctx.anchors, k), ctx.fast_scale)
            + ctx.share_cost * loose.sum() + _cost(ctx.gap) * (lk < 0).sum())  # fmt: skip


def _start_doubt(others: list[_Run], b: _Run, ctx: _Ctx) -> np.ndarray:
    """Per link, the probability that the kept run's path is right against the path another
    run found for the same track, with every other track as kept (a peak another track holds
    costs the sharing cost): 1 / (1 + exp(-(cost_other - cost_kept))) where they differ. A
    worse run as a whole may still hold a path as good as the kept one for a track."""
    doubt = np.ones(b.link.shape)
    loose_b = _shared(b.link)
    kept = {}
    for u in others:
        for k in np.nonzero((u.link != b.link).any(axis=1))[0]:
            if k not in kept:
                kept[k] = _track_cost(b.X[k], b.link[k], loose_b[k], ctx, b.g, b.pred_sigma, k)
            alt = u.link[k]
            rest = np.delete(b.link, k, axis=0)
            loose = np.array([a >= 0 and bool((rest[:, i] == a).any()) for i, a in enumerate(alt)])
            c = _track_cost(u.X[k], alt, loose, ctx, b.g, b.pred_sigma, k)
            p = 1.0 / (1.0 + np.exp(-(c - kept[k])))
            differ = alt != b.link[k]
            doubt[k, differ] = np.minimum(doubt[k, differ], p)
    return doubt


def _total_cost(link, X, g, pred_sigma, step, resolution, share_cost, gap, anchors,
                fast_scale=None) -> float:  # fmt: skip
    """The cost the rounds of refinement trade off: every track's path cost (with its anchors),
    the sharing cost of each link on a shared peak, and the cost of each point without a peak."""
    loose = _shared(link)
    total = sum(_path_cost(X[k], loose[k], g, pred_sigma, step, resolution,
                           _track_anchor(anchors, k), fast_scale)
                for k in range(len(X)))  # fmt: skip
    return float(total + share_cost * loose.sum() + _cost(gap) * (link < 0).sum())


def _cheapest_round(rounds, g, pred_sigma, step, resolution, share_cost, gap, anchors,
                    fast_scale=None):  # fmt: skip
    """Where refinement does not settle (a cycle, or the round limit), the links of the
    cheapest round (all costed with the final progress and spread), and per link the fraction
    of the rounds after the first three that agree with it. The rounds wander between
    arrangements that are each consistent in themselves (a link's own confidence is judged
    within one), so a link that changes between them is in doubt."""
    costs = [_total_cost(lk, xk, g, pred_sigma, step, resolution, share_cost, gap, anchors,
                         fast_scale) for lk, xk in rounds]  # fmt: skip
    best = int(np.argmin(costs))
    link, X = rounds[best][0].copy(), rounds[best][1].copy()
    later = rounds[min(3, len(rounds) - 1):]
    last = np.array([lk for lk, _ in later])
    stability = (last == link[None]).mean(axis=0)
    log.info("tracking: kept round %d of %d (cost %.1f; last round %.1f); %d links changed "
             "within the last %d rounds", best, len(rounds) - 1, costs[best], costs[-1],
             int((stability < 1).sum()), len(last))  # fmt: skip
    return link, X, stability


def _shared(link: np.ndarray) -> np.ndarray:
    """(tracks x points) True where a track shares its peak with another track."""
    out = np.zeros(link.shape, bool)
    for i in range(link.shape[1]):
        col = link[:, i]
        vals, counts = np.unique(col[col >= 0], return_counts=True)
        out[:, i] = np.isin(col, vals[counts > 1])
    return out


def _path_cost(
    xk: np.ndarray,
    loose: np.ndarray,
    g: np.ndarray,
    pred_sigma: float,
    step: float,
    resolution: float,
    anchor: tuple[np.ndarray, np.ndarray] | None = None,
    fast_scale: float | None = None,
    own: float = 0.0,
) -> float:
    """How far a track's path is from smooth: the summed link cost of each point against the
    interpolation between its neighbours. Points on a shared peak (``loose``) only say that the
    track is within ``resolution`` of that peak: they cost only beyond it, and they are not used
    to interpolate. ``anchor``: the track's expected positions (n x 2, NaN where none) and their
    spreads; each linked point also costs its distance from its anchor. ``own`` > 0: the error
    along the local direction of the path may be that fraction of the span (a residue's own
    progress leading or lagging the shared one), across it only the spread."""
    firm = np.isfinite(xk[:, 0]) & ~loose
    xf = np.where(firm[:, None], xk, np.nan)
    total = 0.0
    for i in np.nonzero(np.isfinite(xk[:, 0]))[0]:
        p, f, span, u = _predict_along(xf, i, g)
        if not np.isfinite(p[0]) or f < 0:
            continue
        spread = _spread(pred_sigma, f, step, span)
        res = xk[i] - p
        d = float(np.linalg.norm(res))
        if loose[i] and d > 0:
            res = res * max(0.0, d - resolution) / d
        if own > 0 and u is not None:
            along = float(res @ u)
            across = float(np.linalg.norm(res - along * u))
            chi = float(np.hypot(along / np.hypot(spread, own * span), across / spread))
        else:
            chi = float(np.linalg.norm(res)) / spread
        total += float(_cost(chi, _fast_width(xf, i, g, fast_scale) / spread))
    if anchor is not None:
        a, sa = anchor
        on = np.isfinite(xk[:, 0]) & np.isfinite(a[:, 0])
        if on.any():
            total += float(_cost(np.linalg.norm(xk[on] - a[on], axis=1) / sa[on]).sum())
    return total


def _swap_tests(X, link, g, pred_sigma, step, resolution, fixed_links, r, seed_pos, wins,
                rounds=5, anchors=None, fast_scale=None):
    """Where two tracks come together (within ``resolution``) and part again, which branch
    belongs to which track is not shown by the positions at the meeting point. For each such
    pair, the branches before and after the shared stretch are swapped if that makes the two
    paths smoother; the probability of the kept configuration (from the path costs) is the
    confidence of the links on those branches."""
    k_n, n, _ = X.shape
    conf = np.ones((k_n, n))
    fixed_points = {(k, i) for i, ks in fixed_links.items() for k in ks}
    for _ in range(rounds):
        swapped = False
        together: dict[tuple[int, int], list[int]] = {}
        for i in range(n):
            ok = np.nonzero(np.isfinite(X[:, i, 0]))[0]
            if len(ok) < 2:
                continue
            d = _pair_dist(X[ok, i], X[ok, i], wins[i, 0])
            for a, b in zip(*np.nonzero(np.triu(d < resolution, 1)), strict=True):
                together.setdefault((int(ok[a]), int(ok[b])), []).append(i)
        conf[:] = 1.0
        for (k, m), points in together.items():
            first, last = min(points), max(points)
            seeds_apart = np.linalg.norm(_wrap(seed_pos[k] - seed_pos[m], wins[r, 0])) >= resolution
            for side in (np.arange(0, first), np.arange(last + 1, n)):
                if not len(side):
                    continue
                if seeds_apart and r in side:
                    continue  # the seeds tell the two tracks apart at the reference
                if any((t, i) in fixed_points for t in (k, m) for i in side):
                    continue
                if not (np.isfinite(X[k, side, 0]).any() and np.isfinite(X[m, side, 0]).any()):
                    continue
                loose = _shared(link)
                c_keep = sum(_path_cost(X[t], loose[t], g, pred_sigma, step, resolution,
                                        _track_anchor(anchors, t), fast_scale)
                             for t in (k, m))  # fmt: skip
                Y = X[[k, m]].copy()
                Z = loose[[k, m]].copy()
                # each branch taken into the other track's frame (tracks may differ by folds)
                for i in side:
                    for a, src, dst in ((0, m, k), (1, k, m)):
                        if np.isfinite(X[src, i, 0]):
                            ref = X[dst, i] if np.isfinite(X[dst, i, 0]) else _nearest_linked(
                                X[dst], i)  # fmt: skip
                            Y[a, i] = _image(X[src, i], ref, wins[i, 0])
                        else:
                            Y[a, i] = np.nan
                Z[0, side], Z[1, side] = loose[m, side], loose[k, side]
                c_swap = sum(_path_cost(Y[t], Z[t], g, pred_sigma, step, resolution,
                                        _track_anchor(anchors, km), fast_scale)
                             for t, km in ((0, k), (1, m)))  # fmt: skip
                if c_swap < c_keep:
                    X[k, side], X[m, side] = Y[0, side], Y[1, side]
                    link[k, side], link[m, side] = link[m, side].copy(), link[k, side].copy()
                    c_keep, c_swap = c_swap, c_keep
                    swapped = True
                p_keep = 1.0 / (1.0 + np.exp(-(c_swap - c_keep)))
                for t in (k, m):
                    conf[t, side] = np.minimum(conf[t, side], p_keep)
        if not swapped:
            break
    return X, link, conf


def _orphan_chains(link: np.ndarray, pts: list[np.ndarray], reach) -> list[dict[int, int]]:
    """Unclaimed peaks linked into chains between neighbouring points ({point: peak index}).
    ``reach``: the largest step, one value or one per point (from the point before)."""
    reach = np.broadcast_to(np.asarray(reach, dtype=float), (link.shape[1],))
    n = link.shape[1]
    chains: list[dict[int, int]] = []
    open_chains: list[int] = []
    for i in range(n):
        free = np.setdiff1d(np.arange(len(pts[i])), link[:, i])
        ends = [c for c in open_chains if (i - 1) in chains[c]]
        taken = set()
        if ends and len(free):
            last = np.array([pts[i - 1][chains[c][i - 1]] for c in ends])
            d = cdist(last, pts[i][free])
            rr, cc = linear_sum_assignment(np.where(d < reach[i], d, _FORBID))
            for a, b in zip(rr, cc, strict=True):
                if d[a, b] < reach[i]:
                    chains[ends[a]][i] = int(free[b])
                    taken.add(int(free[b]))
        open_chains = [c for c in open_chains if i in chains[c]]
        for j in free:
            if int(j) not in taken:
                chains.append({i: int(j)})
                open_chains.append(len(chains) - 1)
    return chains


def _offshoots(X, link, pts, g, pred_sigma, step, resolution, share_cost, fixed_links, wins,
               unclaimed_cost=1.0, rounds=5, anchors=None, fast_scale=None):  # fmt: skip
    """Branches out of clusters (as in FuDA): unclaimed peaks that form a path next to a cluster
    are given to the cluster member whose path they continue best. A member leaving a shared
    peak saves the sharing cost, claimed peaks save ``unclaimed_cost`` each, against the change
    in path cost. The probability of the choice among the members (and of no change) is the
    confidence of the moved links. With ``fast_scale``, chains and their distance from a cluster
    may take steps as large as the fast movers' (3 widths)."""
    k_n, n, _ = X.shape
    conf = np.ones((k_n, n))
    base = max(2 * step, 2 * resolution)
    reach = np.full(n, base)
    if fast_scale is not None and np.isfinite(fast_scale):
        reach[1:] = np.maximum(base, _FAST_REACH * fast_scale * np.abs(np.diff(g)))
    fixed_points = {(k, i) for i, ks in fixed_links.items() for k in ks}
    for _ in range(rounds):
        moved = False
        loose = _shared(link)
        for chain in _orphan_chains(link, pts, reach=reach):
            P = np.array(sorted(chain))
            peaks = np.array([chain[i] for i in P])
            loose = _shared(link)
            ends = [i for i in (P[0] - 1, P[-1] + 1) if 0 <= i < n]
            cands = []
            for k in range(k_n):
                if not all(loose[k, i] or link[k, i] < 0 for i in P):
                    continue
                if any((k, i) in fixed_points for i in P):
                    continue
                near = []
                for i in ends:
                    end = P[0] if i < P[0] else P[-1]  # the chain's point next to i
                    d = np.linalg.norm(_seen(X[k, i], wins[end]) - pts[end][chain[end]])
                    limit = 3 * step + resolution
                    if fast_scale is not None and np.isfinite(fast_scale):
                        limit = max(limit, _FAST_REACH * fast_scale * abs(g[i] - g[end]))
                    if np.isfinite(X[k, i, 0]) and d < limit:
                        near.append(i)
                if near:
                    cands.append(k)
            if not cands:
                continue
            deltas = []
            for k in cands:
                ak = _track_anchor(anchors, k)
                old = _path_cost(X[k], loose[k], g, pred_sigma, step, resolution, ak, fast_scale)
                old += share_cost * loose[k, P].sum()
                xk = X[k].copy()
                lk = loose[k].copy()
                xk[P] = _frame_positions(X[k], P, peaks, pts, wins)
                lk[P] = False
                new = _path_cost(xk, lk, g, pred_sigma, step, resolution, ak, fast_scale)
                deltas.append(new - old - unclaimed_cost * len(P))
            deltas = np.array(deltas)
            best = int(np.argmin(deltas))
            if deltas[best] >= 0:
                continue
            k = cands[best]
            w = np.exp(-(deltas - deltas.min()))
            p_best = float(w[best] / (w.sum() + np.exp(deltas.min())))
            X[k, P] = _frame_positions(X[k], P, peaks, pts, wins)
            for i, j in zip(P, peaks, strict=True):
                link[k, i] = j
            conf[k, P] = p_best
            moved = True
        if not moved:
            break
    return X, link, conf


def _doubt_shared(X, link, pts, g, pred_sigma, step, resolution, share_cost, gap, r, seed_pos,
                  big_move, fast_scale, fixed_links, wins, beam=4, unclaimed_cost=1.0,
                  min_run=2):  # fmt: skip
    """Doubt for tracks held on a shared peak (or without one) while another path could continue
    them, through peaks no track explains (a binding residue leaving a static neighbour's peak:
    nAD 94 on 80's). Changes no link. For each run of at least ``min_run`` such points, the best
    other path over the run is grown from the track's last firm point (or its seed, when the
    run holds the reference), within 3 large-move widths per step (``big_move``, the end-to-end
    scale, times the progress; `_best_other_path`). Both are costed letting the residue's own
    progress lead or lag the shared one (`_OWN`): staying (path, sharing and no-peak costs)
    against the other path (its sharing costs, less a credit per unclaimed peak); the
    probability of staying is the run's confidence."""
    k_n, n, _ = X.shape
    conf = np.ones((k_n, n))
    if big_move is None or not np.isfinite(big_move):
        return conf
    fixed_points = {(k, i) for i, ks in fixed_links.items() for k in ks}
    loose = _shared(link)
    gap_cost = float(_cost(gap))
    base = max(2 * step, 2 * resolution)

    def reach(i, j):
        return max(base, 3.0 * big_move * abs(g[i] - g[j]))

    for k in range(k_n):
        weak = loose[k] | (link[k] < 0)
        i = 0
        while i < n:
            if not weak[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and weak[j + 1]:
                j += 1
            s0, e0 = i, j
            i = j + 1
            if e0 - s0 + 1 < min_run or any((k, q) in fixed_points for q in range(s0, e0 + 1)):
                continue
            if s0 <= r <= e0:
                starts = [(r, seed_pos[k], list(range(r + 1, e0 + 1))),
                          (r, seed_pos[k], list(range(r - 1, s0 - 1, -1)))]  # fmt: skip
            else:
                starts = []
                if s0 > 0 and np.isfinite(X[k, s0 - 1, 0]):
                    starts.append((s0 - 1, X[k, s0 - 1], list(range(s0, e0 + 1))))
                if e0 < n - 1 and np.isfinite(X[k, e0 + 1, 0]):
                    starts.append((e0 + 1, X[k, e0 + 1], list(range(e0, s0 - 1, -1))))
            for a, pos0, seq in starts:
                if len(seq) < min_run:
                    continue
                stay = _path_cost(X[k], loose[k], g, pred_sigma, step, resolution,
                                  fast_scale=fast_scale, own=_OWN)  # fmt: skip
                stay += share_cost * loose[k, seq].sum() + gap_cost * (link[k, seq] < 0).sum()
                alt = _best_other_path(k, a, pos0, seq, X, link, loose, pts, g, pred_sigma,
                                       step, resolution, share_cost, gap_cost, fast_scale, reach,
                                       beam, unclaimed_cost, wins)  # fmt: skip
                if alt is None:
                    continue
                p_stay = 1.0 / (1.0 + np.exp(min(stay - alt, 700.0)))
                conf[k, seq] = np.minimum(conf[k, seq], p_stay)
    return conf


def _best_other_path(k, a, pos0, seq, X, link, loose, pts, g, pred_sigma, step, resolution,
                     share_cost, gap_cost, fast_scale, reach, beam, unclaimed_cost,
                     wins):  # fmt: skip
    """The cost of the best other path for track ``k`` over the points ``seq`` (`_doubt_shared`),
    or None when none differs from the track's own. At each point the peak with the lowest link
    cost against the path's own extrapolation (along/across), plus a credit of
    ``unclaimed_cost`` for a peak no track claims and ``share_cost`` for one another track
    holds (or the track's own, if shared); grown from the ``beam`` nearest first steps."""
    n = X.shape[1]
    first = seq[0]

    def adjust(i, j):
        holders = np.nonzero(link[:, i] == j)[0]
        others = holders[holders != k]
        if not len(holders):
            return -unclaimed_cost
        if len(others):
            return share_cost
        return share_cost if loose[k, i] else 0.0

    if not len(pts[first]):
        return None
    d0 = np.linalg.norm(pts[first] - _seen(pos0, wins[first]), axis=1)
    order = [j for j in np.argsort(d0)[:beam] if d0[j] < reach(first, a)]
    best = None
    for j0 in order:
        xk = np.full((n, 2), np.nan)
        xk[a] = pos0
        xk[first] = _same_fold(pts[first][j0], pos0, wins[first])
        chosen = {first: int(j0)}
        extra, last = adjust(first, int(j0)), first
        for i in seq[1:]:
            p, f, span, u = _predict_along(xk, i, g)
            if not len(pts[i]) or not np.isfinite(p[0]):
                continue
            sp = _spread(pred_sigma, f, step, span)
            res = pts[i] - _seen(p, wins[i])
            if u is not None:
                along = res @ u
                across = np.linalg.norm(res - np.outer(along, u), axis=1)
                chi = np.hypot(along / np.hypot(sp, _OWN * span), across / sp)
            else:
                chi = np.linalg.norm(res, axis=1) / sp
            ok = np.linalg.norm(pts[i] - _seen(xk[last], wins[i]), axis=1) < reach(i, last)
            if not ok.any():
                continue
            score = _cost(chi) + np.array([adjust(i, j) for j in range(len(pts[i]))])
            score = np.where(ok & (_cost(chi) < gap_cost), score, np.inf)
            if not np.isfinite(score).any():
                continue
            jj = int(np.argmin(score))
            xk[i] = _same_fold(pts[i][jj], p, wins[i])
            chosen[i] = jj
            extra += adjust(i, jj)
            last = i
        if all(chosen.get(i, -1) == link[k, i] for i in seq):
            continue  # the same as staying
        path = X[k].copy()
        lk = loose[k].copy()
        for i in seq:
            path[i] = xk[i]
            lk[i] = False
        cost = _path_cost(path, lk, g, pred_sigma, step, resolution, fast_scale=fast_scale,
                          own=_OWN)  # fmt: skip
        cost += extra + gap_cost * (len(seq) - len(chosen))
        if best is None or cost < best:
            best = float(cost)
    return best


def _leftover_tracks(link, pts, tables, peaklists, step, resolution, first_track, min_left,
                     wins, r):  # fmt: skip
    """Runs of peaks no track claims, linked between neighbouring points, as extra tracks:
    (link rows, positions tracks x points x 2). The runs are linked by plain distance, so they
    do not cross the window edge: ``fold_rel`` is 0 at points with the reference's spectral
    width when the run includes the reference ``r``, else NA."""
    n = link.shape[1]
    need = min_left or max(3, (n + 1) // 2)
    chains = [c for c in _orphan_chains(link, pts, reach=max(2 * step, 2 * resolution))
              if len(c) >= need]  # fmt: skip
    rows = []
    X = np.full((len(chains), n, 2), np.nan)
    obs = [observed_x(t).to_numpy(float) for t in tables]
    for t, chain in enumerate(chains):
        k = first_track + t
        P = sorted(chain)
        X[t, P] = _frame_positions(X[t], P, [chain[i] for i in P], pts, wins)
        for i, s in enumerate(peaklists):
            row = {"track": k, "label": None, "peaklist": s, "point": i, "pred_h": np.nan,
                   "pred_x": np.nan, "cluster": pd.NA, "confidence": np.nan,
                   "confidence_link": np.nan}  # fmt: skip
            if i in chain:
                tt = tables[i].iloc[chain[i]]
                same = np.isfinite(wins[i, 0]) and abs(wins[i, 0] - wins[r, 0]) <= 1e-3 * wins[r, 0]
                row.update(peak=int(tt["peak"]), ppm_h=tt["ppm_h"], ppm_x=obs[i][chain[i]],
                           fold_x=pd.NA, fold_rel=0 if same and r in chain else pd.NA,
                           intensity=tt["intensity"], source="leftover")  # fmt: skip
            else:
                row.update(peak=pd.NA, ppm_h=np.nan, ppm_x=np.nan, fold_x=pd.NA, fold_rel=pd.NA,
                           intensity=np.nan, source="gap")  # fmt: skip
            rows.append(row)
    return pd.DataFrame(rows), X


def _ridge_flags(links: pd.DataFrame, tables, peaklists) -> pd.Series:
    """Per link, the picker's possible-t1-ridge flag of its peak (False without one, or when
    the peaks were not flagged)."""
    flags = {}
    for i, t in enumerate(tables):
        if "ridge" in t.columns:
            for p, f in zip(t["peak"], t["ridge"], strict=True):
                flags[(i, int(p))] = bool(f)
    return pd.Series([flags.get((int(pt), int(pe)), False) if pd.notna(pe) else False
                      for pt, pe in zip(links["point"], links["peak"], strict=True)],
                     index=links.index, dtype=bool)  # fmt: skip


# side-chain NH2 (Asn, Gln): two protons on one nitrogen. Assumed windows, not fitted: the
# region, the largest 15N difference of the two protons' peaks, their 1H separation (ABD1 + cAD
# same-15N leftover pairs: mostly 0.56-0.80 ppm; FimH more spread)
_NH2_N, _NH2_H, _NH2_SAME_N, _NH2_DH = (104.0, 118.0), (6.3, 8.2), 0.15, (0.3, 1.2)
# NHD isotopomer (D2O in the buffer): the peak of an NH2 proton whose partner is D, at the same
# 1H and upfield in 15N (FimH: -0.52 ppm, ABD1 -0.57, nAD -0.53), weaker
_NHD_H, _NHD_DX = 0.02, (-0.8, -0.4)


def _leftover_kinds(tracks: pd.DataFrame, links: pd.DataFrame, scale: float) -> pd.DataFrame:
    """``kind`` and ``pair`` for leftover tracks: "NH2" for two tracks that look like one
    side-chain NH2 (Asn/Gln) through the series (same 15N within 0.15 ppm, 1H 0.3-1.2 ppm
    apart, in the NH2 region, at three quarters or more of the points where both have a peak;
    paired one to one, closest 15N first), with ``pair`` the other track; "NHD" for one that
    follows an NH2-region track at the same 1H (within 0.02 ppm), 0.4-0.8 ppm upfield in 15N
    and weaker (the isotopomer with the other proton replaced by D), with ``pair`` that track
    (found first, so two NHD peaks of one group are not taken for an NH2 pair); "ridge" for
    one whose peaks are mostly flagged as possible t1 ridges by the picker."""
    tracks = tracks.copy()
    tracks["kind"] = ""
    tracks["pair"] = pd.array([pd.NA] * len(tracks), dtype="Int64")
    left = links[links["source"] == "leftover"]
    if left.empty:
        return tracks
    if "ridge" in left.columns:
        ridge = left.groupby("track")["ridge"].mean()
        for t, frac in ridge.items():
            if frac > 0.5:
                tracks.loc[tracks["track"] == t, "kind"] = "ridge"
    # tracks x points arrays (NaN where a track has no value); `has`: the track has a row there
    ids_all = np.array(sorted(left["track"].unique()), dtype=int)
    row = {t: j for j, t in enumerate(ids_all)}
    n = int(left["point"].max()) + 1
    H, X, A = (np.full((len(ids_all), n), np.nan) for _ in range(3))
    has = np.zeros((len(ids_all), n), bool)
    tj = left["track"].map(row).to_numpy(int)
    pj = left["point"].to_numpy(int)
    has[tj, pj] = True
    H[tj, pj] = left["ppm_h"].to_numpy(float)
    X[tj, pj] = left["ppm_x"].to_numpy(float)
    A[tj, pj] = np.abs(left["intensity"].to_numpy(float))
    with np.errstate(invalid="ignore"):
        inside = (X >= _NH2_N[0]) & (X <= _NH2_N[1]) & (H >= _NH2_H[0]) & (H <= _NH2_H[1])
        region = (inside & has).sum(1) > 0.5 * has.sum(1)
        common = has[:, None, :] & has[None, :, :]  # [b, a, point]
        n_common = common.sum(2)
        enough = (n_common >= 3) & ~np.eye(len(ids_all), dtype=bool)

        # NHD: a weaker track (b) at the same 1H, upfield in 15N, of an NH2-region track (a)
        dh = np.abs(H[:, None] - H[None, :])
        dx = X[:, None] - X[None, :]
        ok = (common & (dh < _NHD_H) & (dx >= _NHD_DX[0]) & (dx <= _NHD_DX[1])
              & (A[:, None] < A[None, :]))  # fmt: skip
        hit = enough & region[None, :] & (ok.sum(2) >= 0.75 * np.maximum(n_common, 1))
    nhd = []
    for bi, ai in zip(*np.nonzero(hit), strict=True):
        med = float(np.nanmedian(np.where(common[bi, ai], dx[bi, ai], np.nan)))
        nhd.append((abs(med - np.mean(_NHD_DX)), int(ids_all[bi]), int(ids_all[ai])))
    is_nhd, parents = set(), set()
    for _, b, a in sorted(nhd):
        if b in is_nhd or b in parents or a in is_nhd or a in parents:
            continue
        is_nhd.add(b)
        parents.add(a)
        sel = tracks["track"] == b
        tracks.loc[sel, "kind"] = "NHD"
        tracks.loc[sel, "pair"] = a

    # NH2 pairs among the rest: same 15N, 1H apart, the first (lower id) in the NH2 region
    with np.errstate(invalid="ignore"):
        adx = np.abs(dx)
        ok = common & (adx < _NH2_SAME_N) & (dh >= _NH2_DH[0]) & (dh <= _NH2_DH[1])
        pair = enough & region[:, None] & (ok.sum(2) >= 0.75 * np.maximum(n_common, 1))
    free = ~np.isin(ids_all, list(is_nhd))
    pair &= np.triu(np.ones_like(pair), 1) & free[:, None] & free[None, :]
    cands = []
    for ai, bi in zip(*np.nonzero(pair), strict=True):
        med = float(np.nanmedian(np.where(common[ai, bi], adx[ai, bi], np.nan)))
        cands.append((med, int(ids_all[ai]), int(ids_all[bi])))
    used: set[int] = set()
    for _, a, b in sorted(cands):
        if a in used or b in used:
            continue
        used |= {a, b}
        for t, other in ((a, b), (b, a)):
            sel = tracks["track"] == t
            tracks.loc[sel, "kind"] = "NH2"
            tracks.loc[sel, "pair"] = other
    return tracks


def _nhd_doubt(links: pd.DataFrame, tracks: pd.DataFrame, r: int, cap: float = 0.5) -> pd.DataFrame:
    """Seeded links on a peak that looks like the NHD isotopomer of a side-chain NH2 (same 1H
    within 0.02 ppm as a peak of an "NH2" leftover track at that point, 0.4-0.8 ppm upfield in
    15N, and no stronger than twice the series' own NHD/NH2 intensity ratio, from its "NHD"
    tracks; none without them): ``nhd`` True, and confidence at most ``cap`` there and outward
    from the reference (the track may have followed a side chain's minor peak). The ratio
    keeps backbone peaks that merely sit there out (FimH 114: under an NH2 peak only 1.3-1.5
    times stronger, where FimH's NHD peaks are 0.15 of theirs)."""
    links = links.copy()
    links["nhd"] = False
    nh2 = set(tracks.loc[tracks["kind"] == "NH2", "track"])
    pairs = tracks[tracks["kind"] == "NHD"]
    if not nh2 or pairs.empty:
        return links
    inten = links.set_index(["track", "point"])["intensity"].abs()
    ratios = []
    for t, parent in zip(pairs["track"], pairs["pair"], strict=True):
        a, b = inten.xs(int(t), level="track"), inten.xs(int(parent), level="track")
        q = (a / b).replace([np.inf, -np.inf], np.nan).dropna()
        ratios.extend(q.tolist())
    if not ratios:
        return links
    limit = 2.0 * float(np.median(ratios))
    parent = links[links["track"].isin(nh2) & links["peak"].notna()]
    seeded = links["label"].notna() & links["peak"].notna()
    for i, grp in parent.groupby("point"):
        sel = seeded & (links["point"] == i)
        if not sel.any():
            continue
        h, x = links.loc[sel, "ppm_h"].to_numpy(), links.loc[sel, "ppm_x"].to_numpy()
        amp = links.loc[sel, "intensity"].abs().to_numpy()
        hit = np.zeros(len(h), bool)
        for q in grp.itertuples():
            dx = x - q.ppm_x
            hit |= ((np.abs(h - q.ppm_h) < _NHD_H) & (dx >= _NHD_DX[0]) & (dx <= _NHD_DX[1])
                    & (amp < limit * abs(q.intensity)))  # fmt: skip
        links.loc[links.index[sel][hit], "nhd"] = True
    for k in links.loc[links["nhd"], "track"].unique():
        rows = links[links["track"] == k].sort_values("point")
        pts_hit = rows.loc[rows["nhd"], "point"]
        for i in pts_hit:
            outward = rows["point"] >= i if i >= r else rows["point"] <= i
            idx = rows.index[outward.to_numpy()]
            links.loc[idx, "confidence"] = np.minimum(links.loc[idx, "confidence"], cap)
    return links


_PEAK_SOURCES = ("picked", "repicked", "cluster", "fixed")


def _intensity_doubt(links: pd.DataFrame, r: int, weak_fraction: float = 0.25,
                     weak_cap: float = 0.3, min_spread: float = 0.1) -> pd.DataFrame:  # fmt: skip
    """Doubt from peak intensities; changes no link, lowers ``confidence`` (before it is carried
    outward from the reference).

    - A weak link: a peak below ``weak_fraction`` of the upper quartile of the track's peak
      intensities (each scaled by its spectrum's median tracked peak; at least 3 peaks) caps
      the link at ``weak_cap``. Below 0.15 of the track's median, 12 of 13 links on the four
      test series were wrong (FimH 9 sent to weak peaks 2 ppm away below 298K, FimH 100); the
      upper quartile also catches a track that went to weak peaks at most of its points (FimH
      WT + mannose 3, Oct 2026), and 0.25 of it cuts about where 0.15 of the median did.
    - A shared peak that loses a member: over a run of points where a track's peak is shared,
      the peak's intensity, relative to the point of the run nearest the reference and to how
      the series' unshared peaks change between the same points (median of their log ratios,
      spread from their 10-90% range), is compared with all members staying (no change) and
      with one of the m members leaving ((m-1)/m); the probability of staying caps the link.
      It cannot tell which member left, so every member is doubted (nAD 4/90: the shared peak
      loses about half its intensity from ratio 3.1, where 90 leaves it unpicked)."""
    links = links.copy()
    conf = links["confidence"].to_numpy(dtype=float).copy()
    has_peak = links["peak"].notna().to_numpy() & links["source"].isin(_PEAK_SOURCES).to_numpy()
    inten = links["intensity"].abs().to_numpy(dtype=float)
    track = links["track"].to_numpy()
    point = links["point"].to_numpy()

    # weak links, on intensities scaled by each spectrum's median tracked peak (spectra of a
    # series can differ several-fold overall: FimH 283K is about a quarter of 288K)
    level = pd.Series(inten[has_peak]).groupby(point[has_peak]).median()
    rel = inten / pd.Series(point).map(level).to_numpy(dtype=float)
    for _, idx in links[has_peak].groupby("track").groups.items():
        ii = links.index.get_indexer(idx)
        vals = rel[ii]
        if np.isfinite(vals).sum() < 3:
            continue
        weak = vals < weak_fraction * np.nanpercentile(vals, 75)
        conf[ii[weak]] = np.minimum(conf[ii[weak]], weak_cap)

    # shared peaks losing a member
    shared = has_peak & (links["source"] == "cluster").to_numpy()
    static = has_peak & ~shared & (links["source"] == "picked").to_numpy() & (conf > 0.9)
    st = pd.DataFrame({"track": track[static], "point": point[static],
                       "logi": np.log(np.where(inten[static] > 0, inten[static], np.nan))})
    st = st.pivot_table(index="track", columns="point", values="logi")
    cache: dict[tuple[int, int], tuple[float, float] | None] = {}

    def trend(b: int, i: int):
        if (b, i) not in cache:
            if b in st.columns and i in st.columns:
                d = (st[i] - st[b]).dropna()
            else:
                d = pd.Series(dtype=float)
            # spread from the 10-90% range (as a normal's), so broadening binders count as
            # ordinary variation rather than as a member leaving
            spread = float(d.quantile(0.9) - d.quantile(0.1)) / 2.563 if len(d) else 0.0
            cache[b, i] = None if len(d) < 5 else (float(d.median()), max(min_spread, spread))
        return cache[b, i]

    key = pd.Series(list(zip(links["peaklist"], links["peak"], strict=True)), index=links.index)
    members = key[has_peak].map(key[has_peak].value_counts())
    rows = {(t, p): j for j, (t, p) in enumerate(zip(track, point, strict=True))}
    for k in np.unique(track[shared]):
        pts_k = sorted(p for p in point[(track == k) & shared])
        runs, cur = [], [pts_k[0]]
        for p in pts_k[1:]:
            if p == cur[-1] + 1:
                cur.append(p)
            else:
                runs.append(cur)
                cur = [p]
        runs.append(cur)
        for run in runs:
            b = min(run, key=lambda p: abs(p - r))
            jb = rows[(k, b)]
            m = int(members.get(links.index[jb], 1))
            if m < 2 or not inten[jb] > 0:
                continue
            for p in run:
                j = rows[(k, p)]
                t = trend(b, p) if p != b else None
                if t is None or not inten[j] > 0:
                    continue
                x = np.log(inten[j] / inten[jb]) - t[0]
                if x >= 0:
                    continue
                mu = np.log((m - 1) / m)
                z0, z1 = x / t[1], (x - mu) / t[1]
                p_stay = 1.0 / (1.0 + np.exp(np.clip(0.5 * (z0 * z0 - z1 * z1), -700, 700)))
                conf[j] = min(conf[j], p_stay)
    links["confidence"] = conf
    return links


def _fold_doubt(links: pd.DataFrame, frame_known, widths, r: int, cap: float) -> pd.DataFrame:
    """In a series of mixed spectral widths, a track whose seed's fold is unknown may have taken
    the wrong image at points whose width differs from the reference's: confidence at most
    ``cap`` there (carried outward afterwards)."""
    links = links.copy()
    unknown = [k for k, f in enumerate(frame_known) if not f]
    if not unknown or not np.isfinite(widths[r]):
        return links
    w = np.asarray(widths, dtype=float)
    differ = np.nonzero(np.isfinite(w) & (np.abs(w - w[r]) > 1e-3 * w[r]))[0]
    sel = links["track"].isin(unknown) & links["point"].isin(differ)
    links.loc[sel, "confidence"] = np.minimum(links.loc[sel, "confidence"], cap)
    return links


def _carry_doubt(links: pd.DataFrame, r: int) -> pd.DataFrame:
    """A track's identity is only as sure as its least sure link between the reference and the
    point: ``confidence_link`` keeps each link's own confidence, ``confidence`` becomes the
    lowest one from the reference out to the point, starting afresh at a fixed link. (On the
    FimH series every link that was
    wrong with confidence above 0.9 lay on a track with a doubtful link or a shared peak
    somewhere, most often between it and the reference.)"""
    links = links.copy()
    links["confidence_link"] = links["confidence"]
    out = links["confidence"].to_numpy(dtype=float).copy()
    for _, idx in links.groupby("track").groups.items():
        rows = links.loc[idx].sort_values("point")  # one row per point of the series
        conf = rows["confidence_link"].to_numpy(dtype=float)
        fixed = (rows["source"] == "fixed").to_numpy() if "source" in rows else np.zeros(len(conf))
        carried = conf.copy()
        for side in (range(r, len(conf)), range(r, -1, -1)):  # outward from the reference
            run = 1.0
            for j in side:
                # a fixed (user-confirmed) link vouches for the track's identity from there on
                run = 1.0 if fixed[j] else np.fmin(run, conf[j])
                carried[j] = run
        out[rows.index] = carried
    links["confidence"] = out
    return links


def _end_to_end_scale(pts: list[np.ndarray], quantile: float = 0.99) -> float | None:
    """The large end-to-end moves of a series without assignments: a high percentile of the
    optimal-pairing distances between the first and last points' peaks (the median residue
    barely moves; the very largest pairings are wrong both ways, so not the maximum)."""
    if len(pts) < 2 or not len(pts[0]) or not len(pts[-1]):
        return None
    d = cdist(pts[0], pts[-1])
    ri, ci = linear_sum_assignment(d)
    return float(np.quantile(d[ri, ci], quantile))


def _typical_step(pts: list[np.ndarray], r: int) -> float:
    steps = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if len(a) and len(b):
            d = cdist(a, b)
            ri, ci = linear_sum_assignment(d)
            steps.append(np.median(d[ri, ci]))
    return float(np.median(steps)) if steps else 0.05


def _prediction_spread(X: np.ndarray, g: np.ndarray, current: float) -> float:
    """Spread of interior predictions from both neighbours (robust; floored at 0.001 ppm)."""
    res = []
    n = X.shape[1]
    for i in range(1, n - 1):
        both = np.isfinite(X[:, i - 1, 0]) & np.isfinite(X[:, i, 0]) & np.isfinite(X[:, i + 1, 0])
        if not both.any():
            continue
        span = g[i + 1] - g[i - 1]
        w = 0.5 if span == 0 else (g[i] - g[i - 1]) / span
        p = X[both, i - 1] + w * (X[both, i + 1] - X[both, i - 1])
        res.append(np.linalg.norm(p - X[both, i], axis=1))
    if not res:
        return current
    r = np.concatenate(res)
    # median of the length of a 2D Gaussian error is 1.177 sigma
    return float(max(np.median(r) / 1.177, 1e-3))


def _predict_loose(xk: np.ndarray, loose: np.ndarray, i: int, g: np.ndarray):
    """Like `_predict`, but where the points it would use (the nearest on either side, or the
    two nearest on one side when extrapolating) include one on a shared peak (whose position
    says little about this track), from the track's own unshared points: a quadratic in ``g``
    through them (a line with three or fewer)."""
    p, f, span = _predict(xk, i, g)
    if loose is None or not np.isfinite(p[0]) or f < 0:
        return p, f, span
    linked = np.nonzero(np.isfinite(xk[:, 0]))[0]
    linked = linked[linked != i]
    before, after = linked[linked < i], linked[linked > i]
    if len(before) and len(after):
        used = [before[-1], after[0]]
    else:  # extrapolation: the two nearest points on the one side
        used = list((before[::-1] if len(before) else after)[:2])
    if not any(loose[j] for j in used):
        return p, f, span
    firm = linked[~loose[linked]]
    if len(firm) < 2:
        return p, f, span
    # a quadratic needs three distinct progress values (estimated progress can repeat a value)
    distinct = len(np.unique(g[firm]))
    if distinct < 2:
        return p, f, span
    deg = 2 if len(firm) > 3 and distinct >= 3 else 1
    coef = [np.polyfit(g[firm], xk[firm, d], deg) for d in (0, 1)]
    q = np.array([np.polyval(c, g[i]) for c in coef])
    reach = float(np.min(np.abs(firm - i)))
    return q, 1.5 + 0.5 * max(0.0, reach - 1), float(np.linalg.norm(q - xk[firm[np.argmin(
        np.abs(firm - i))]]))  # fmt: skip


def _predictions(X, i, g, step, pred_sigma, r, seed_pos, loose=None, anchors=None,
                 fast_scale=None):  # fmt: skip
    """Prediction, spread and fast-mover width per track at point ``i``: from the track's own
    linked points, with its anchors (if any) standing in where it is not linked, and combined
    with its anchor at ``i`` (inverse-variance)."""
    k_n = X.shape[0]
    pred = np.full((k_n, 2), np.nan)
    spread = np.full(k_n, np.nan)
    fast = np.full(k_n, np.nan)
    for k in range(k_n):
        lk = None if loose is None else loose[k]
        if i == r:  # at the reference, the seed is where the peak is
            p, f, span = seed_pos[k], 1.0, 0.0
        else:
            p, f, span = _predict_loose(X[k], lk, i, g)
        s = _spread(pred_sigma, f, step, span)
        if anchors is not None and i != r:
            a, sa = anchors[0][k], anchors[1][k]
            stand_in = ~np.isfinite(X[k, :, 0]) & np.isfinite(a[:, 0])
            stand_in[i] = False
            if stand_in.any():
                xa = np.where(stand_in[:, None], a, X[k])
                pa, fa, spa = _predict_loose(xa, lk, i, g)
                if np.isfinite(pa[0]) and not (np.isfinite(p[0]) and np.allclose(pa, p)):
                    p = pa
                    s = float(np.hypot(_spread(pred_sigma, fa, step, spa), np.max(sa[stand_in])))
            if np.isfinite(a[i, 0]):
                if np.isfinite(p[0]) and np.isfinite(s):
                    w, wa = 1.0 / s**2, 1.0 / sa[i] ** 2
                    p = (w * p + wa * a[i]) / (w + wa)
                    s = float(1.0 / np.sqrt(w + wa))
                else:
                    p, s = a[i].copy(), float(sa[i])
        pred[k], spread[k] = p, s
        if i != r:
            fast[k] = _fast_width(X[k], i, g, fast_scale)
    return pred, spread, fast


def _anchor_arrays(anchors, default_spread, labels, peaklists, tables, scale, seed_pos, wins,
                   frame_known):  # fmt: skip
    """(positions, spreads): tracks x points (x 2) arrays of expected positions in combined-shift
    coordinates (NaN where none), matched to the tracks by label; None without anchors.
    Anchors are true shifts, as are the frames of tracks with known folds; for the others an
    anchor is taken at its image nearest the track's seed."""
    if anchors is None or not len(anchors):
        return None
    k_n, n = len(labels), len(peaklists)
    A = np.full((k_n, n, 2), np.nan)
    SA = np.full((k_n, n), np.nan)
    track_of = {lab: k for k, lab in enumerate(labels) if isinstance(lab, str)}
    unmatched = set()
    for row in anchors.itertuples(index=False):
        k = track_of.get(row.label)
        if k is None:
            unmatched.add(row.label)
            continue
        if row.peaklist not in peaklists:
            raise ValueError(
                f"anchor for {row.label} at {row.peaklist}, which is not in the series"
            )
        i = peaklists.index(row.peaklist)
        a = np.array([float(row.ppm_h), float(row.ppm_x) / scale])
        A[k, i] = a if frame_known[k] else _image(a, seed_pos[k], wins[i, 0])
        sp = getattr(row, "spread", np.nan)
        SA[k, i] = sp if pd.notna(sp) and sp > 0 else default_spread
    if unmatched:
        log.warning("%d anchors have labels that no track carries (e.g. %s)", len(unmatched),
                    sorted(map(str, unmatched))[0])  # fmt: skip
    return A, SA


def _track_anchor(anchors, k):
    return None if anchors is None else (anchors[0][k], anchors[1][k])


@renamed_kwargs(sample="peaklist")
def anchors_from_template(
    seeds: pd.DataFrame,
    template_start: pd.DataFrame,
    template_end: pd.DataFrame,
    peaklist: str,
    factor: float = 1.0,
    spread: float = 0.03,
    mapping: Residues | None = None,
    sites: Iterable[float] = (),
    site_width: float = 4,
    site_factor: float = 4.0,
) -> pd.DataFrame:
    """Anchors from a related series (optional mode): the expected position of each seed at
    ``peaklist`` is its own position plus ``factor`` times the change of the same residue between
    two lists of the template (e.g. the free and bound lists of an isolated domain, a construct
    with a flexible linker, a mutant). Only the change is used, so referencing offsets between
    the datasets cancel. ``factor`` scales the change (e.g. for a different degree of
    saturation); ``spread`` (combined ppm) is how well the template is expected to predict.

    ``mapping`` renumbers the template into the seeds' numbering (residues it leaves out get no
    anchor); ``sites`` are where the seeds' construct differs from the template's (mutations,
    template ends the seeds' construct continues past, e.g. 100.5 for nAD 1-100 in cnAD 1-134;
    junctions of ``mapping`` are added): anchors within ``site_width`` of one get
    ``site_factor`` times the spread (`nmrtools.sites`).

    Whether a template fits is a property of the system, not of the method: check it on peaks
    assigned in both (the GCN4 cAD/cnAD comparison in docs/TRACKER.md)."""
    sites = list(sites) + mapping_sites(mapping, template_start["resid"].dropna().astype(int))
    template_start = map_residues(template_start, mapping)
    template_end = map_residues(template_end, mapping)
    a = seeds.dropna(subset=["label"]).drop_duplicates("label", keep=False).set_index("label")
    t0 = template_start.dropna(subset=["label"]).drop_duplicates("label", keep=False)
    t1 = template_end.dropna(subset=["label"]).drop_duplicates("label", keep=False)
    t0, t1 = t0.set_index("label"), t1.set_index("label")
    common = a.index.intersection(t0.index).intersection(t1.index)
    d = t1.loc[common, ["ppm_h", "ppm_x"]] - t0.loc[common, ["ppm_h", "ppm_x"]]
    exp = a.loc[common, ["ppm_h", "ppm_x"]] + factor * d
    out = exp.reset_index()
    out.insert(1, "peaklist", peaklist)
    resid = a.loc[common, "resid"].astype(int).to_numpy()
    near = site_factors(resid, sites, site_width, site_factor)
    out["spread"] = [spread * near[int(r)] for r in resid]
    return out


def _fixed_links(fixed, peaklists, tables) -> dict[int, dict[int, int]]:
    """{point: {track: peak index}} from a table of fixed links (track, peaklist, peak)."""
    out: dict[int, dict[int, int]] = {}
    if fixed is None:
        return out
    for row in fixed.itertuples(index=False):
        i = peaklists.index(row.peaklist)
        where = np.nonzero(tables[i]["peak"].to_numpy() == row.peak)[0]
        if not len(where):
            raise KeyError(f"no peak {row.peak} in {row.peaklist}")
        out.setdefault(i, {})[int(row.track)] = int(where[0])
    return out


def _apply_fixed(choice: np.ndarray, fixed_links, i: int) -> np.ndarray:
    for k, j in fixed_links.get(i, {}).items():
        choice[k] = j
    return choice


def _fixed_positions(pos: np.ndarray, ctx, i: int, pred, X) -> np.ndarray:
    """Positions for ``X[:, i]``: those the assignment chose, with fixed links placed at the
    fold of the prediction."""
    out = pos.copy()
    for k, j in ctx.fixed_links.get(i, {}).items():
        out[k] = _placed(k, j, ctx.pts[i], ctx.wins[i], pred[k], X, i)
    return out


def _build_links(X, link, g, step, pred_sigma, r, seed_pos, pts, tables, peaklists, labels,
                 scale, gap, fixed_links, spectra, repick_threshold, windows, frame_known,
                 ref_fold, anchors=None, fast_scale=None,
                 edge_cost=_EDGE) -> pd.DataFrame:  # fmt: skip
    """The links table. Positions are as seen in each spectrum (a prediction is folded into
    the window); ``fold_x`` is the number of spectral widths to the true shift, where the
    track's frame is absolute (``frame_known``); ``fold_rel`` is the fold relative to the
    track's at the reference ``r`` (``ref_fold``, in the track's frame), at points with the
    reference's spectral width."""
    k_n, n = link.shape
    f0 = ref_fold
    sw_r = windows[r][0]
    noise = {}
    if spectra:
        for s in peaklists:
            if s in spectra:
                noise[s] = estimate_noise(spectra[s])
    rows = []
    for i, s in enumerate(peaklists):
        sw, top = windows[i]
        obs = observed_x(tables[i]).to_numpy(float)
        pred, spread, fast = _predictions(X, i, g, step, pred_sigma, r, seed_pos,
                                          anchors=anchors, fast_scale=fast_scale)  # fmt: skip
        win = (sw / scale, top / scale)
        if len(pts[i]):
            costs = _link_costs(pred, pts[i], spread, win, (fast / spread)[:, None],
                                edge_cost)[0]  # fmt: skip
        else:
            costs = np.zeros((k_n, 0))
        # the prediction as seen in this spectrum, and its fold
        px_seen, px_fold = pred[:, 1] * scale, np.zeros(k_n)
        if np.isfinite(sw):
            ok = np.isfinite(px_seen)
            px_seen[ok], px_fold[ok] = fold_shift(px_seen[ok], top, sw)
        users: dict[int, list[int]] = {}
        for k in range(k_n):
            if link[k, i] >= 0:
                users.setdefault(int(link[k, i]), []).append(k)
        same_width = np.isfinite(sw) and np.isfinite(sw_r) and abs(sw - sw_r) <= 1e-3 * sw_r
        for k in range(k_n):
            j = int(link[k, i])
            row = {"track": k, "label": labels[k], "peaklist": s, "point": i,
                   "pred_h": pred[k, 0], "pred_x": px_seen[k]}  # fmt: skip
            frame_fold = pd.NA  # the fold in the track's frame
            if j >= 0:
                t = tables[i].iloc[j]
                shared = len(users[j]) > 1
                is_fixed = k in fixed_links.get(i, {})
                if np.isfinite(sw) and np.isfinite(X[k, i, 0]):
                    frame_fold = int(round((X[k, i, 1] * scale - obs[j]) / sw))
                row.update(peak=int(t["peak"]), ppm_h=t["ppm_h"], ppm_x=obs[j],
                           intensity=t["intensity"],
                           source="fixed" if is_fixed else "cluster" if shared else "picked",
                           cluster=min(users[j]) if shared else pd.NA,
                           confidence=(1.0 if is_fixed
                                       else _confidence(costs[k], j, gap)))  # fmt: skip
            else:
                seen = np.array([pred[k, 0], px_seen[k] / scale])
                row.update(_fill_gap(seen, spread[k], costs[k], s, spectra, noise, scale,
                                     repick_threshold, gap, tables[i]))  # fmt: skip
                if np.isfinite(sw) and np.isfinite(px_seen[k]):
                    frame_fold = int(px_fold[k])
            known_here = frame_fold is not pd.NA
            row["fold_x"] = frame_fold if known_here and frame_known[k] else pd.NA
            row["fold_rel"] = frame_fold - f0[k] if known_here and same_width else pd.NA
            rows.append(row)
    links = pd.DataFrame(rows)
    for c in ("peak", "cluster", "fold_x", "fold_rel"):
        links[c] = links[c].astype("Int64")
    return links


def _fill_gap(pred, spread, costs, s, spectra, noise, scale, threshold, gap, table) -> dict:
    """A link without a peak: re-picked near the prediction (``pred``: as seen in the spectrum,
    combined coordinates; ``costs``: the track's link costs to the point's peaks), else a
    placeholder there, else a gap."""
    ph, px = pred[0], pred[1] * scale
    gap_conf = _confidence(costs, -1, gap) if np.isfinite(ph) else np.nan
    out = {"peak": pd.NA, "ppm_h": ph, "ppm_x": px, "intensity": np.nan, "source": "gap",
           "cluster": pd.NA, "confidence": gap_conf}  # fmt: skip
    if not spectra or s not in spectra or not np.isfinite(ph):
        return out
    spec, nz = spectra[s], noise[s]
    radius = max(3 * spread, 1e-3)
    sign = np.sign(np.nanmedian(table["intensity"])) if len(table) else 1.0
    sign = sign if sign != 0 else 1.0
    found = pick_near(spec, ph, px, radius, radius * scale, threshold, nz, sign=sign)
    if len(found):
        best = found.iloc[0]
        chi = best["distance"] * radius / spread
        conf = float(np.exp(-_cost(chi))) * min(1.0, best["snr"] / 5.0)
        out.update(ppm_h=best["ppm_h"], ppm_x=best["ppm_x"], intensity=best["intensity"],
                   source="repicked", confidence=conf)  # fmt: skip
    else:
        out.update(intensity=float(value_at(spec, ph, px, nz.offset)), source="placeholder")
    return out


def _summarise(
    links: pd.DataFrame, X: np.ndarray, g: np.ndarray, labels, peaklists
) -> pd.DataFrame:
    rows = []
    for k, grp in links.groupby("track", sort=True):
        counts = grp["source"].value_counts()
        xk = X[k]
        linked = np.nonzero(np.isfinite(xk[:, 0]))[0]
        shift = curvature = off = np.nan
        if len(linked) >= 2:
            a, b = xk[linked[0]], xk[linked[-1]]
            v = b - a
            shift = float(np.linalg.norm(v))
            if shift > 0:
                u = v / shift
                d = xk[linked] - a
                along = d @ u
                side = np.linalg.norm(d - np.outer(along, u), axis=1)
                curvature = float(side.max() / shift)
                gl = g[linked]
                span = gl[-1] - gl[0]
                if span > 0:
                    off = float(np.max(np.abs(along / shift - (gl - gl[0]) / span)))
        row = {"track": k, "label": labels[k], "shift": shift, "curvature": curvature,
               "off_progress": off}  # fmt: skip
        for src in SOURCES:
            row[src] = int(counts.get(src, 0))
        rows.append(row)
    return pd.DataFrame(rows)
