# SPDX-License-Identifier: GPL-3.0-or-later
"""Hydrogen-deuterium exchange measured by NMR: acquisition times, decay fits, protection and
fractionation factors.

A protein with protonated amides is put into D2O, or an H2O/D2O mixture of D fraction ``x``,
at time ``t0``, and 2D spectra are recorded through the exchange. Each residue's peak decays as

    I(t) = I0 ((1 - h) exp(-k t) + h)

with ``k`` the observed exchange rate and ``h`` the fraction of amides still protonated at
equilibrium (``H_eq``; ``D_eq = 1 - h``). In D2O, ``h`` is small and set by ``x``. In a mixture
it gives the fractionation factor.

Protection follows the generalised Linderstrom-Lang (GLL) model for mixtures (Amide
Hydrogen-Deuterium Exchange in Isotopically Mixed Water, ACS Phys. Chem. Au,
doi 10.1021/acsphyschemau.5c00127):

- ``D_eq / H_eq = (1 + delta) / K_back``, so ``delta = K_back (1 - h) / h - 1``;
- ``phi = (D_eq / H_eq) (1 - x) / x`` (fractionation factor);
- ``k_obs = (k_int,mix / P) (1 - K_back / (1 + K_back) * delta / (1 + delta))``;
- ``P' = P (1 + delta)`` and ``ddG_op = RT ln(1 + delta)``.

``k_int,mix = kforw + kback`` and ``K_back = kback / kforw`` come from `nmrtools.kint`. In pure
D2O (``K_back = 0``) this reduces to ``P = k_int / k_obs``. Times are in seconds and rates in
1/s throughout.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

log = logging.getLogger(__name__)

R_KJ = 8.314462618e-3  # kJ / (mol K)

# resolved-rate limits, as in hxex's fit_decay: some decay by the last point, some left at the
# first
RESOLVED_FIRST = 3.0
RESOLVED_LAST = 0.1
MAX_RATE_ERROR = 0.5  # precise: standard error / rate at most this

_AUDIT_ENTRY = re.compile(
    r"\(\s*\d+,<(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ [-+]\d{4})>,<[^>]*>,<[^>]*>,<go>,<[^>]*>,"
    r"\s*<(.*?)>\)",
    re.S,
)
_STARTED = re.compile(r"started at (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ [-+]\d{4})")


def _parse_time(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S.%f %z")


def _acqus_value(text: str, key: str) -> str | None:
    m = re.search(r"^##\$" + re.escape(key) + r"= *(.*)$", text, re.M)
    return m.group(1).strip() if m else None


def read_bruker_times(dataset: str | Path, t0: datetime | str,
                      expnos: list[int] | None = None) -> pd.DataFrame:
    """Acquisition times of the expnos of a Bruker dataset directory, relative to ``t0``.

    ``t0``: when the exchange started, with its time zone (a datetime or text such as
    ``"2026-10-14 15:55:30 -0700"``). ``expnos``: the experiments to read (default: every
    numbered directory).

    The time of a spectrum is the midpoint of its recorded scans: from ``DATE`` in ``acqus``
    (the start of the recorded scans, after the dummy scans) to the end of ``zg`` in the
    audit trail (``audita.txt``). Do not use the ``$$`` date line of ``acqus``: it is written when
    the acquisition ends. Columns: ``expno``, ``start`` (``zg`` started; NaT if the audit trail
    does not say), ``scans_start``, ``end``, ``mid`` (datetimes), ``t`` (seconds from ``t0`` to
    ``mid``), ``duration`` (seconds of recorded scans), ``aborted`` (the audit entry says
    "acquisition aborted"), ``pulprog``, ``ns``, ``title``.
    """
    dataset = Path(dataset)
    if isinstance(t0, str):
        t0 = datetime.strptime(t0, "%Y-%m-%d %H:%M:%S %z")
    if t0.tzinfo is None:
        raise ValueError("t0 needs a time zone (the audit trail's times carry one)")
    if expnos is None:
        expnos = sorted(int(p.name) for p in dataset.iterdir()
                        if p.is_dir() and p.name.isdigit())
    rows = []
    for e in expnos:
        d = dataset / str(e)
        acqus = (d / "acqus").read_text(errors="replace")
        audit = (d / "audita.txt").read_text(errors="replace")
        entries = _AUDIT_ENTRY.findall(audit)
        if not entries:
            raise ValueError(f"{d}: no acquisition ('go') entry in audita.txt")
        when, what = entries[-1]
        end = _parse_time(when)
        started = _STARTED.search(what)
        date = _acqus_value(acqus, "DATE")
        if date is None:
            raise ValueError(f"{d}: acqus has no DATE")
        scans_start = datetime.fromtimestamp(int(date), tz=end.tzinfo)
        if not scans_start <= end:
            raise ValueError(f"{d}: DATE ({scans_start}) is after the end of acquisition ({end})")
        mid = scans_start + (end - scans_start) / 2
        title = d / "pdata" / "1" / "title"
        rows.append({
            "expno": e,
            "start": _parse_time(started.group(1)) if started else pd.NaT,
            "scans_start": scans_start,
            "end": end,
            "mid": mid,
            "t": (mid - t0) / timedelta(seconds=1),
            "duration": (end - scans_start) / timedelta(seconds=1),
            "aborted": "acquisition aborted" in what,
            "pulprog": (_acqus_value(acqus, "PULPROG") or "").strip("<>"),
            "ns": int(_acqus_value(acqus, "NS") or 0),
            "title": " ".join(title.read_text(errors="replace").split()) if title.exists()
            else "",
        })
    out = pd.DataFrame(rows)
    for e in out.loc[out["aborted"], "expno"]:
        log.warning("%s expno %s: the audit trail says 'acquisition aborted'", dataset.name, e)
    return out


@dataclass(frozen=True)
class DecayFit:
    """A fit of ``I(t) = i0 ((1 - h) exp(-k t) + h)``.

    ``i0``, ``k`` (1/s), ``h`` (equilibrium protonated fraction; fixed or fitted) and their
    standard errors (NaN when fixed or not determined); ``rss`` (weighted residual sum of
    squares) and ``n`` points; ``const`` and ``rss_const`` of a constant fitted to the same
    points; ``p_value`` of the F-test of the decay against the constant; ``t_first``,
    ``t_last``. ``resolved``: ``k t_first <= 3`` and ``k t_last >= 0.1`` (the decay is seen
    starting and progressing within the data); ``precise``: resolved and ``k_se / k <= 0.5``;
    ``plateau_reached``: ``k t_last >= 3`` (needed for a fitted ``h`` to mean anything).
    """

    i0: float
    k: float
    h: float
    i0_se: float
    k_se: float
    h_se: float
    h_fixed: bool
    rss: float
    n: int
    const: float
    rss_const: float
    p_value: float
    t_first: float
    t_last: float

    @property
    def resolved(self) -> bool:
        return bool(self.k * self.t_first <= RESOLVED_FIRST and self.k * self.t_last
                    >= RESOLVED_LAST)

    @property
    def precise(self) -> bool:
        return self.resolved and bool(self.k_se / self.k <= MAX_RATE_ERROR)

    @property
    def plateau_reached(self) -> bool:
        return bool(self.k * self.t_last >= RESOLVED_FIRST)

    def predict(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return self.i0 * ((1 - self.h) * np.exp(-self.k * t) + self.h)

    def as_dict(self) -> dict:
        out = {f: getattr(self, f) for f in self.__dataclass_fields__}
        out.update(resolved=self.resolved, precise=self.precise,
                   plateau_reached=self.plateau_reached)
        return out


def _linear_amplitudes(e: np.ndarray, y: np.ndarray, w: np.ndarray, h: float | None):
    """Best (i0, h) for a given exp(-k t) vector ``e`` by weighted linear least squares."""
    if h is None:  # y = a e + c, a = i0 (1 - h), c = i0 h
        A = np.column_stack([e, np.ones_like(e)])
        coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        a, c = coef
        i0 = a + c
        return i0, (c / i0 if i0 != 0 else np.nan)
    shape = (1 - h) * e + h
    i0 = np.sum(w**2 * shape * y) / np.sum(w**2 * shape**2)
    return i0, h


def fit_decay(t, y, sigma=None, *, h: float | None = None, k_bounds: tuple[float, float] | None
              = None) -> DecayFit:
    """Fit ``I(t) = i0 ((1 - h) exp(-k t) + h)`` to intensities ``y`` at times ``t`` (s).

    ``sigma``: the standard deviation of each point (one number or one per point, e.g. each
    spectrum's noise); the errors are then absolute. Without it the errors are scaled by the
    residuals. ``h``: fix the equilibrium protonated fraction (as in D2O, where it is set by
    the solvent), or None to fit it (in a mixture; bounded to 0-1). ``k_bounds``: the range of
    rates searched (default: 0.01 / t_last to 100 / t_first).

    The rate is found on a grid first (``i0`` and ``h`` solved linearly at each rate, so there
    are no starting values to choose), then refined by nonlinear least squares.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    if sigma is None:
        s = np.ones_like(y)
    else:
        s = np.broadcast_to(np.asarray(sigma, dtype=float), y.shape).copy()
        ok &= np.isfinite(s) & (s > 0)
    t, y, s = t[ok], y[ok], s[ok]
    n_par = 2 if h is not None else 3
    if len(t) < n_par + 2:
        raise ValueError(f"need at least {n_par + 2} points, got {len(t)}")
    w = 1 / s
    t_first, t_last = float(t.min()), float(t.max())
    if t_first <= 0:
        raise ValueError("times must be after t0 (positive)")
    lo, hi = k_bounds if k_bounds is not None else (0.01 / t_last, 100 / t_first)

    def rss_of(k):
        e = np.exp(-k * t)
        i0, hh = _linear_amplitudes(e, y, w, h)
        if h is None and not 0 <= hh <= 1:
            hh = float(np.clip(hh, 0, 1))
            i0, _ = _linear_amplitudes(e, y, w, hh)
        r = (y - i0 * ((1 - hh) * e + hh)) * w
        return float(r @ r), i0, hh

    grid = np.geomspace(lo, hi, 200)
    best = min(grid, key=lambda k: rss_of(k)[0])
    _, i0, hh = rss_of(best)

    def model(tt, *p):
        if h is None:
            return p[0] * ((1 - p[2]) * np.exp(-p[1] * tt) + p[2])
        return p[0] * ((1 - h) * np.exp(-p[1] * tt) + h)

    # i0 >= 0: a rising trace (a neighbour's growing tail, a baseline drift) must not be fitted
    # as a decay of negative amplitude
    p0 = [max(i0, 1e-12 * max(np.abs(y).max(), 1.0)), best] + (
        [min(max(hh, 1e-6), 1 - 1e-6)] if h is None else [])
    lower = [0.0, lo] + ([0.0] if h is None else [])
    upper = [np.inf, hi] + ([1.0] if h is None else [])
    try:
        p, cov = optimize.curve_fit(model, t, y, p0=p0, sigma=s, absolute_sigma=sigma is not None,
                                    bounds=(lower, upper), maxfev=20000)
    except (RuntimeError, ValueError) as err:
        log.debug("curve_fit failed (%s); keeping the grid result", err)
        p, cov = np.array(p0), np.full((n_par, n_par), np.nan)
    se = np.sqrt(np.clip(np.diag(cov), 0, None)) if np.all(np.isfinite(cov)) else \
        np.full(n_par, np.nan)
    r = (y - model(t, *p)) * w
    rss = float(r @ r)
    const = float(np.sum(w**2 * y) / np.sum(w**2))
    rc = (y - const) * w
    rss_const = float(rc @ rc)
    dof = len(t) - n_par
    extra = n_par - 1
    if rss > 0 and dof > 0:
        f = max(rss_const - rss, 0) / extra / (rss / dof)
        p_value = float(stats.f.sf(f, extra, dof))
    else:
        p_value = 0.0
    return DecayFit(
        i0=float(p[0]), k=float(p[1]), h=float(p[2]) if h is None else float(h),
        i0_se=float(se[0]), k_se=float(se[1]), h_se=float(se[2]) if h is None else np.nan,
        h_fixed=h is not None, rss=rss, n=len(t), const=const, rss_const=rss_const,
        p_value=p_value, t_first=t_first, t_last=t_last,
    )


def fractionation(h, x):
    """Fractionation factor ``phi = (D_eq / H_eq) (1 - x) / x`` from the equilibrium protonated
    fraction ``h`` and the solvent's D fraction ``x``."""
    h = np.asarray(h, dtype=float)
    return (1 - h) / h * (1 - x) / x


def protection_ll(k_obs, k_int):
    """Linderstrom-Lang protection factor ``P = k_int / k_obs`` (for exchange in D2O)."""
    return np.asarray(k_int, dtype=float) / np.asarray(k_obs, dtype=float)


def protection_gll(k_obs, h, k_int_mix, k_back, *, temperature: float = 25.0) -> dict:
    """GLL protection from a decay in an H2O/D2O mixture (EX2).

    ``k_obs`` (1/s) and ``h`` (equilibrium protonated fraction) from `fit_decay`; ``k_int_mix``
    (``kforw + kback``, 1/s) and ``k_back`` (``kback / kforw``) from `nmrtools.kint` at the
    mixture's conditions; ``temperature`` in degrees Celsius (for ``ddG_op``). Returns arrays:
    ``delta``, ``P`` (protonated amide), ``P_prime`` (deuterated, ``P (1 + delta)``),
    ``ln_P``, ``ln_P_prime`` and ``ddG_op`` (kJ/mol, ``RT ln(1 + delta)``: positive when the
    deuterated amide is the more protected).
    """
    k_obs, h, kim, kb = (np.asarray(v, dtype=float) for v in (k_obs, h, k_int_mix, k_back))
    with np.errstate(divide="ignore", invalid="ignore"):
        # pure D2O (K_back 0): delta is not defined by the data and the correction vanishes
        delta = np.where(kb > 0, kb * (1 - h) / h - 1, np.nan)
        factor = np.where(kb > 0, 1 - kb / (1 + kb) * delta / (1 + delta), 1.0)
        p = kim * factor / k_obs
        return {
            "delta": delta,
            "P": p,
            "P_prime": p * (1 + delta),
            "ln_P": np.log(p),
            "ln_P_prime": np.log(p * (1 + delta)),
            "ddG_op": R_KJ * (temperature + 273.15) * np.log1p(delta),
        }
