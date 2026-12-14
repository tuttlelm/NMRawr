# SPDX-License-Identifier: GPL-3.0-or-later
"""HDX-NMR: times from Bruker files, decay fits, protection and fractionation.

Synthetic data test the functions; the FimH Oct 2026 HDX data (``$NMRTOOLS_TESTDATA``) test
the times on real files, skipped when absent."""

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from nmrtools import hdx
from nmrtools.kint import ExchangeConditions, intrinsic_rates

DATA = Path(os.environ.get("NMRTOOLS_TESTDATA", "/data/tuttle/nmrdata"))
FIMH_HDX = DATA / "FimH" / "HDX_NMR" / "Oct2026_600MHz"
PDT = timezone(timedelta(hours=-7))


def _write_expno(top: Path, expno: int, start: datetime, scans_start: datetime, end: datetime,
                 aborted: bool = False) -> None:
    d = top / str(expno)
    (d / "pdata" / "1").mkdir(parents=True)
    (d / "acqus").write_text(
        "##TITLE= Parameter file\n"
        f"$$ {end:%Y-%m-%d %H:%M:%S}.000 -0700  user@host\n"
        f"##$DATE= {int(scans_start.timestamp())}\n##$NS= 4\n##$PULPROG= <hsqcfpf3gpphwg>\n"
    )
    fmt = "%Y-%m-%d %H:%M:%S.000 -0700"
    what = ("acquisition aborted" if aborted else
            f"created by zg\n\tstarted at {start.strftime(fmt)},\n\tPOWCHK enabled")
    (d / "audita.txt").write_text(
        "##TITLE= Audit trail, TOPSPIN\t\tVersion 3.2\n"
        "##AUDIT TRAIL=  $$ (NUMBER, WHEN, WHO, WHERE, PROCESS, VERSION, WHAT)\n"
        f"(   1,<{end.strftime(fmt)}>,<user>,<host>,<go>,<TOPSPIN 3.2>,\n      <{what}>)\n"
        "##END=\n"
    )
    (d / "pdata" / "1" / "title").write_text(f"HDX expno {expno}\n")


def test_read_bruker_times(tmp_path, caplog):
    t0 = datetime(2026, 10, 14, 15, 55, 30, tzinfo=PDT)
    start = datetime(2026, 10, 14, 16, 3, 8, tzinfo=PDT)
    _write_expno(tmp_path, 2, start, start + timedelta(seconds=24), start + timedelta(seconds=304))
    s3 = start + timedelta(seconds=309)
    _write_expno(tmp_path, 3, s3, s3 + timedelta(seconds=24), s3 + timedelta(seconds=304),
                 aborted=True)
    (tmp_path / "notes").mkdir()  # not an expno
    tab = hdx.read_bruker_times(tmp_path, "2026-10-14 15:55:30 -0700")
    assert tab["expno"].tolist() == [2, 3]
    row = tab.iloc[0]
    # midpoint of the recorded scans (after the dummy scans), not the $$ line of acqus (the end)
    assert row["duration"] == pytest.approx(280)
    assert row["t"] == pytest.approx((start - t0).total_seconds() + 24 + 140)
    assert row["start"] == start and not row["aborted"]
    assert row["title"] == "HDX expno 2" and row["ns"] == 4
    assert tab.iloc[1]["aborted"] and tab.iloc[1]["start"] is None or \
        str(tab.iloc[1]["start"]) == "NaT"
    assert "acquisition aborted" in caplog.text
    assert hdx.read_bruker_times(tmp_path, t0, expnos=[3])["expno"].tolist() == [3]
    with pytest.raises(ValueError, match="time zone"):
        hdx.read_bruker_times(tmp_path, datetime(2026, 10, 14, 15, 55, 30))


@pytest.mark.skipif(not FIMH_HDX.exists(), reason="FimH Oct 2026 HDX data not available")
def test_read_bruker_times_fimh():
    """WT + Man 50 % D2O: t0 15:55:30; expno 2 started 16:03:08.5, recorded scans from DATE
    16:03:37 to 16:08:12.4."""
    tab = hdx.read_bruker_times(FIMH_HDX / "FimHWT_Mannose_HDX_50percent",
                                "2026-10-14 15:55:30 -0700", expnos=[1, 2, 301])
    e2 = tab.set_index("expno").loc[2]
    assert e2["t"] == pytest.approx(487 + 275.4 / 2, abs=1)  # DATE - t0 + half the scans
    assert e2["duration"] == pytest.approx(275.4, abs=1)
    assert tab.set_index("expno").loc[1, "t"] < 0  # the H2O reference, before t0
    aborted = hdx.read_bruker_times(FIMH_HDX / "FimHWT_Mannose_HDX_100percent",
                                    "2026-10-16 10:54:57 -0700", expnos=[332, 333])
    assert aborted["aborted"].tolist() == [False, True]
    assert aborted["duration"].iloc[1] == pytest.approx(aborted["duration"].iloc[0], abs=2)


def test_fit_decay_recovers_parameters():
    rng = np.random.default_rng(1)
    t = np.linspace(600, 3e5, 400)  # 10 min to 3.5 days
    k, h, i0, noise = 2e-5, 0.45, 100.0, 2.0
    y = i0 * ((1 - h) * np.exp(-k * t) + h) + rng.normal(0, noise, t.size)
    fit = hdx.fit_decay(t, y, noise)
    assert fit.k == pytest.approx(k, rel=0.1) and fit.h == pytest.approx(h, abs=0.02)
    assert fit.i0 == pytest.approx(i0, rel=0.03)
    assert abs(fit.k - k) < 3 * fit.k_se and abs(fit.h - h) < 3 * fit.h_se
    assert fit.resolved and fit.precise and fit.plateau_reached and fit.p_value < 1e-10
    assert not fit.h_fixed and fit.n == 400
    # fixed plateau (D2O)
    y2 = i0 * (0.99 * np.exp(-k * t) + 0.01) + rng.normal(0, noise, t.size)
    fixed = hdx.fit_decay(t, y2, noise, h=0.01)
    assert fixed.h_fixed and fixed.h == 0.01 and np.isnan(fixed.h_se)
    assert fixed.k == pytest.approx(k, rel=0.05)
    assert np.allclose(fixed.predict([0.0]), fixed.i0)


def test_fit_decay_flat_and_fast():
    rng = np.random.default_rng(2)
    t = np.linspace(600, 1e5, 200)
    flat = hdx.fit_decay(t, 50 + rng.normal(0, 1, t.size), 1.0, h=0.01)
    assert flat.p_value > 0.01 and not flat.resolved  # too slow: no decay by the last point
    assert flat.const == pytest.approx(50, abs=0.3)
    # gone before the first point: only noise left
    gone = hdx.fit_decay(t, rng.normal(0, 1, t.size), 1.0, h=0.01)
    assert not gone.precise
    # a rising trace is not a decay of negative amplitude
    rising = hdx.fit_decay(t, -5 * np.exp(-t / 2e4) + rng.normal(0, 0.2, t.size), 0.2, h=0.01)
    assert 0 <= rising.i0 < 0.5
    with pytest.raises(ValueError, match="at least"):
        hdx.fit_decay(t[:3], np.ones(3))
    with pytest.raises(ValueError, match="after t0"):
        hdx.fit_decay(np.array([-1.0, 1, 2, 3, 4]), np.ones(5))


def test_gll_round_trip_and_ll_limit():
    """Forward model (paper eqs. 8 and 9): D_eq = (1 + delta) / (1 + delta + K) and
    k_obs = (k_int,mix / P)(1 - K / (1 + K) delta / (1 + delta)); invert and compare."""
    kim, kb, p, delta = 2.0, 0.85, np.array([1e3, 1e5, 1e7]), np.array([-0.2, 0.0, 0.3])
    d_eq = (1 + delta) / (1 + delta + kb)
    k_obs = kim / p * (1 - kb / (1 + kb) * delta / (1 + delta))
    out = hdx.protection_gll(k_obs, 1 - d_eq, kim, kb, temperature=25)
    assert np.allclose(out["P"], p) and np.allclose(out["delta"], delta)
    assert np.allclose(out["P_prime"], p * (1 + delta))
    assert np.allclose(out["ddG_op"], 8.314462618e-3 * 298.15 * np.log1p(delta))
    # phi at x = 0.5 is D_eq / H_eq; unprotected amides (delta 0) have phi = 1 / K_back there
    assert np.allclose(hdx.fractionation(1 - d_eq, 0.5), d_eq / (1 - d_eq))
    assert hdx.fractionation(1 - d_eq[1], 0.5) == pytest.approx(1 / kb)
    # x != 0.5: phi carries (1 - x) / x
    assert hdx.fractionation(0.5, 0.45) == pytest.approx(0.55 / 0.45)
    # pure D2O: K_back = 0 gives the LL factor whatever h is
    ll = hdx.protection_gll([1e-4], [0.01], [1.0], [0.0])
    assert ll["P"][0] == pytest.approx(hdx.protection_ll(1e-4, 1.0))
    assert np.isnan(ll["delta"][0])


def test_gll_with_kint_at_fimh_conditions():
    """An unprotected-like amide in the FimH 50 % mixture: with h at the intrinsic equilibrium
    (delta 0) and k_obs = k_int,mix, P is 1."""
    r = intrinsic_rates("GAVLS", ExchangeConditions(5.8, 25, 0.495))
    h = 1 - r.equilibrium[2]
    out = hdx.protection_gll(r.rate[2], h, r.rate[2], r.k_back[2])
    assert out["delta"] == pytest.approx(0, abs=1e-12) and out["P"] == pytest.approx(1)
