# SPDX-License-Identifier: GPL-3.0-or-later
"""Tracking peaks through a series: synthetic series with known answers, and the owner's
hand-assigned series (FimH temperature, ABD1 + cAD titration; skipped when absent)."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from nmrtools import io
from nmrtools import peaks as pk
from nmrtools.picking import pick_peaks
from nmrtools.spectrum import Axis, Spectrum
from nmrtools.tracking import _carry_doubt, track_series

DATA = Path(os.environ.get("NMRTOOLS_TESTDATA", "/data/tuttle/nmrdata"))
FIMH = DATA / "FimH/10-24-20_15NLDK12_TempStudy/15NK12LD"
ABD1 = DATA / "ABD1_cAD/15Nhsqc"

G_TRUE = np.array([0.0, 0.2, 0.38, 0.69, 0.87, 0.96, 1.0])  # uneven, as in a titration
SAMPLES = [f"p{i}" for i in range(len(G_TRUE))]


def _series(starts, moves, g=G_TRUE, drop=(), jitter=0.0005, seed=0):
    """Peak tables of a series: track k at a point is ``starts[k] + g * moves[k]`` (1H, 15N),
    with small noise; ``drop`` lists (track, point) pairs without a peak. Peak numbers are
    shuffled so that they say nothing about the tracks."""
    rng = np.random.default_rng(seed)
    tables = []
    truth = {}
    for i, s in enumerate(SAMPLES):
        rows = []
        for k, (a, b) in enumerate(zip(starts, moves, strict=True)):
            if (k, i) in drop:
                continue
            h = a[0] + g[i] * b[0] + rng.normal(scale=jitter)
            x = a[1] + g[i] * b[1] + rng.normal(scale=5 * jitter)
            rows.append({"k": k, "ppm_h": h, "ppm_x": x})
        order = rng.permutation(len(rows))
        for n, j in enumerate(order, start=1):
            truth[(rows[j]["k"], i)] = n
        tables.append(pk.make_table([
            {"sample": s, "peak": n, "ppm_h": rows[j]["ppm_h"], "ppm_x": rows[j]["ppm_x"],
             "nucleus_x": "15N", "intensity": 1.0}
            for n, j in enumerate(order, start=1)
        ]))  # fmt: skip
    return pk.concat(tables), truth


def _seeds(table, truth, point=0):
    """Labelled seeds from the peaks at one point (label k+1 for track k)."""
    s = SAMPLES[point]
    rows = pk.sample_rows(table, s).set_index("peak")
    recs = []
    for (k, i), n in truth.items():
        if i == point:
            r = rows.loc[n]
            recs.append({"sample": "seeds", "peak": k + 1, "label_h_raw": f"{k + 1}.hn",
                         "ppm_h": r["ppm_h"], "ppm_x": r["ppm_x"], "nucleus_x": "15N"})  # fmt: skip
    return pk.make_table(sorted(recs, key=lambda d: d["peak"]))


def _accuracy(res, truth):
    links = res.links
    ok = n = 0
    for (k, i), peak in truth.items():
        row = links[(links["track"] == k) & (links["point"] == i)]
        n += 1
        ok += bool(len(row)) and pd.notna(row["peak"].iloc[0]) and row["peak"].iloc[0] == peak
    return ok / n


def _grid(n_tracks, rng):
    """Well-separated starting positions and moves of up to a few line widths."""
    starts = np.c_[rng.uniform(7.0, 10.0, n_tracks), rng.uniform(105.0, 130.0, n_tracks)]
    moves = np.c_[rng.normal(scale=0.05, size=n_tracks), rng.normal(scale=0.3, size=n_tracks)]
    return starts, moves


def test_uneven_progress_recovered():
    rng = np.random.default_rng(1)
    starts, moves = _grid(40, rng)
    table, truth = _series(starts, moves)
    res = track_series(table, SAMPLES, "p0", seeds=_seeds(table, truth))
    assert _accuracy(res, truth) == 1.0
    np.testing.assert_allclose(res.progress, G_TRUE, atol=0.03)
    assert list(res.links.groupby("track")["label"].first()) == [f"{k + 1}.HN" for k in range(40)]
    assert (res.links["confidence"] > 0.9).all()


def test_given_progress_as_array():
    rng = np.random.default_rng(1)
    starts, moves = _grid(20, rng)
    table, truth = _series(starts, moves)
    res = track_series(table, SAMPLES, "p0", seeds=_seeds(table, truth), progress=G_TRUE * 2.0)
    assert _accuracy(res, truth) == 1.0
    np.testing.assert_allclose(res.progress, G_TRUE * 2.0)


def test_reference_in_the_middle():
    rng = np.random.default_rng(2)
    starts, moves = _grid(30, rng)
    table, truth = _series(starts, moves)
    res = track_series(table, SAMPLES, "p3", seeds=_seeds(table, truth, point=3))
    assert _accuracy(res, truth) == 1.0


def test_crossing_tracks_keep_their_direction():
    # two tracks cross between p1 and p2, where each is closer (0.015) to the other's next
    # position than its own step (0.03): nearest-neighbour linking would swap them
    starts = np.array([[8.00, 120.0], [8.08, 120.4], [9.5, 110.0]])
    moves = np.array([[0.12, 0.6], [-0.12, -0.6], [0.02, 0.1]])
    table, truth = _series(starts, moves, jitter=0.0002)
    res = track_series(table, SAMPLES, "p0", seeds=_seeds(table, truth))
    assert _accuracy(res, truth) == 1.0


def test_peak_absent_in_the_middle_is_a_gap_then_found_again():
    rng = np.random.default_rng(3)
    starts, moves = _grid(20, rng)
    drop = {(5, 2), (5, 3)}
    table, truth = _series(starts, moves, drop=drop)
    res = track_series(table, SAMPLES, "p0", seeds=_seeds(table, truth))
    assert _accuracy(res, truth) == 1.0
    gaps = res.links[(res.links["track"] == 5) & res.links["point"].isin([2, 3])]
    assert list(gaps["source"]) == ["gap", "gap"]
    # the gap sits at the interpolated position
    expected = starts[5] + np.outer(G_TRUE[[2, 3]], moves[5])
    np.testing.assert_allclose(gaps["ppm_h"], expected[:, 0], atol=0.003)


def test_fixed_links_are_kept():
    rng = np.random.default_rng(4)
    starts, moves = _grid(10, rng)
    table, truth = _series(starts, moves)
    # force track 0 onto track 1's peak at p4
    fixed = pd.DataFrame({"track": [0], "sample": ["p4"], "peak": [truth[(1, 4)]]})
    res = track_series(table, SAMPLES, "p0", seeds=_seeds(table, truth), fixed=fixed)
    row = res.links[(res.links["track"] == 0) & (res.links["point"] == 4)].iloc[0]
    assert row["peak"] == truth[(1, 4)] and row["source"] == "fixed" and row["confidence"] == 1


def test_doubt_is_carried_outward_from_the_reference():
    own = [0.9, 1.0, 0.4, 1.0, 0.95, 0.3, 1.0]  # reference at point 3
    links = pd.DataFrame({"track": 0, "point": range(7), "confidence": own})
    out = _carry_doubt(links, r=3)
    assert list(out["confidence_link"]) == own
    assert list(out["confidence"]) == [0.4, 0.4, 0.4, 1.0, 0.95, 0.3, 0.3]
    fixed = links.assign(source=["picked"] * 5 + ["fixed", "picked"])
    assert list(_carry_doubt(fixed, r=3)["confidence"])[4:] == [0.95, 1.0, 1.0]


def test_window_must_match():
    rng = np.random.default_rng(5)
    starts, moves = _grid(5, rng)
    table, truth = _series(starts, moves)
    table["sw_x"] = np.where(table["sample"] == "p3", 30.0, 38.0)
    with pytest.raises(ValueError, match="spectral widths"):
        track_series(table, SAMPLES, "p0")
    with pytest.raises(ValueError, match="reference"):
        track_series(table.assign(sw_x=38.0), SAMPLES, "nope")
    with pytest.raises(ValueError, match="progress values"):
        track_series(table.assign(sw_x=38.0), SAMPLES, "p0", progress=[0, 1])


# --- with spectra: re-picking and placeholders ---------------------------------------------------


def _spectrum(name, peaks, shape=(128, 512)):
    """A 2D 15N-HSQC with Gaussian peaks (1H, 15N, height) and unit noise."""
    ax_x = Axis("15N", shape[0], 60.8, 2432.0, 130.0)  # 130 to 90 ppm
    ax_h = Axis("HN", shape[1], 600.0, 3600.0, 10.5)  # 10.5 to 4.5 ppm
    i0, i1 = np.indices(shape, dtype=float)
    data = np.random.default_rng(abs(hash(name)) % 2**32).normal(size=shape)
    k = 4 * np.log(2)
    for h, x, height in peaks:
        c0, c1 = float(ax_x.index(x)), float(ax_h.index(h))
        data += height * np.exp(-k * ((i0 - c0) / 2.5) ** 2 - k * ((i1 - c1) / 6.0) ** 2)
    return Spectrum(data.astype(np.float32), (ax_x, ax_h), name=name)


def test_fading_peak_gets_placeholders_and_repicks():
    rng = np.random.default_rng(6)
    starts, moves = _grid(12, rng)
    heights = np.full((12, len(SAMPLES)), 200.0)
    heights[3, 2:5] = [4.0, 0.0, 4.0]  # fades below the picking threshold, then returns
    spectra = {}
    for i, s in enumerate(SAMPLES):
        pos = starts + G_TRUE[i] * moves
        spectra[s] = _spectrum(s, [(h, x, heights[k, i]) for k, (h, x) in enumerate(pos)])
    table = pk.concat([pick_peaks(spectra[s], s, threshold=8) for s in SAMPLES])
    seeds = pk.make_table([
        {"sample": "seeds", "peak": k + 1, "label_h_raw": f"{k + 1}.hn", "ppm_h": h, "ppm_x": x,
         "nucleus_x": "15N"} for k, (h, x) in enumerate(starts)
    ])  # fmt: skip
    res = track_series(table, SAMPLES, "p0", seeds=seeds, spectra=spectra)
    t3 = res.links[res.links["track"] == 3].set_index("point")
    assert t3.loc[3, "source"] == "placeholder"
    assert abs(t3.loc[3, "intensity"]) < 5  # the value at the predicted position: noise
    assert set(t3.loc[[2, 4], "source"]) <= {"repicked", "placeholder"}
    assert t3.loc[[0, 1, 5, 6], "source"].eq("picked").all()
    # output table: placeholders numbered after the picked peaks, with a comment
    out = res.peak_table()
    p3 = out[(out["sample"] == "p3") & (out["track"] == 3)].iloc[0]
    assert p3["comment"].startswith("placeholder") and p3["label"] == "4.HN"
    assert p3["peak"] > pk.sample_rows(table, "p3")["peak"].max()


# --- the owner's series --------------------------------------------------------------------------


@pytest.mark.skipif(not (FIMH / "FimHLD_313K.xpk").exists(), reason="FimH data not present")
def test_fimh_temperature_series():
    temps = ["283K", "288K", "293K", "298K", "303K", "308K", "313K"]
    spectra = {t: io.read_spectrum(FIMH / f"nv_files/{t}.nv") for t in temps}
    picked = pk.concat([pick_peaks(spectra[t], t, threshold=5) for t in temps])
    hand = {t: io.read_xpk(FIMH / f"FimHLD_{t}.xpk", t) for t in temps}
    for t in ("308K", "313K"):  # 74 and 117 are swapped in these hand lists (owner, Dec 2026)
        lab = hand[t]["label"]
        hand[t]["label"] = lab.replace({"74.HN": "117.HN", "117.HN": "74.HN"})
    hand = {t: h[~h["label"].duplicated(keep=False)] for t, h in hand.items()}
    res = track_series(picked, temps, "298K", seeds=hand["298K"], spectra=spectra)
    acc, confident_wrong = _score(res, picked, hand, temps)
    # 96.1% when written (Dec 2026); the misses are overlapped residues (docs/TRACKER.md)
    assert acc > 0.955
    assert confident_wrong < 12  # 7 when written, with doubt carried along the tracks
    assert np.all(np.diff(res.progress) > 0)


@pytest.mark.skipif(not (FIMH / "FimHLD_313K.xpk").exists(), reason="FimH data not present")
def test_fimh_assignment_free():
    # tracks from the peaks picked at 298K, without labels; labelled afterwards by the hand
    # assignment on each track's starting peak, for scoring only
    temps = ["283K", "288K", "293K", "298K", "303K", "308K", "313K"]
    spectra = {t: io.read_spectrum(FIMH / f"nv_files/{t}.nv") for t in temps}
    picked = pk.concat([pick_peaks(spectra[t], t, threshold=5) for t in temps])
    hand = {t: io.read_xpk(FIMH / f"FimHLD_{t}.xpk", t) for t in temps}
    for t in ("308K", "313K"):
        hand[t]["label"] = hand[t]["label"].replace({"74.HN": "117.HN", "117.HN": "74.HN"})
    hand = {t: h[~h["label"].duplicated(keep=False)] for t, h in hand.items()}
    res = track_series(picked, temps, "298K", spectra=spectra)
    p = pk.sample_rows(picked, "298K")
    h = hand["298K"]
    dist, j = cKDTree(np.c_[p["ppm_h"], p["ppm_x"] / 5]).query(np.c_[h["ppm_h"], h["ppm_x"] / 5])
    peak_label = {int(p["peak"].iloc[jj]): lab for lab, dd, jj in
                  zip(h["label"], dist, j, strict=True) if dd < 0.01}  # fmt: skip
    start = res.links[res.links["sample"] == "298K"].set_index("track")["peak"]
    label = {k: peak_label.get(int(v)) for k, v in start.items() if pd.notna(v)}
    res.links["label"] = res.links["track"].map(label)
    others = [t for t in temps if t != "298K"]
    acc, confident_wrong = _score(res, picked, hand, others)
    assert acc > 0.95  # 96.8% when written
    assert confident_wrong < 15  # 10 when written


@pytest.mark.skipif(not (ABD1 / "abd1_cAD_1to5.xpk").exists(), reason="ABD1/cAD data not present")
def test_abd1_cad_titration():
    series = [("abd1_hsqc_c", "hsqcABD1c"), ("abd1_cAD_10to1", "hsqcABD1_cAD_ratio9p575"),
              ("abd1_cAD_5to1", "hsqcABD1_cAD_ratio5p524"),
              ("abd1_cAD_2to1", "hsqcABD1_cAD_ratio2p210"),
              ("abd1_cAD_1to1", "hsqcABD1_cAD_ratio0p991"),
              ("abd1_cAD_1to2", "hsqcABD1_cAD_ratio0p522"),
              ("abd1_cAD_1to3", "hsqcABD1_cAD_ratio0p355"),
              ("abd1_cAD_1to5", "hsqcABD1_cAD_ratio0p219")]  # fmt: skip
    names = [s for _, s in series]
    spectra = {s: io.read_spectrum(ABD1 / f"{s}.nv") for s in names}
    picked = pk.concat([pick_peaks(spectra[s], s, threshold=5) for s in names])
    hand = {s: io.read_xpk(ABD1 / f"{lst}.xpk", s) for lst, s in series}
    res = track_series(picked, names, names[0], seeds=hand[names[0]], spectra=spectra)
    acc, _ = _score(res, picked, hand, names, spectra)
    assert acc > 0.96  # 97.2% when written
    # one binding curve: the progress found earlier from the hand lists
    np.testing.assert_allclose(res.progress, [0, 0.20, 0.38, 0.69, 0.87, 0.96, 0.99, 1], atol=0.03)


def _score(res, picked, hand, samples, spectra=None):
    """Fraction of hand-assigned peaks (on a picked peak) whose track has that peak, and the
    number of wrong links with confidence above 0.9."""
    links = res.links
    ok = n = wrong_sure = 0
    for s in samples:
        h = hand[s]
        x = h["ppm_x"].to_numpy()
        if spectra is not None:
            x = spectra[s].axes[0].fold(x)[0]
        p = pk.sample_rows(picked, s)
        dist, j = cKDTree(np.c_[p["ppm_h"], p["ppm_x"] / 5]).query(np.c_[h["ppm_h"], x / 5])
        lt = links[(links["sample"] == s) & links["label"].notna()]
        lt = lt.drop_duplicates("label").set_index("label")
        for lab, dd, jj in zip(h["label"], dist, j, strict=True):
            if dd >= 0.01 or pd.isna(lab) or lab not in lt.index:
                continue
            n += 1
            row = lt.loc[lab]
            good = pd.notna(row["peak"]) and int(row["peak"]) == int(p["peak"].iloc[jj])
            ok += good
            wrong_sure += (not good) and row["confidence"] > 0.9
    return ok / n, wrong_sure


GCN4 = DATA / "titrations/GCN4_ABD1/hsqc"


@pytest.mark.skipif(not (GCN4 / "cnAD_ABD1_ratio0p28.xpk").exists(), reason="GCN4 data not present")
def test_gcn4_cnad_titration_end_point():
    # 15N cnAD (disordered, crowded) titrated with ABD1; hand assignments at both ends only
    names = [f"cnAD_ABD1_ratio{r}" for r in
             ("Inf", "11p2", "4p8", "3p1", "2p0", "1p1", "0p67", "0p5", "0p28")]  # fmt: skip
    spectra = {n: io.read_spectrum(GCN4 / f"{n}.nv") for n in names}
    picked = pk.concat([pick_peaks(spectra[n], n, threshold=5) for n in names])
    ends = {}
    for n in (names[0], names[-1]):
        h = io.read_xpk(GCN4 / f"{n}.xpk", n)
        ends[n] = h[h["resid"].notna() & ~h["label"].duplicated(keep=False)]
    res = track_series(picked, names, names[0], seeds=ends[names[0]], spectra=spectra)
    acc, confident_wrong = _score(res, picked, {names[-1]: ends[names[-1]]}, names[-1:], spectra)
    assert acc > 0.68  # 72% when written (42 of 58 end-point peaks on a picked peak)
    assert confident_wrong <= 4  # 2 when written: the disagreements are flagged
