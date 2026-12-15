# SPDX-License-Identifier: GPL-3.0-or-later
"""Tracking peaks through a series: synthetic series with known answers, and the owner's
hand-assigned series (FimH temperature; ABD1 + cAD, cnAD + ABD1 and nAD + ABD1 titrations;
skipped when absent)."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from nmrtools import io
from nmrtools import peaks as pk
from nmrtools.folding import fold_shift
from nmrtools.picking import pick_peaks
from nmrtools.spectrum import Axis, Spectrum
from nmrtools.tracking import (
    _carry_doubt,
    _cheapest_round,
    _intensity_doubt,
    _total_cost,
    anchors_from_template,
    track_series,
)

DATA = Path(os.environ.get("NMRTOOLS_TESTDATA", "/data/tuttle/nmrdata"))
FIMH = DATA / "FimH/10-24-20_15NLDK12_TempStudy/15NK12LD"
ABD1 = DATA / "ABD1_cAD/15Nhsqc"

G_TRUE = np.array([0.0, 0.2, 0.38, 0.69, 0.87, 0.96, 1.0])  # uneven, as in a titration
POINTS = [f"p{i}" for i in range(len(G_TRUE))]


def _series(starts, moves, g=G_TRUE, drop=(), jitter=0.0005, seed=0):
    """Peak tables of a series: track k at a point is ``starts[k] + g * moves[k]`` (1H, 15N),
    with small noise; ``drop`` lists (track, point) pairs without a peak. Peak numbers are
    shuffled so that they say nothing about the tracks."""
    rng = np.random.default_rng(seed)
    tables = []
    truth = {}
    for i, s in enumerate(POINTS):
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
            {"peaklist": s, "peak": n, "ppm_h": rows[j]["ppm_h"], "ppm_x": rows[j]["ppm_x"],
             "nucleus_x": "15N", "intensity": 1.0}
            for n, j in enumerate(order, start=1)
        ]))  # fmt: skip
    return pk.concat(tables), truth


def _seeds(table, truth, point=0):
    """Labelled seeds from the peaks at one point (label k+1 for track k)."""
    s = POINTS[point]
    rows = pk.peaklist_rows(table, s).set_index("peak")
    recs = []
    for (k, i), n in truth.items():
        if i == point:
            r = rows.loc[n]
            recs.append({"peaklist": "seeds", "peak": k + 1, "label_h_raw": f"{k + 1}.hn",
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
    res = track_series(table, POINTS, "p0", seeds=_seeds(table, truth))
    assert _accuracy(res, truth) == 1.0
    np.testing.assert_allclose(res.progress, G_TRUE, atol=0.03)
    assert list(res.links.groupby("track")["label"].first()) == [f"{k + 1}.HN" for k in range(40)]
    assert (res.links["confidence"] > 0.9).all()


def test_given_progress_as_array():
    rng = np.random.default_rng(1)
    starts, moves = _grid(20, rng)
    table, truth = _series(starts, moves)
    res = track_series(table, POINTS, "p0", seeds=_seeds(table, truth), progress=G_TRUE * 2.0)
    assert _accuracy(res, truth) == 1.0
    np.testing.assert_allclose(res.progress, G_TRUE * 2.0)


def test_reference_in_the_middle():
    rng = np.random.default_rng(2)
    starts, moves = _grid(30, rng)
    table, truth = _series(starts, moves)
    res = track_series(table, POINTS, "p3", seeds=_seeds(table, truth, point=3))
    assert _accuracy(res, truth) == 1.0


def test_intensity_doubt_weak_links_and_shared_peaks_that_lose_a_member():
    rng = np.random.default_rng(3)
    n_pts, rows = 7, []
    for k in range(12):  # tracks 0-9 alone on their peaks, 10 and 11 share a peak from point 1
        for i in range(n_pts):
            alone = k < 10 or i == 0
            peak = 100 * i + (k if alone else 50)
            inten = 1e6 * (1 + 0.1 * k) * np.exp(rng.normal(0, 0.05)) * (1 - 0.02 * i)
            if not alone:
                both = 1e6 * (2.1 + 2.2)
                inten = both * (1 - 0.02 * i) * (0.5 if i >= 4 else 1.0)  # 11 leaves at point 4
            rows.append({"track": k, "peaklist": f"p{i}", "point": i, "peak": peak,
                         "intensity": inten, "source": "picked" if alone else "cluster",
                         "confidence": 0.99})
    links = pd.DataFrame(rows)
    links.loc[(links.track == 3) & (links.point == 5), "intensity"] = 1e4  # a weak link
    links["peak"] = links["peak"].astype("Int64")
    out = _intensity_doubt(links, r=0).set_index(["track", "point"])["confidence"]
    assert out[3, 5] == pytest.approx(0.3)  # capped
    assert out[3, 4] == pytest.approx(0.99) and out[3, 6] == pytest.approx(0.99)
    for k in (10, 11):
        assert (out[k].loc[1:3] > 0.9).all()  # both still there: no drop
        assert (out[k].loc[4:] < 0.1).all()  # half the intensity gone: one of them left
    assert (out.drop(index=[10, 11], level=0).drop(index=(3, 5)) == 0.99).all()
    res = _intensity_doubt(links, r=0, weak_fraction=0.001).set_index(["track", "point"])
    assert res.loc[(3, 5), "confidence"] == pytest.approx(0.99)


def test_several_starts_keep_the_cheapest_run(caplog):
    rng = np.random.default_rng(1)
    starts, moves = _grid(40, rng)
    table, truth = _series(starts, moves)
    seeds = _seeds(table, truth)
    with caplog.at_level("INFO", logger="nmrtools.tracking"):
        res = track_series(table, POINTS, "p0", seeds=seeds, starts=3)
    assert "tracking starts: reference" in caplog.text and "ends" in caplog.text
    assert _accuracy(res, truth) == 1.0
    assert (res.links["confidence"] > 0.9).all()
    # a named subset; "steps" needs estimated progress, so it is left out with given progress
    res = track_series(table, POINTS, "p0", seeds=seeds, progress=G_TRUE, starts=["steps"])
    assert _accuracy(res, truth) == 1.0
    with pytest.raises(ValueError, match="unknown starts"):
        track_series(table, POINTS, "p0", seeds=seeds, starts=["middle"])
    with pytest.raises(ValueError, match="at least 1"):
        track_series(table, POINTS, "p0", seeds=seeds, starts=0)


def test_crossing_tracks_keep_their_direction():
    # two tracks cross between p1 and p2, where each is closer (0.015) to the other's next
    # position than its own step (0.03): nearest-neighbour linking would swap them
    starts = np.array([[8.00, 120.0], [8.08, 120.4], [9.5, 110.0]])
    moves = np.array([[0.12, 0.6], [-0.12, -0.6], [0.02, 0.1]])
    table, truth = _series(starts, moves, jitter=0.0002)
    res = track_series(table, POINTS, "p0", seeds=_seeds(table, truth))
    assert _accuracy(res, truth) == 1.0


def test_peak_absent_in_the_middle_is_a_gap_then_found_again():
    rng = np.random.default_rng(3)
    starts, moves = _grid(20, rng)
    drop = {(5, 2), (5, 3)}
    table, truth = _series(starts, moves, drop=drop)
    res = track_series(table, POINTS, "p0", seeds=_seeds(table, truth))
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
    fixed = pd.DataFrame({"track": [0], "peaklist": ["p4"], "peak": [truth[(1, 4)]]})
    res = track_series(table, POINTS, "p0", seeds=_seeds(table, truth), fixed=fixed)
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


def _late_jump():
    """Twelve tracks moving with the shared progress, and two (labels 1 and 2) that stay put
    and then jump after point 4 (their own binding curve, as in a fuzzy complex): no path of
    their own predicts where they go. Label 1 jumps 8.00 -> 8.40, past label 2's start; label 2
    jumps 8.20 -> 8.10, towards label 1's start."""
    rng = np.random.default_rng(7)
    starts, moves = _grid(12, rng)
    starts = np.r_[[[8.00, 120.0], [8.20, 120.0]], starts]
    moves = np.r_[[[0.0, 0.0], [0.0, 0.0]], moves]
    table, truth = _series(starts, moves)
    jump = {0: (0.40, 0.0), 1: (-0.10, 0.0)}  # track 0: 8.00 -> 8.40, track 1: 8.20 -> 8.10
    for i, s in enumerate(POINTS):
        for k, (dh, dx) in jump.items():
            if i >= 5:  # the jump, after point 4
                sel = (table["peaklist"] == s) & (table["peak"] == truth[(k, i)])
                table.loc[sel, "ppm_h"] += dh
                table.loc[sel, "ppm_x"] += dx
    return table, truth, starts, jump


def test_anchors_carry_tracks_across_a_jump():
    table, truth, starts, jump = _late_jump()
    seeds = _seeds(table, truth)
    plain = track_series(table, POINTS, "p0", seeds=seeds, progress="index")
    end = [(k, i) for k in jump for i in (5, 6)]

    def right(res):
        return sum(int(res.links.loc[(res.links["track"] == k) & (res.links["point"] == i),
                                     "peak"].fillna(-1).iloc[0]) == truth[(k, i)]
                   for k, i in end)  # fmt: skip

    assert right(plain) < len(end)  # without anchors the jumpers are lost or crossed
    anchors = pd.DataFrame({
        "label": ["1.HN", "2.HN"], "peaklist": ["p6", "p6"],
        "ppm_h": [starts[0, 0] + jump[0][0] + 0.01, starts[1, 0] + jump[1][0] - 0.01],
        "ppm_x": [starts[0, 1], starts[1, 1]],
    })  # fmt: skip
    res = track_series(table, POINTS, "p0", seeds=seeds, progress="index", anchors=anchors)
    assert right(res) == len(end)
    links = res.links
    for (k, i), peak in truth.items():
        row = links[(links["track"] == k) & (links["point"] == i)].iloc[0]
        if k >= 2:  # the other tracks are unaffected
            assert row["peak"] == peak
        elif not row["peak"] == peak:
            # just before the jump the track is interpolated between its last point before
            # it and the anchored point after it, which a step cannot follow: flagged
            assert i == 4 and row["confidence"] < 0.9


def test_anchors_with_unknown_labels_warn(caplog):
    table, truth, starts, jump = _late_jump()
    anchors = pd.DataFrame(
        {"label": ["99.HN"], "peaklist": ["p6"], "ppm_h": [8.0], "ppm_x": [120.0]}
    )
    with caplog.at_level("WARNING", logger="nmrtools.tracking"):
        track_series(table, POINTS, "p0", seeds=_seeds(table, truth), anchors=anchors)
    assert "no track carries" in caplog.text
    bad = anchors.assign(label="1.HN", peaklist="elsewhere")
    with pytest.raises(ValueError, match="not in the series"):
        track_series(table, POINTS, "p0", seeds=_seeds(table, truth), anchors=bad)


def test_anchors_from_template_uses_the_change_only():
    def lst(rows):
        return pk.make_table([{"peaklist": "t", "peak": i + 1, "label_h_raw": f"{r}.hn", "ppm_h": h,
                               "ppm_x": x, "nucleus_x": "15N"}
                              for i, (r, h, x) in enumerate(rows)])  # fmt: skip
    seeds = lst([(5, 8.00, 120.0), (6, 7.50, 118.0), (7, 9.0, 125.0)])
    # the template is referenced differently (+0.05, -0.3) and lacks residue 7
    free = lst([(5, 8.05, 119.7), (6, 7.55, 117.7)])
    bound = lst([(5, 8.25, 120.7), (6, 7.55, 117.7)])
    a = anchors_from_template(seeds, free, bound, "end", factor=0.5, spread=0.02)
    a = a.set_index("label")
    assert list(a.index) == ["5.HN", "6.HN"] and (a["peaklist"] == "end").all()
    np.testing.assert_allclose(a.loc["5.HN", ["ppm_h", "ppm_x"]].astype(float), [8.10, 120.5])
    np.testing.assert_allclose(a.loc["6.HN", ["ppm_h", "ppm_x"]].astype(float), [7.50, 118.0])
    assert (a["spread"] == 0.02).all()


def test_unsettled_rounds_keep_the_cheapest_and_doubt_what_flips():
    # one track on a straight path; at point 2 the rounds alternate between its own peak and a
    # peak off the path
    g = np.linspace(0, 1, 4)
    path = np.c_[8.0 + 0.1 * g, 24.0 + 0.1 * g]
    good = path.copy()
    bad = path.copy()
    bad[2] += (0.03, 0.0)
    link_good, link_bad = np.array([[0, 0, 0, 0]]), np.array([[0, 0, 1, 0]])
    rounds = [(link_bad, bad[None]), (link_good, good[None])] * 4 + [(link_bad, bad[None])]
    costs = [_total_cost(lk, xk, g, 0.002, 0.01, 0.02, 1.0, 15.0, None) for lk, xk in rounds]
    assert costs[1] < costs[0]
    link, X, stability = _cheapest_round(rounds, g, 0.002, 0.01, 0.02, 1.0, 15.0, None)
    assert (link == link_good).all() and np.allclose(X, good[None])
    # rounds 3-8 alternate: the flipping link is right in half of them, the others in all
    np.testing.assert_allclose(stability, [[1.0, 1.0, 0.5, 1.0]])


def test_leftover_peaks_become_unlabelled_tracks():
    rng = np.random.default_rng(5)
    starts, moves = _grid(12, rng)
    table, truth = _series(starts, moves)
    seeds = _seeds(table, truth)
    seeds = seeds[seeds["label"] != "12.HN"]  # residue 12 is not among the seeds
    # one stray peak at a single point
    stray = pk.make_table([{"peaklist": "p3", "peak": 99, "ppm_h": 6.5, "ppm_x": 100.0,
                            "nucleus_x": "15N", "intensity": 1.0}])  # fmt: skip
    res = track_series(pk.concat([table, stray]), POINTS, "p0", seeds=seeds)
    left = res.links[res.links["source"] == "leftover"]
    assert left["track"].nunique() == 1 and left["label"].isna().all()
    assert len(left) == len(POINTS) and left["confidence"].isna().all()
    assert all(int(row.peak) == truth[(11, row.point)] for row in left.itertuples())
    assert res.tracks.set_index("track").loc[left["track"].iloc[0], "leftover"] == len(POINTS)
    assert left["track"].iloc[0] == len(seeds)  # numbered after the seeded tracks
    assert 99 not in set(res.links["peak"].dropna())  # a single stray peak is not a track
    assert not res.peak_table()["track"].isin(left["track"]).any()
    out = res.peak_table(include_leftover=True)
    comments = out.loc[out["track"].isin(left["track"]), "comment"]
    assert (comments == "leftover (not from a seed)").all()
    off = track_series(pk.concat([table, stray]), POINTS, "p0", seeds=seeds, leftover=False)
    assert "leftover" not in set(off.links["source"])


def test_leftover_side_chain_nh2_pairs_and_ridges():
    rng = np.random.default_rng(6)
    starts, moves = _grid(10, rng)
    # three tracks not among the seeds: an NH2 pair (one 15N, 1H 0.7 apart) and a lone one
    starts = np.r_[starts, [[6.90, 112.0], [7.60, 112.02], [9.5, 126.0]]]
    moves = np.r_[moves, [[0.01, 0.05], [0.012, 0.05], [0.0, 0.0]]]
    table, truth = _series(starts, moves)
    seeds = _seeds(table, truth)
    seeds = seeds[seeds["peak"] <= 10]
    # the lone one: flagged by the picker as a possible ridge at every point
    table["ridge"] = [truth.get((12, i)) == p for i, p in zip(
        [POINTS.index(s) for s in table["peaklist"]], table["peak"], strict=True)]  # fmt: skip
    res = track_series(table, POINTS, "p0", seeds=seeds)
    tr = res.tracks.set_index("track")
    left = tr[tr["leftover"] > 0]
    assert len(left) == 3
    nh2 = left[left["kind"] == "NH2"]
    assert len(nh2) == 2 and set(nh2["pair"]) == set(nh2.index)
    assert list(left.loc[left["kind"] == "ridge"].index) == sorted(set(left.index) - set(nh2.index))
    assert tr.loc[: len(seeds) - 1, "kind"].eq("").all()
    assert res.links.loc[res.links["source"] == "leftover", "ridge"].sum() == len(POINTS)
    out = res.peak_table(include_leftover=True)
    assert (out["comment"] == "leftover (not from a seed); possible t1 ridge").sum() == len(POINTS)


def test_nhd_isotopomers_are_told_apart_from_nh2_pairs():
    rng = np.random.default_rng(9)
    starts, moves = _grid(10, rng)
    # an NH2 pair and the NHD peak of each proton (same 1H, 0.55 ppm upfield in 15N, 0.15 of
    # the intensity); a seeded "backbone" track is placed on the second NHD peak
    extra = [[6.90, 112.0], [7.60, 112.02], [6.90, 111.45], [7.60, 111.47]]
    starts = np.r_[starts, extra]
    moves = np.r_[moves, [[0.01, 0.05]] * 4]
    table, truth = _series(starts, moves)
    for (k, i), peak in truth.items():
        if k in (12, 13):
            sel = (table["peaklist"] == POINTS[i]) & (table["peak"] == peak)
            table.loc[sel, "intensity"] = 0.15
    seeds = _seeds(table, truth)
    seeds = seeds[(seeds["peak"] <= 10) | (seeds["peak"] == 14)]
    res = track_series(table, POINTS, "p0", seeds=seeds)
    tr = res.tracks.set_index("track")
    left = tr[tr["leftover"] > 0]
    assert sorted(left["kind"]) == ["NH2", "NH2", "NHD"]
    nh2 = left.index[left["kind"] == "NH2"]
    assert left.loc[left["kind"] == "NHD", "pair"].iloc[0] in set(nh2)  # the NHD's parent
    on_nhd = res.links[res.links["label"] == "14.HN"]
    assert on_nhd["nhd"].all() and (on_nhd["confidence"] <= 0.5).all()
    assert not res.links.loc[res.links["label"] != "14.HN", "nhd"].any()


def test_bad_reference_or_progress():
    rng = np.random.default_rng(5)
    starts, moves = _grid(5, rng)
    table, truth = _series(starts, moves)
    with pytest.raises(ValueError, match="reference"):
        track_series(table, POINTS, "nope")
    with pytest.raises(ValueError, match="progress values"):
        track_series(table, POINTS, "p0", progress=[0, 1])


# --- folding: windows and spectral widths that differ between points ---------------------------


def _folded(table, sw, top=137.0):
    """The series as seen: each point's window is ``(top - sw[s], top]``; true 15N shifts
    outside it are folded in (``fold_x`` unknown, as for picked peaks)."""
    out = table.copy()
    w = out["peaklist"].map(sw).astype(float)
    out["sw_x"], out["top_x"] = w, top
    out["ppm_x"] = fold_shift(out["ppm_x"].to_numpy(), top, w.to_numpy())[0]
    return out


def _with_folded_track(seed):
    """A series whose track 0 lies near 101 ppm (outside a 34 ppm window topped at 137, inside
    a 40 ppm one)."""
    rng = np.random.default_rng(seed)
    starts, moves = _grid(20, rng)
    starts[0], moves[0] = (8.30, 101.0), (0.02, 0.4)
    return starts, moves


# p1 repeats p0's conditions with a wider window (as a "wide" HSQC next to a normal one)
G_REPEAT = np.array([0.0, 0.0, 0.2, 0.38, 0.69, 0.87, 1.0])
MIXED = {s: (40.0 if s == "p1" else 34.0) for s in POINTS}


def test_mixed_widths_assigned_seeds():
    starts, moves = _with_folded_track(11)
    true, truth = _series(starts, moves, g=G_REPEAT)
    seeds = _seeds(true, truth)  # assigned: true shifts
    res = track_series(_folded(true, MIXED), POINTS, "p0", seeds=seeds, progress=G_REPEAT)
    assert _accuracy(res, truth) == 1.0
    t0 = res.links[res.links["track"] == 0].set_index("peaklist")
    # 101 ppm is seen at 135 in the 34 ppm windows (true = seen - 34), unfolded in the 40 ppm one
    assert t0.loc["p0", "ppm_x"] == pytest.approx(135.0, abs=0.01)
    assert t0.loc["p1", "ppm_x"] == pytest.approx(101.0, abs=0.01)
    assert t0.loc["p0", "fold_x"] == -1 and t0.loc["p1", "fold_x"] == 0
    assert (res.links.loc[res.links["track"] != 0, "fold_x"] == 0).all()
    # relative to the reference's fold, at the points with the reference's width only
    assert pd.isna(t0.loc["p1", "fold_rel"])
    assert (t0.drop(index="p1")["fold_rel"] == 0).all()
    out = res.peak_table().set_index(["peaklist", "label"])
    assert out.loc[("p0", "1.HN"), "ppm_x"] == pytest.approx(101.0, abs=0.01)
    assert out.loc[("p0", "1.HN"), "fold_x"] == -1
    assert out.loc[("p4", "1.HN"), "ppm_x"] == pytest.approx(101.0 + 0.4 * G_REPEAT[4], abs=0.01)
    assert (res.tracks["fold_source"] == "given").all()
    folds = res.tracks.set_index("track")["fold"]  # the true fold at the reference
    assert folds[0] == -1 and (folds.drop(index=0) == 0).all()


def test_mixed_widths_folds_of_unassigned_seeds_inferred():
    starts, moves = _with_folded_track(11)
    true, truth = _series(starts, moves, g=G_REPEAT)
    res = track_series(_folded(true, MIXED), POINTS, "p0", progress=G_REPEAT)  # picked seeds
    assert _accuracy(_by_seed(res, truth), truth) == 1.0
    tr = res.tracks.set_index("track")
    first = _by_seed(res, truth).tracks.set_index("track")
    assert (first["fold_source"] == "inferred").all()
    k0 = _track_of(res, truth, 0)
    assert tr.loc[k0, "fold"] == -1
    assert (tr.drop(index=k0)["fold"] == 0).all()
    out = res.peak_table()
    row = out[(out["peaklist"] == "p0") & (out["track"] == k0)]
    assert row["ppm_x"].iloc[0] == pytest.approx(101.0, abs=0.01)


def test_fold_left_unknown_where_the_other_width_cannot_tell():
    starts, moves = _with_folded_track(11)
    true, truth = _series(starts, moves, g=G_REPEAT, drop={(0, 1)})
    sw = {s: (40.0 if s in ("p1", "p5") else 34.0) for s in POINTS}
    res = track_series(_folded(true, sw), POINTS, "p0", progress=G_REPEAT)
    k0 = _track_of(res, truth, 0)
    tr = res.tracks.set_index("track")
    assert pd.isna(tr.loc[k0, "fold"]) and tr.loc[k0, "fold_source"] == ""
    lk = res.links[(res.links["track"] == k0) & (res.links["point"] == 5)]
    assert (lk["confidence"].fillna(0) <= 0.5).all()
    assert lk["fold_x"].isna().all()
    # the others are told apart at p1 and are not doubted for folding
    others = res.links[(res.links["track"] != k0) & (res.links["point"] == 5)]
    assert (others["confidence"] > 0.9).all()


def test_folded_seed_not_inferred_where_a_chance_match_is_likely():
    # the other width is three points away: peaks have moved, the match distance is wide, and a
    # peak a width away could be there by chance, so the folded seed's fold stays unknown
    starts, moves = _with_folded_track(11)
    true, truth = _series(starts, moves)
    sw = {s: (40.0 if s == "p3" else 34.0) for s in POINTS}
    res = track_series(_folded(true, sw), POINTS, "p0")
    k0 = _track_of(res, truth, 0)
    tr = res.tracks.set_index("track")
    assert pd.isna(tr.loc[k0, "fold"])
    lk = res.links[(res.links["track"] == k0) & (res.links["point"] == 3)]
    assert (lk["confidence"].fillna(0) <= 0.5).all()


def test_track_crossing_the_window_edge():
    rng = np.random.default_rng(12)
    starts, moves = _grid(20, rng)
    starts[0], moves[0] = (8.30, 103.4), (0.02, -0.8)  # crosses 103 between p2 and p3
    true, truth = _series(starts, moves)
    seen = _folded(true, {s: 34.0 for s in POINTS})
    assert seen.loc[seen["peaklist"] == "p6", "ppm_x"].max() > 136
    res = track_series(seen, POINTS, "p0", seeds=_seeds(true, truth))
    assert _accuracy(res, truth) == 1.0
    crossing = [0, 0, 0, -1, -1, -1, -1]
    assert list(res.links.loc[res.links["track"] == 0, "fold_x"]) == crossing
    assert list(res.links.loc[res.links["track"] == 0, "fold_rel"]) == crossing
    res = track_series(seen, POINTS, "p0")
    assert _accuracy(_by_seed(res, truth), truth) == 1.0
    # without assignments the fold is not known, but the crossing is
    lk = res.links[res.links["track"] == _track_of(res, truth, 0)]
    assert lk["fold_x"].isna().all()
    assert list(lk["fold_rel"]) == crossing
    others = res.links[res.links["track"] != _track_of(res, truth, 0)]
    assert (others["fold_rel"].dropna() == 0).all()


def _track_of(res, truth, k):
    """The track seeded from true track ``k``'s peak at the reference (assignment-free runs)."""
    p0 = truth[(k, 0)]
    row = res.links[(res.links["point"] == 0) & (res.links["peak"] == p0)
                    & (res.links["source"] != "leftover")]  # fmt: skip
    return int(row["track"].iloc[0])


def _by_seed(res, truth):
    """``res`` with its seeded tracks renumbered by the true track of their seed (for
    `_accuracy`); leftover tracks dropped."""
    k_of = {_track_of(res, truth, k): k for k in {k for k, _ in truth}}
    links = res.links[res.links["track"].isin(k_of)].copy()
    links["track"] = links["track"].map(k_of)
    tracks = res.tracks[res.tracks["track"].isin(k_of)].copy()
    tracks["track"] = tracks["track"].map(k_of)
    return type(res)(res.peaklists, res.progress, links, tracks, res.sigma, res.scale_x,
                     res.iterations, res.resolution, res.windows)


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


def test_track_region_plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from nmrtools.plots import plot_track_region

    rng = np.random.default_rng(6)
    starts, moves = _grid(6, rng)
    spectra = {s: _spectrum(s, [(h, x, 200.0) for h, x in starts + G_TRUE[i] * moves])
               for i, s in enumerate(POINTS)}  # fmt: skip
    table = pk.concat([pick_peaks(spectra[s], s, threshold=8) for s in POINTS])
    seeds = pk.make_table([
        {"peaklist": "seeds", "peak": k + 1, "label_h_raw": f"{k + 1}.hn", "ppm_h": h, "ppm_x": x,
         "nucleus_x": "15N"} for k, (h, x) in enumerate(starts)
    ])  # fmt: skip
    res = track_series(table, POINTS, "p0", seeds=seeds, spectra=spectra)
    h0, x0 = starts[2]
    fig = plot_track_region(spectra, POINTS, (h0, x0), (0.3, 3.0), links=res.links,
                            hand={"p0": seeds}, ncols=4)  # fmt: skip
    shown = [ax for ax in fig.axes if ax.get_visible()]
    assert len(shown) == len(POINTS) and len(fig.axes) == 8  # 2 x 4 grid, one left empty
    texts = {t.get_text() for t in shown[0].texts}
    assert "3.HN" in texts  # the track's label (blue) and the hand label (red)
    assert shown[0].get_xlim()[0] > shown[0].get_xlim()[1]  # ppm axes run right to left


    from nmrtools.plots import SERIES_COLORS, contour_levels, plot_track_overlay, series_colors

    fig = plot_track_overlay(spectra, POINTS, (h0, x0), (0.3, 3.0), links=res.links,
                             labels=["3.HN"], hand={"p0": seeds})  # fmt: skip
    (ax,) = fig.axes
    assert ax.get_xlim()[0] > ax.get_xlim()[1] and ax.get_ylim()[0] > ax.get_ylim()[1]
    texts = [t.get_text() for t in ax.texts]
    assert texts.count("3.HN") == 2  # one track label, one hand label: only the track asked for
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == list(POINTS)
    col = series_colors(POINTS)
    assert col[POINTS[0]] == SERIES_COLORS[0] and col[POINTS[-1]] == SERIES_COLORS[-1]
    assert len(set(col.values())) == len(POINTS)
    many = series_colors([f"s{i}" for i in range(12)], colors={"s3": "k"})
    assert len(many) == 12 and many["s3"] == "k"
    # the whole spectrum, into given axes
    fig2, axes2 = plt.subplots(1, 2)
    assert plot_track_overlay(spectra, POINTS, ax=axes2[1], legend=False) is fig2
    lo, hi = sorted(axes2[1].get_xlim())
    assert lo < starts[:, 0].min() and hi > starts[:, 0].max()
    lv = contour_levels(1.0, top=100.0)
    assert lv[0] == 5.0 and np.allclose(lv[1:] / lv[:-1], 1.2) and 100 / 1.2 < lv[-1] <= 100
    assert len(contour_levels(1.0, top=1e9)) == 60  # the step widens rather than drawing hundreds
    assert len(contour_levels(1.0, count=15)) == 15
    assert np.allclose(contour_levels(2.0, levels=[5, 10]), [10, 20])


def test_fading_peak_gets_placeholders_and_repicks():
    rng = np.random.default_rng(6)
    starts, moves = _grid(12, rng)
    heights = np.full((12, len(POINTS)), 200.0)
    heights[3, 2:5] = [4.0, 0.0, 4.0]  # fades below the picking threshold, then returns
    spectra = {}
    for i, s in enumerate(POINTS):
        pos = starts + G_TRUE[i] * moves
        spectra[s] = _spectrum(s, [(h, x, heights[k, i]) for k, (h, x) in enumerate(pos)])
    table = pk.concat([pick_peaks(spectra[s], s, threshold=8) for s in POINTS])
    seeds = pk.make_table([
        {"peaklist": "seeds", "peak": k + 1, "label_h_raw": f"{k + 1}.hn", "ppm_h": h, "ppm_x": x,
         "nucleus_x": "15N"} for k, (h, x) in enumerate(starts)
    ])  # fmt: skip
    res = track_series(table, POINTS, "p0", seeds=seeds, spectra=spectra)
    t3 = res.links[res.links["track"] == 3].set_index("point")
    assert t3.loc[3, "source"] == "placeholder"
    assert abs(t3.loc[3, "intensity"]) < 5  # the value at the predicted position: noise
    assert set(t3.loc[[2, 4], "source"]) <= {"repicked", "placeholder"}
    assert t3.loc[[0, 1, 5, 6], "source"].eq("picked").all()
    # output table: placeholders numbered after the picked peaks, with a comment
    out = res.peak_table()
    p3 = out[(out["peaklist"] == "p3") & (out["track"] == 3)].iloc[0]
    assert p3["comment"].startswith("placeholder") and p3["label"] == "4.HN"
    assert p3["peak"] > pk.peaklist_rows(table, "p3")["peak"].max()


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
    assert confident_wrong < 12  # 6 when written (7 before the intensity doubt)
    assert np.all(np.diff(res.progress) > 0)
    # 9 is sent to weak peaks 2 ppm away below 298K (wrong): weak links, doubted from 293K out
    l9 = res.links[res.links["label"] == "9.HN"].set_index("peaklist")["confidence"]
    assert (l9[["283K", "288K", "293K"]] <= 0.3).all()
    # optional: two more starts; the reference start is still kept, and where another start's
    # path for a track is about as cheap, its links are doubted
    more = track_series(picked, temps, "298K", seeds=hand["298K"], spectra=spectra, starts=3)
    acc3, confident_wrong3 = _score(more, picked, hand, temps)
    assert acc3 == acc
    assert confident_wrong3 <= 2  # 1 when written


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
    p = pk.peaklist_rows(picked, "298K")
    h = hand["298K"]
    dist, j = cKDTree(np.c_[p["ppm_h"], p["ppm_x"] / 5]).query(np.c_[h["ppm_h"], h["ppm_x"] / 5])
    peak_label = {int(p["peak"].iloc[jj]): lab for lab, dd, jj in
                  zip(h["label"], dist, j, strict=True) if dd < 0.01}  # fmt: skip
    start = res.links[res.links["peaklist"] == "298K"].set_index("track")["peak"]
    label = {k: peak_label.get(int(v)) for k, v in start.items() if pd.notna(v)}
    res.links["label"] = res.links["track"].map(label)
    others = [t for t in temps if t != "298K"]
    acc, confident_wrong = _score(res, picked, hand, others)
    assert acc > 0.95  # 96.1% when written (96.8% before the cheapest round was kept)
    assert confident_wrong < 12  # 8 when written (10 before)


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


def _score(res, picked, hand, peaklists, spectra=None, skip=None):
    """Fraction of hand-assigned peaks (on a picked peak) whose track has that peak, and the
    number of wrong links with confidence above 0.9. ``skip``: labels per point left out (hand
    peaks left where the previous list had them, which may not have been moved)."""
    links = res.links
    ok = n = wrong_sure = 0
    for s in peaklists:
        h = hand[s]
        x = h["ppm_x"].to_numpy()
        if spectra is not None:
            x = spectra[s].axes[0].fold(x)[0]
        p = pk.peaklist_rows(picked, s)
        dist, j = cKDTree(np.c_[p["ppm_h"], p["ppm_x"] / 5]).query(np.c_[h["ppm_h"], x / 5])
        lt = links[(links["peaklist"] == s) & links["label"].notna()]
        lt = lt.drop_duplicates("label").set_index("label")
        left_out = (skip or {}).get(s, set())
        for lab, dd, jj in zip(h["label"], dist, j, strict=True):
            if dd >= 0.01 or pd.isna(lab) or lab not in lt.index or lab in left_out:
                continue
            n += 1
            row = lt.loc[lab]
            good = pd.notna(row["peak"]) and int(row["peak"]) == int(p["peak"].iloc[jj])
            ok += good
            wrong_sure += (not good) and row["confidence"] > 0.9
    return ok / n, wrong_sure


def _unmoved(hand, peaklists):
    """Labels per point whose hand position is exactly that of the previous list: possibly
    copied forward without being moved (the owner: this happens in the titration lists)."""
    out = {peaklists[0]: set()}
    for a, b in zip(peaklists, peaklists[1:], strict=False):
        pa, pb = hand[a].set_index("label"), hand[b].set_index("label")
        c = pa.index.intersection(pb.index)
        same = ((pa.loc[c, "ppm_h"] - pb.loc[c, "ppm_h"]).abs() < 1e-4) & (
            (pa.loc[c, "ppm_x"] - pb.loc[c, "ppm_x"]).abs() < 1e-3)  # fmt: skip
        out[b] = set(c[same.to_numpy()])
    return out


def _hand(path, peaklist):
    h = io.read_xpk(path, peaklist)
    return h[h["resid"].notna() & ~h["label"].duplicated(keep=False)].reset_index(drop=True)


# the consolidated titrations are at the top level of nmrdata (nmrdata/titrations has older
# copies: the same spectra, but the Jan 2015 cnAD 0.28 list, before 99 was moved 0.54 ppm)
CNAD = DATA / "cnAD_ABD1"


@pytest.mark.skipif(not (CNAD / "hsqc/cnAD_ABD1_ratio4p8.xpk").exists(),
                    reason="cnAD/ABD1 data not present")  # fmt: skip
def test_gcn4_cnad_titration():
    # 15N cnAD (disordered, crowded) titrated with ABD1; hand lists at ratio Inf, 4.8, 0.28
    names = [f"cnAD_ABD1_ratio{r}" for r in
             ("Inf", "11p2", "4p8", "3p1", "2p0", "1p1", "0p67", "0p5", "0p28")]  # fmt: skip
    spectra = {n: io.read_spectrum(CNAD / f"{n}.nv") for n in names}
    picked = pk.concat([pick_peaks(spectra[n], n, threshold=5) for n in names])
    listed = [names[0], names[2], names[-1]]
    hand = {n: _hand(CNAD / f"hsqc/{n}.xpk", n) for n in listed}
    res = track_series(picked, names, names[0], seeds=hand[names[0]], spectra=spectra)
    acc, confident_wrong = _score(res, picked, hand, names[-1:], spectra)
    assert acc > 0.72  # 75.9% when written (44 of 58 end-point peaks on a picked peak)
    assert confident_wrong <= 4  # 2 when written: the disagreements are flagged
    # ratio 4.8: 45 of 116 hand peaks are where the free list has them; score the rest
    skip = _unmoved(hand, listed)
    acc, confident_wrong = _score(res, picked, hand, names[2:3], spectra, skip)
    assert acc > 0.92  # 97.5% when written (the 45 left in place: all agree)
    assert confident_wrong <= 3  # 1 when written


NAD = DATA / "nAD_ABD1"
CAD_2009 = DATA / "titrations/cAD_ABD1"


@pytest.mark.skipif(not ((CNAD / "hsqc/cnAD_ABD1_ratio4p8.xpk").exists()
                         and (NAD / "hsqc/nAD_ABD1_ratio0p57.xpk").exists()
                         and (CAD_2009 / "gcn+3xgal11.xpk").exists()),
                    reason="cnAD, nAD or cAD titration data not present")  # fmt: skip
def test_gcn4_cnad_with_anchors_from_the_halves():
    # optional mode: the isolated halves (nAD 1-100, cAD 101-134, titrated with ABD1) give each
    # cnAD residue an expected end position: its free position plus the half's change
    names = [f"cnAD_ABD1_ratio{r}" for r in
             ("Inf", "11p2", "4p8", "3p1", "2p0", "1p1", "0p67", "0p5", "0p28")]  # fmt: skip
    spectra = {n: io.read_spectrum(CNAD / f"{n}.nv") for n in names}
    picked = pk.concat([pick_peaks(spectra[n], n, threshold=5) for n in names])
    hand = {n: _hand(CNAD / f"hsqc/{n}.xpk", n) for n in (names[0], names[-1])}
    seeds = hand[names[0]]
    anchors = pd.concat([
        anchors_from_template(seeds, _hand(NAD / "hsqc/nAD_ABD1_ratioInf.xpk", "n0"),
                              _hand(NAD / "hsqc/nAD_ABD1_ratio0p57.xpk", "n1"), names[-1]),
        anchors_from_template(seeds, _hand(CAD_2009 / "gcn4-alone-adj.xpk", "c0"),
                              _hand(CAD_2009 / "gcn+3xgal11.xpk", "c1"), names[-1]),
    ])  # fmt: skip
    assert len(anchors) == 116  # 88 from nAD, 28 from cAD
    res = track_series(picked, names, names[0], seeds=seeds, spectra=spectra, anchors=anchors,
                       fast_scale="auto")  # fmt: skip
    acc, confident_wrong = _score(res, picked, hand, names[-1:], spectra)
    assert acc > 0.8  # 86% when written (76% without anchors; 78% with them, without fast movers)
    assert confident_wrong == 0  # 2 without anchors


@pytest.mark.skipif(not (NAD / "hsqc/nAD_ABD1_ratio0p57.xpk").exists(),
                    reason="nAD/ABD1 data not present")  # fmt: skip
def test_nad_abd1_titration():
    # 15N nAD (1-100, disordered) titrated with ABD1; hand lists at every point
    names = [f"nAD_ABD1_ratio{r}" for r in ("Inf", "9p9", "5p0", "3p1", "2p1", "1p0", "0p57")]
    spectra = {n: io.read_spectrum(NAD / f"hsqc/{n}.nv") for n in names}
    picked = pk.concat([pick_peaks(spectra[n], n, threshold=5) for n in names])
    hand = {n: _hand(NAD / f"hsqc/{n}.xpk", n) for n in names}
    res = track_series(picked, names, names[0], seeds=hand[names[0]], spectra=spectra)
    unmoved = _unmoved(hand, names)
    moved = {s: set(hand[s]["label"]) - unmoved[s] for s in names}
    acc, confident_wrong = _score(res, picked, hand, names[1:], spectra, unmoved)
    assert acc > 0.87  # 89.2% when written; the large disagreements are around 88-100
    assert confident_wrong <= 7  # 4 when written (8 before the cheapest round was kept)
    acc, confident_wrong = _score(res, picked, hand, names[1:], spectra, moved)
    assert acc > 0.97  # 99.4% of the hand peaks left in place
    # 94 (in the binding region) shares 80's peak in the free spectrum and stays on it while its
    # own peaks lead away, unclaimed at the first points: in doubt, not confident
    l94 = res.links[res.links["label"] == "94.HN"].sort_values("point")
    assert (l94["confidence"].iloc[1:] < 0.2).all()
    plain = track_series(picked, names, names[0], seeds=hand[names[0]], spectra=spectra,
                         doubt_shared=False, intensity_doubt=False)  # fmt: skip
    p94 = plain.links[plain.links["label"] == "94.HN"].sort_values("point")
    assert (p94["confidence"].iloc[1:] > 0.75).all()  # 0.81 without either check
    by_intensity = track_series(picked, names, names[0], seeds=hand[names[0]], spectra=spectra,
                                doubt_shared=False)  # fmt: skip
    i94 = by_intensity.links[by_intensity.links["label"] == "94.HN"].sort_values("point")
    assert (i94["confidence"].iloc[1:] < 0.2).all()  # 80's peak loses 94's share of intensity
    # 90 shares 4's peak from ratio 9.9 and leaves it, unpicked, from 3.1 (3D-confirmed at the
    # bound end): the shared peak loses about half its intensity, so 4 and 90 are in doubt there
    for lab in ("90.HN", "4.HN"):
        lk = res.links[res.links["label"] == lab].set_index("peaklist")["confidence"]
        assert (lk[names[4:]] < 0.1).all() and (lk[names[1:3]] > 0.9).all()
    assert (plain.links[plain.links["label"] == "90.HN"]["confidence"] > 0.9).all()
    # fast movers (opt-in): the binding region (90s) steps 15-50 times further than the median
    fast = track_series(picked, names, names[0], seeds=hand[names[0]], spectra=spectra,
                        fast_scale="auto")  # fmt: skip
    acc_fast, _ = _score(fast, picked, hand, names[1:], spectra, unmoved)
    assert acc_fast > 0.9  # 90.6% when written
    links = fast.links.set_index(["label", "point"])
    on_95 = 0
    for i, n in enumerate(names):
        h, t = hand[n].set_index("label").loc["95.HN"], links.loc[("95.HN", i)]
        on_95 += np.hypot(h["ppm_h"] - t["ppm_h"], (h["ppm_x"] - t["ppm_x"]) / 5) < 0.02
    assert on_95 >= 5  # 6 of 7 when written (1 without: it stepped 0.14 ppm at the first point)
