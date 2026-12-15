# SPDX-License-Identifier: GPL-3.0-or-later
"""Assignment transfer: synthetic lists with known answers, and the owner's GCN4 constructs
(nAD, cAD and mini-nAD to cnAD and back; skipped when absent)."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from nmrtools import io
from nmrtools import peaks as pk
from nmrtools.picking import pick_peaks
from nmrtools.sites import map_residues, mapping_sites, site_factors
from nmrtools.tracking import anchors_from_template
from nmrtools.transfer import transfer_assignments

DATA = Path(os.environ.get("NMRTOOLS_TESTDATA", "/data/tuttle/nmrdata"))


def _lists(n=40, offset=(0.0, 0.0), noise=0.003, seed=0, drop=()):
    """An assigned source list and an unassigned target: the same residues, shifted by a
    referencing ``offset`` with some noise, peak numbers shuffled; ``drop`` residues missing."""
    rng = np.random.default_rng(seed)
    h = rng.uniform(7.0, 10.0, n)
    x = rng.uniform(105.0, 130.0, n)
    src = pk.make_table([{"peaklist": "src", "peak": i + 1, "label_h_raw": f"{i + 1}.hn",
                          "label_x_raw": f"{i + 1}.n", "ppm_h": h[i], "ppm_x": x[i],
                          "nucleus_x": "15N"} for i in range(n)])  # fmt: skip
    keep = [i for i in range(n) if i + 1 not in drop]
    order = rng.permutation(keep)
    truth = {}
    rows = []
    for p, i in enumerate(order, start=1):
        truth[f"{i + 1}.HN"] = p
        rows.append({"peaklist": "tgt", "peak": p, "nucleus_x": "15N",
                     "ppm_h": h[i] + offset[0] + rng.normal(scale=noise),
                     "ppm_x": x[i] + offset[1] + rng.normal(scale=5 * noise)})  # fmt: skip
    return src, pk.make_table(rows), truth


def _right(res, truth):
    a = res.assignments.set_index("label")
    return {lab: pd.notna(a.loc[lab, "peak"]) and int(a.loc[lab, "peak"]) == p
            for lab, p in truth.items()}  # fmt: skip


def test_transfer_recovers_labels_and_offset():
    src, tgt, truth = _lists(offset=(0.03, -0.4), drop={5})
    res = transfer_assignments(src, tgt)
    assert all(_right(res, truth).values())
    a = res.assignments.set_index("label")
    assert pd.isna(a.loc["5.HN", "peak"])  # its peak is missing from the target
    assert res.offset[0] == pytest.approx(0.03, abs=0.003)
    assert res.offset[1] == pytest.approx(-0.4, abs=0.03)
    assert (a.drop("5.HN")["confidence"] > 0.9).all()
    assert a["spread"].iloc[0] == pytest.approx(0.005, abs=0.003)  # from the noise


def test_ambiguous_transfers_are_in_doubt():
    src, tgt, truth = _lists(noise=0.001)
    # residues 1 and 2 expected 0.01 ppm apart, with their target peaks swapped halfway
    src.loc[src["label"] == "2.HN", ["ppm_h", "ppm_x"]] = (
        src.loc[src["label"] == "1.HN", ["ppm_h", "ppm_x"]].to_numpy() + [0.01, 0.0])
    p1, p2 = truth["1.HN"], truth["2.HN"]
    base = src.loc[src["label"] == "1.HN", ["ppm_h", "ppm_x"]].to_numpy()[0]
    tgt.loc[tgt["peak"] == p1, ["ppm_h", "ppm_x"]] = base + [0.006, 0.0]
    tgt.loc[tgt["peak"] == p2, ["ppm_h", "ppm_x"]] = base + [0.004, 0.0]
    res = transfer_assignments(src, tgt, spread=0.01, fit_offset=False)
    a = res.assignments.set_index("label")
    assert (a.loc[["1.HN", "2.HN"], "confidence"] < 0.7).all()
    assert (a.drop(["1.HN", "2.HN"])["confidence"] > 0.9).all()


def test_mapping_renumbers_the_source():
    src, tgt, truth = _lists(n=20)
    res = transfer_assignments(src, tgt, mapping=lambda r: r + 100)
    a = res.assignments.set_index("label")
    assert a.index.str.startswith("1").all() and "101.HN" in a.index
    assert int(a.loc["101.HN", "peak"]) == truth["1.HN"]
    assert a.loc["101.HN", "label_h_raw"] == "101.hn"
    # residues a mapping leaves out are not transferred (not kept under their own number)
    res = transfer_assignments(src, tgt, mapping={r: r + 100 for r in range(1, 11)})
    assert sorted(res.assignments["resid"]) == list(range(101, 111))
    res = transfer_assignments(src, tgt, mapping=lambda r: None if r == 4 else r)
    assert "4.HN" not in set(res.assignments["label"]) and len(res.assignments) == 19


def test_spread_scale_and_errors():
    src, tgt, truth = _lists(n=20)
    res = transfer_assignments(src, tgt, spread=0.01, spread_scale={"3.HN": 4.0})
    a = res.assignments.set_index("label")
    assert a.loc["3.HN", "spread"] == pytest.approx(0.04)
    with pytest.raises(ValueError, match="one peak list"):
        transfer_assignments(src, pk.concat([tgt, tgt.assign(peaklist="other")]))
    with pytest.raises(ValueError, match="auto"):
        transfer_assignments(src, tgt, spread="fit")


def test_peak_table_labels_confident_transfers_and_lists_shared_peaks():
    src, tgt, truth = _lists(n=10, noise=0.0005)
    # residues 1 and 2 on one unresolved target peak
    p1, p2 = truth["1.HN"], truth["2.HN"]
    src.loc[src["label"] == "2.HN", ["ppm_h", "ppm_x"]] = (
        src.loc[src["label"] == "1.HN", ["ppm_h", "ppm_x"]].to_numpy() + [0.005, 0.0])
    tgt = tgt[tgt["peak"] != p2].reset_index(drop=True)
    res = transfer_assignments(src, tgt, spread=0.01, fit_offset=False)
    a = res.assignments.set_index("label")
    assert int(a.loc["1.HN", "peak"]) == p1 == int(a.loc["2.HN", "peak"])
    assert a.loc["1.HN", "shared_with"] == "2.HN"
    out = res.peak_table(tgt, min_confidence=0.0)
    shared = out[out["comment"] == f"shares peak {p1}"]
    assert len(shared) == 1 and shared["peak"].iloc[0] == tgt["peak"].max() + 1
    assert set(out.loc[out["peak"] == p1, "label"]) | set(shared["label"]) == {"1.HN", "2.HN"}
    assert out["label"].notna().sum() == 10


def test_sites_from_a_mapping_and_their_reach():
    def mini(r):
        return r if r <= 20 else r - 20 if 41 <= r <= 51 else r - 29 if r >= 61 else None

    assert mapping_sites(mini, range(3, 101)) == [20.5, 31.5]
    assert mapping_sites(lambda r: r + 100, range(1, 50)) == []
    assert mapping_sites(None, range(1, 50)) == []
    assert mapping_sites({1: 1, 2: 2, 3: 5}, [1, 3]) == [2.5, 4.5]  # an insertion
    f = site_factors(range(75, 110), [100.5, 83], width=4, factor=3.0)
    assert [r for r, v in f.items() if v > 1] == [*range(79, 88), *range(97, 105)]
    assert set(f.values()) == {1.0, 3.0}
    src, _, _ = _lists(n=10)
    kept = map_residues(src, {r: r + 10 for r in range(1, 6)})
    assert sorted(kept["resid"]) == [11, 12, 13, 14, 15]


def test_sites_loosen_and_cap_nearby_transfers():
    src, tgt, truth = _lists(n=20)
    res = transfer_assignments(src, tgt, spread=0.01, sites=[10])
    a = res.assignments.set_index("resid")
    near = a.loc[6:14]
    assert near["near_site"].all() and not a.drop(range(6, 15))["near_site"].any()
    assert np.allclose(near["spread"], 0.04) and (near["confidence"] <= 0.5).all()
    assert (a.drop(range(6, 15))["confidence"] > 0.9).all()
    assert all(_right(res, truth).values())  # still transferred, as proposals


def test_anchors_from_template_with_mapping_and_sites():
    seeds, _, _ = _lists(n=12)
    t0 = map_residues(seeds, lambda r: r + 100).assign(peaklist="t0")  # the template numbered +100
    t1 = t0.assign(peaklist="t1", ppm_h=t0["ppm_h"] + 0.1)
    a = anchors_from_template(seeds, t0, t1, "end", mapping=lambda r: r - 100, sites=[6],
                              site_width=1, site_factor=5.0)  # fmt: skip
    a = a.set_index("label")
    assert len(a) == 12
    np.testing.assert_allclose(a["ppm_h"] - seeds.set_index("label").loc[a.index, "ppm_h"], 0.1)
    assert list(a.loc[["5.HN", "6.HN", "7.HN", "8.HN"], "spread"]) == [0.15, 0.15, 0.15, 0.03]


# ------------------------------------------------------------------------------------------------
# GCN4 constructs: nAD (1-100), cAD (101-134), cnAD (1-134), mini-nAD (nAD with 21-40 and 52-60
# deleted, numbered on its own: nAD 1-20 as is, 41-51 -> 21-31, 61-100 -> 32-71)

CNAD, NAD = DATA / "cnAD_ABD1", DATA / "nAD_ABD1"
CAD_2009, MINI = DATA / "titrations/cAD_ABD1", DATA / "titrations/mnAD_ABD2"


def _hand(path, peaklist):
    h = io.read_xpk(path, peaklist)
    return h[h["resid"].notna() & ~h["label"].duplicated(keep=False)].reset_index(drop=True)


def _score(res, spectrum, picked, hand):
    """Of the target's hand labels on a picked peak: number transferred, right, and the number
    of wrong transfers with confidence above 0.9 (and the number above 0.9)."""
    x = spectrum.axes[0].fold(hand["ppm_x"].to_numpy())[0]
    d, j = cKDTree(np.c_[picked["ppm_h"], picked["ppm_x"] / 5]).query(np.c_[hand["ppm_h"], x / 5])
    truth = {lab: int(picked["peak"].iloc[jj]) for lab, dd, jj in
             zip(hand["label"], d, j, strict=True) if dd < 0.01}  # fmt: skip
    a = res.assignments.set_index("label")
    a = a.loc[a.index.intersection(list(truth))]
    got = a["peak"].notna()
    right = got & (a["peak"].fillna(-1).astype(int) == pd.Series(truth).reindex(a.index))
    sure = got & (a["confidence"] > 0.9)
    return int(got.sum()), int(right.sum()), int((sure & ~right).sum()), int(sure.sum())


def _run(source, spectrum_path, hand_path, **kw):
    spectrum = io.read_spectrum(spectrum_path)
    picked = pick_peaks(spectrum, "target", threshold=5)
    res = transfer_assignments(source, picked, **kw)
    return res, _score(res, spectrum, picked, _hand(hand_path, "hand"))


@pytest.mark.skipif(not (CNAD / "hsqc/cnAD_ABD1_ratio0p28.xpk").exists()
                    or not (NAD / "hsqc/nAD_ABD1_ratio0p57.xpk").exists(),
                    reason="cnAD or nAD data not present")  # fmt: skip
def test_nad_to_cnad():
    # nAD's C-terminus (100) is not an end in cnAD: a site at 100.5 (cnAD 99 sits 0.07 ppm from
    # nAD 99, next to an unassigned peak; the terminal 100 moves 1.2 ppm)
    free = _hand(NAD / "hsqc/nAD_ABD1_ratioInf.xpk", "nAD")
    res, (got, right, sure_wrong, sure) = _run(free, CNAD / "cnAD_ABD1_ratioInf.nv",
                                               CNAD / "hsqc/cnAD_ABD1_ratioInf.xpk",
                                               sites=[100.5])  # fmt: skip
    assert right >= 0.95 * got and got >= 50  # 51 of 53 when written (57 scorable)
    assert sure_wrong == 0 and sure >= 45  # 51 confident when written
    assert res.offset[1] == pytest.approx(0.01, abs=0.02)
    a = res.assignments.set_index("label")
    assert a.loc["99.HN", "near_site"] and a.loc["99.HN", "confidence"] <= 0.5
    # without the site, 99 goes to that peak with confidence 1
    plain, (_, _, sure_wrong_plain, _) = _run(free, CNAD / "cnAD_ABD1_ratioInf.nv",
                                              CNAD / "hsqc/cnAD_ABD1_ratioInf.xpk")  # fmt: skip
    assert sure_wrong_plain == 1
    # bound: nAD at ratio 0.57 to cnAD at 0.28 (both near saturation)
    bound = _hand(NAD / "hsqc/nAD_ABD1_ratio0p57.xpk", "nAD")
    res, (got, right, sure_wrong, sure) = _run(bound, CNAD / "cnAD_ABD1_ratio0p28.nv",
                                               CNAD / "hsqc/cnAD_ABD1_ratio0p28.xpk",
                                               sites=[100.5])  # fmt: skip
    assert right >= 0.9 * got and got >= 40  # 41 of 44 when written
    assert sure_wrong == 0 and sure >= 30  # 38 confident when written


@pytest.mark.skipif(not (CAD_2009 / "gcn4-alone-adj.xpk").exists()
                    or not (CNAD / "hsqc/cnAD_ABD1_ratioInf.xpk").exists(),
                    reason="cAD or cnAD data not present")  # fmt: skip
def test_cad_2009_to_cnad_2014():
    # another sample, spectrometer setup and salt five years earlier; same residues
    free = _hand(CAD_2009 / "gcn4-alone-adj.xpk", "cAD")
    res, (got, right, sure_wrong, sure) = _run(free, CNAD / "cnAD_ABD1_ratioInf.nv",
                                               CNAD / "hsqc/cnAD_ABD1_ratioInf.xpk",
                                               sites=[100.5])  # fmt: skip
    assert right == got == 18 and sure_wrong == 0  # all 18 scorable, all confident


def _nad_to_mini(r):
    return r if r <= 20 else r - 20 if 41 <= r <= 51 else r - 29 if r >= 61 else None


@pytest.mark.skipif(not (MINI / "mGcn4-Nhsqc-ABD2-0.xpk").exists()
                    or not (NAD / "hsqc/nAD_ABD1_ratioInf.xpk").exists(),
                    reason="mini-nAD or nAD data not present")  # fmt: skip
def test_nad_to_mini_nad_across_deletions():
    free = _hand(NAD / "hsqc/nAD_ABD1_ratioInf.xpk", "nAD")  # deleted residues: mapped to None
    # the junctions (mini 20.5, 31.5) come from the mapping: residues within 4 are loosened and
    # their transfers kept below 0.5 confidence
    res, (got, right, sure_wrong, sure) = _run(
        free, MINI / "mgcn4-abd2-0-Nhsqc.nv", MINI / "mGcn4-Nhsqc-ABD2-0.xpk",
        mapping=_nad_to_mini)  # fmt: skip
    assert res.assignments["near_site"].sum() == 14
    assert sure >= 25 and sure_wrong <= 2  # 31 confident, 1 wrong when written
    # without sites, many confident transfers near the junctions are wrong
    res, (_, _, sure_wrong_plain, _) = _run(
        free, MINI / "mgcn4-abd2-0-Nhsqc.nv", MINI / "mGcn4-Nhsqc-ABD2-0.xpk",
        mapping=_nad_to_mini, site_width=-1)  # fmt: skip
    assert sure_wrong_plain >= 8  # 10 when written
