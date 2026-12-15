# SPDX-License-Identifier: GPL-3.0-or-later
"""Folded heteronucleus shifts: the window columns, setting folds, the comparison warning."""

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nmrtools import compare, folding, io
from nmrtools import peaks as pk
from nmrtools.picking import pick_peaks
from nmrtools.spectrum import Axis, Spectrum

DATA = Path(os.environ.get("NMRTOOLS_TESTDATA", "/data/tuttle/nmrdata"))
CNAD = DATA / "cnAD_ABD1"

TOP, SW = 38.3, 35.0  # a narrow 13C window: (3.3, 38.3]


@pytest.mark.parametrize(
    "true, observed, k",
    [(20.0, 20.0, 0), (42.18, 7.18, 1), (74.2, 4.2, 2), (2.0, 37.0, -1), (TOP, TOP, 0),
     (TOP - SW, TOP, -1)],
)  # fmt: skip
def test_fold_shift(true, observed, k):
    o, n = folding.fold_shift(true, TOP, SW)
    assert o == pytest.approx(observed) and n == k
    assert o + n * SW == pytest.approx(true)


def test_fold_shift_array():
    o, k = folding.fold_shift(np.array([20.0, 42.18, 74.2]), TOP, SW)
    np.testing.assert_allclose(o, [20.0, 7.18, 4.2])
    assert list(k) == [0, 1, 2]


def test_axis_window():
    ax = Axis("13C", 256, 125.76, 4401.4, ref_ppm=38.24, ref_point=0.0)
    assert ax.sw_ppm == pytest.approx(35.0, abs=0.01)
    assert ax.top == pytest.approx(38.24 + ax.ppm_per_point / 2)
    # every point of the spectrum is in its own window, unfolded
    obs, k = ax.fold(ax.ppm_scale())
    assert (k == 0).all()
    np.testing.assert_allclose(obs, ax.ppm_scale())
    assert ax.fold(42.18)[1] == 1


def _table():
    """A narrow-window list of picked peaks (positions as seen) and an assigned list."""
    picked = pk.make_table(
        [
            {
                "peaklist": "narrow",
                "peak": p,
                "ppm_h": h,
                "ppm_x": x,
                "nucleus_x": "13C",
                "sw_x": SW,
                "top_x": TOP,
            }  # fmt: skip
            for p, h, x in [(1, 2.99, 7.18), (2, 0.85, 22.0), (3, 4.10, 4.20)]
        ]
    )
    assigned = pk.make_table(
        [
            {
                "peaklist": "assigned",
                "peak": p,
                "label_h_raw": lab,
                "ppm_h": h,
                "ppm_x": x,
                "nucleus_x": "13C",
                "sw_x": SW,
                "top_x": TOP,
            }  # fmt: skip
            for p, lab, h, x in [(1, "{10.he2}", 2.99, 42.18), (2, "{20.hd11}", 0.85, 22.0)]
        ]
    )
    return pk.concat([picked, assigned])


def test_columns_and_true_shifts():
    t = _table()
    assert {"sw_x", "top_x", "fold_x"} <= set(t.columns)
    assert str(t["fold_x"].dtype) == "Int64" and t["fold_x"].isna().all()
    # assigned peaks carry true shifts; picked positions are as seen
    assert list(folding.true_shift_known(t)) == [False, False, False, True, True]
    np.testing.assert_allclose(folding.observed_x(t), [7.18, 22.0, 4.2, 7.18, 22.0])


def test_fill_folds():
    t = folding.fill_folds(_table())
    assert list(pk.peaklist_rows(t, "assigned")["fold_x"]) == [1, 0]
    assert pk.peaklist_rows(t, "narrow")["fold_x"].isna().all()


def test_set_folds():
    t = folding.set_folds(_table(), "narrow", {1: 1, 3: 2})
    rows = pk.peaklist_rows(t, "narrow")
    np.testing.assert_allclose(rows["ppm_x"], [42.18, 22.0, 74.2])
    assert list(rows["fold_x"].fillna(-99)) == [1, -99, 2]
    np.testing.assert_allclose(folding.observed_x(rows), [7.18, 22.0, 4.2])
    # replacing a fold works from the observed position
    t2 = folding.set_folds(t, "narrow", {1: 0})
    assert pk.peaklist_rows(t2, "narrow")["ppm_x"].iloc[0] == pytest.approx(7.18)
    # one number for all peaks of unknown fold
    t3 = folding.set_folds(t, "narrow", 0)
    assert list(pk.peaklist_rows(t3, "narrow")["fold_x"]) == [1, 0, 2]


def test_set_folds_refusals():
    t = _table()
    with pytest.raises(ValueError, match="assigned"):
        folding.set_folds(t, "assigned", {1: 1})
    with pytest.raises(KeyError, match="no peak 9"):
        folding.set_folds(t, "narrow", {9: 1})
    with pytest.raises(KeyError, match="no peak list"):
        folding.set_folds(t, "other", 0)
    t.loc[t["peaklist"] == "narrow", "sw_x"] = np.nan
    with pytest.raises(ValueError, match="sw_x"):
        folding.set_folds(t, "narrow", {1: 1})


def test_folds_from_reference(caplog):
    t = _table()
    full = pk.make_table(
        [
            {"peaklist": "full", "peak": p, "ppm_h": h, "ppm_x": x, "nucleus_x": "13C"}
            for p, h, x in [(1, 2.99, 42.2), (2, 0.85, 22.05), (3, 4.10, 74.25), (4, 4.10, 39.2)]
        ]
    )
    t = pk.concat([t, full])
    with caplog.at_level(logging.WARNING):
        folds = folding.folds_from_reference(t, "narrow", "full")
    # peak 3 matches at k=1 (39.2) and k=2 (74.25): ambiguous, left out
    assert folds == {1: 1, 2: 0}
    assert "more than one fold" in caplog.text


def test_check_windows(caplog):
    t = _table()
    wide = pk.peaklist_rows(t, "narrow").assign(peaklist="wide", sw_x=70.0, top_x=77.8)
    t2 = pk.concat([t, wide])
    with caplog.at_level(logging.WARNING):
        msgs = folding.check_windows(t2, ["narrow", "wide"])
    assert len(msgs) == 1 and "different heteronucleus windows" in msgs[0]
    assert "narrow 3.30-38.30 ppm" in msgs[0]
    # the same window: no warning
    assert folding.check_windows(t, ["narrow", "narrow"]) == []
    # true shifts outside the window of a list with unknown folds
    msgs = folding.check_windows(t, ["narrow", "assigned"])
    assert len(msgs) == 1 and "1 true shifts of assigned" in msgs[0]
    # nothing to warn about once the folds are known
    known = folding.set_folds(t, "narrow", {1: 1, 2: 0, 3: 2})
    assert folding.check_windows(known, ["narrow", "assigned"]) == []


def test_csd_warns_once(caplog):
    t = _table()
    with caplog.at_level(logging.WARNING, logger="nmrtools.folding"):
        compare.csd_matrix(t, ["narrow", "assigned"])
    assert caplog.text.count("true shifts of assigned") == 1


CHSQC = """label dataset sw sf
1H 13C
c.nv
8000 4401.4
600.13 125.76

1H.L 1H.P 1H.W 1H.B 1H.E 1H.J 1H.U 13C.L 13C.P 13C.W 13C.B 13C.E 13C.J 13C.U vol int stat comment flag0
0 {5.ha} 4.30 0.02 0.03 ++ {0.0} {} {5.ca} 55.0 0.2 0.3 ++ {0.0} {} 0.0 1.0 0 {} 0
"""


def test_xpk_spectral_width(tmp_path):
    p = tmp_path / "c.xpk"
    p.write_text(CHSQC)
    t = io.read_xpk(p)
    assert t["sw_x"].iloc[0] == pytest.approx(4401.4 / 125.76)
    assert t["top_x"].isna().all() and t["fold_x"].isna().all()


def test_picker_records_window_and_excludes():
    data = np.zeros((64, 128), np.float32)
    data[20, 30] = data[40, 64] = 100.0
    axes = (Axis("13C", 64, 125.76, 4401.4, 38.24), Axis("H", 128, 600.0, 6000.0, 10.0))
    s = Spectrum(data, axes)
    t = pick_peaks(s, noise=1.0)
    assert len(t) == 2
    assert t["sw_x"].iloc[0] == pytest.approx(s.axes[0].sw_ppm)
    assert t["top_x"].iloc[0] == pytest.approx(s.axes[0].top)
    assert t["fold_x"].isna().all()
    h = float(s.axes[1].ppm(64))
    t2 = pick_peaks(s, noise=1.0, exclude={"1H": [(h - 0.05, h + 0.05)]})
    assert len(t2) == 1 and t2["ppm_h"].iloc[0] == pytest.approx(float(s.axes[1].ppm(30)))


@pytest.mark.skipif(not (CNAD / "cnAD_ABD1_chsqcRatio0p28fullSW.nv").exists(),
                    reason="cnAD/ABD1 CHSQCs not present")  # fmt: skip
def test_folds_from_full_width_chsqc():
    water = {"1H": [(4.65, 4.85)]}
    narrow = pick_peaks(io.read_spectrum(CNAD / "cnAD_ABD1_chsqcRatio0p28.nv"), "narrow",
                        threshold=10, sign="both", exclude=water)  # fmt: skip
    full = pick_peaks(io.read_spectrum(CNAD / "cnAD_ABD1_chsqcRatio0p28fullSW.nv"), "full",
                      threshold=10, sign="both", exclude=water)  # fmt: skip
    t = pk.concat([narrow, full])
    folds = folding.folds_from_reference(t, "narrow", "full")
    assert len(folds) > 0.85 * len(narrow)
    assert sum(1 for k in folds.values() if k == 1) > 80
    t = folding.set_folds(t, "narrow", folds)
    rows = pk.peaklist_rows(t, "narrow")
    # Lys CE: seen at 2.99/7.18 ppm, true shift 42.2 ppm
    lys = rows[(rows["ppm_h"] - 2.99).abs() < 0.01]
    assert isinstance(lys, pd.DataFrame) and (lys["ppm_x"].between(42.0, 42.4)).any()
