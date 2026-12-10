# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from nmrtools import compare
from nmrtools import peaks as pk
from tests.conftest import make_peaks

STEP = np.sqrt(0.01**2 + (0.1 / 5) ** 2)  # (0.01 ppm H, 0.1 ppm N) combined


@pytest.fixture
def table():
    a = make_peaks("A", [("1.hn", 8.0, 120.0), ("2.hn", 8.5, 115.0), ("3.hn", 9.0, 125.0)])
    # the same peaks shifted by (+0.01, +0.1), listed in another order, plus one far extra peak
    b = make_peaks(
        "B",
        [("3.hn", 9.01, 125.1), ("1.hn", 8.01, 120.1), ("", 6.0, 100.0), ("2.hn", 8.51, 115.1)],
    )
    return pk.concat([a, b])


def test_combined_shift():
    assert compare.combined_shift(0.01, 0.1) == pytest.approx(STEP)
    assert compare.combined_shift(0.0, 1.0, scale_x=4.0) == pytest.approx(0.25)


def test_assigned_csp(table):
    c = compare.assigned_csp(table, "A")
    assert c["sample"].unique().tolist() == ["B"]
    assert c["label"].tolist() == ["1.HN", "2.HN", "3.HN"]
    np.testing.assert_allclose(c["csp"], STEP)
    np.testing.assert_allclose(c["d_x"], 0.1)


def test_csp_matrix_and_penalty(table):
    m = compare.csp_matrix(table)
    assert m.loc["A", "B"] == pytest.approx(STEP)
    assert m.loc["A", "A"] == 0.0
    # 3 labels in each list: no penalty term
    assert compare.csp_matrix(table, penalty=0.5).loc["A", "B"] == pytest.approx(STEP)
    t = pk.concat([table, make_peaks("C", [("1.hn", 8.01, 120.1)])])
    mp = compare.csp_matrix(t, penalty=0.5)
    assert mp.loc["A", "C"] == pytest.approx((STEP + 0.5 * 2) / 3)
    # same number of labels, but one label differs in each list: 2 unshared labels
    d = pk.concat(
        [table, make_peaks("D", [("1.hn", 8.01, 120.1), ("2.hn", 8.51, 115.1), ("4.hn", 7, 110)])]
    )
    md = compare.csp_matrix(d, penalty=0.5)
    assert md.loc["A", "D"] == pytest.approx((2 * STEP + 0.5 * 2) / 4)


def test_csd_pairs_shifted_peaks(table):
    r = compare.csd_matrix(table)
    p = r.pairings[("A", "B")]
    assert p.pairs[["peak_ref", "peak"]].values.tolist() == [[0, 1], [1, 3], [2, 0]]
    assert p.unpaired.tolist() == [2]
    assert r.score.loc["A", "B"] == pytest.approx(STEP)
    assert r.score.loc["B", "A"] == pytest.approx(STEP)
    assert r.missing.loc["A", "B"] == -1 and r.missing.loc["B", "A"] == 1
    assert r.score.loc["A", "A"] == 0.0
    back = r.pairings[("B", "A")]
    assert back.pairs[["peak_ref", "peak"]].values.tolist() == [[0, 2], [1, 0], [3, 1]]


def test_csd_penalty(table):
    r = compare.csd_matrix(table, penalty=0.5)
    assert r.score.loc["A", "B"] == pytest.approx(STEP * 3 / 4 + 0.5 * 1 / 4)


def test_peak_distances_nearest_differs_from_paired():
    t = pk.concat(
        [
            make_peaks("A", [("1.hn", 8.0, 120.0), ("2.hn", 8.05, 120.0)]),
            make_peaks("B", [("", 8.02, 120.0), ("", 8.5, 120.0)]),
        ]
    )
    d = compare.peak_distances(t, "A", "B")
    np.testing.assert_allclose(d["nearest"], [0.02, 0.03])
    assert d["nearest_peak"].tolist() == [0, 0]
    np.testing.assert_allclose(d["paired"], [0.02, 0.45])
    assert d["paired_peak"].tolist() == [0, 1]


def test_unknown_sample(table):
    with pytest.raises(KeyError, match="unknown samples"):
        compare.csd_matrix(table, ["A", "Z"])


def test_csp_leaves_out_duplicated_labels(table, caplog):
    t = pk.concat([table, make_peaks("C", [("1.hn", 8.01, 120.1), ("1.hn", 9.0, 128.0),
                                            ("2.hn", 8.51, 115.1)])])  # fmt: skip
    with caplog.at_level("WARNING"):
        c = compare.assigned_csp(t, "A", ["C"])
        m = compare.csp_matrix(t)
    assert c.set_index("label")["csp"].isna().tolist() == [True, False, True]
    assert m.loc["A", "C"] == pytest.approx(STEP)
    assert caplog.text.count("sample C: labels on more than one peak, left out: 1.HN") == 2
    with pytest.raises(pk.DuplicateLabelError):
        compare.assigned_csp(t, "A", ["C"], duplicates="error")
