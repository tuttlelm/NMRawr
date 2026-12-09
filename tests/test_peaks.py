# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from nmrtools import peaks as pk
from tests.conftest import make_peaks


@pytest.mark.parametrize(
    "text, expected",
    [
        ("88.hn", (88, "HN")),
        ("{88.HN}", (88, "HN")),
        ("12.H", (12, "HN")),
        ("12.n", (12, "HN")),
        ("A88.HN", (88, "HN")),
        ("`140.hn", (140, "HN")),
        ("45.he1", (45, "HE1")),
        ("45.NE1", (45, "HE1")),
        ("45.e", (45, "E")),
        ("W45.e", (45, "HE1")),
        ("R45.e", (45, "HE")),
        ("45.NE", (45, "HE")),
        ("-3.hn", (-3, "HN")),
        ("M-1.HN", (-1, "HN")),
        ("0.hn", (0, "HN")),
        ("Trp103.HNE1", (103, "HE1")),
        ("20.HD21", (20, "HD21")),
        ("88", (88, "HN")),
        ("", (None, None)),
        ("?", (None, None)),
        ("?-?", (None, None)),
        (".hn", (None, None)),
        (".n", (None, None)),
        (None, (None, None)),
        (np.nan, (None, None)),
    ],
)
def test_parse_label(text, expected):
    assert pk.parse_label(text) == expected


def test_make_table_derives_labels_and_types():
    t = make_peaks("a", [("5.hn", 8.0, 120.0), ("", 7.5, 110.0)])
    assert list(t.columns[: len(pk.COLUMNS)]) == list(pk.COLUMNS)
    assert t["label"].tolist() == ["5.HN", None]
    assert t["resid"].tolist()[0] == 5 and t["resid"].isna().tolist() == [False, True]
    assert str(t["peak"].dtype) == "Int64"


def test_label_shifts_uses_last_duplicate(caplog):
    t = make_peaks("a", [("5.hn", 8.0, 120.0), ("5.H", 8.1, 121.0)])
    with caplog.at_level("WARNING"):
        s = pk.label_shifts(t, "a")
    assert s.loc["5.HN", "ppm_h"] == 8.1
    assert "more than one peak" in caplog.text


def test_coordinates_scale_and_skip_missing():
    t = make_peaks("a", [("1.hn", 8.0, 120.0), ("2.hn", np.nan, 110.0)])
    xy, peaks = pk.coordinates(t, "a", scale_x=5.0)
    np.testing.assert_allclose(xy, [[8.0, 24.0]])
    assert peaks.tolist() == [0]


def test_unknown_sample():
    t = make_peaks("a", [("1.hn", 8.0, 120.0)])
    with pytest.raises(KeyError, match="no peaks for sample"):
        pk.sample_rows(t, "b")


@pytest.mark.parametrize(
    "atom, x", [("HN", "N"), ("HE1", "NE1"), ("HD21", "ND2"), ("HE22", "NE2"), ("HZ", "NZ")]
)
def test_bonded_x_atom(atom, x):
    assert pk.bonded_x_atom(atom) == x
