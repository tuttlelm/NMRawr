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


def test_label_shifts_duplicates(caplog):
    t = make_peaks("a", [("5.hn", 8.0, 120.0), ("5.H", 8.1, 121.0), ("6.hn", 7.9, 118.0)])
    with caplog.at_level("WARNING"):
        s = pk.label_shifts(t, "a")
    assert s.index.tolist() == ["6.HN"]
    assert "labels on more than one peak, left out: 5.HN" in caplog.text
    with pytest.raises(pk.DuplicateLabelError, match="5.HN"):
        pk.label_shifts(t, "a", duplicates="error")
    with pytest.raises(ValueError, match="duplicates must be one of"):
        pk.label_shifts(t, "a", duplicates="last")


def test_coordinates_scale_and_skip_missing():
    t = make_peaks("a", [("1.hn", 8.0, 120.0), ("2.hn", np.nan, 110.0)])
    xy, peaks = pk.coordinates(t, "a", scale_x=5.0)
    np.testing.assert_allclose(xy, [[8.0, 24.0]])
    assert peaks.tolist() == [0]


def test_unknown_peaklist():
    t = make_peaks("a", [("1.hn", 8.0, 120.0)])
    with pytest.raises(KeyError, match="no peaks for peak list"):
        pk.peaklist_rows(t, "b")


@pytest.mark.parametrize(
    "atom, x", [("HN", "N"), ("HE1", "NE1"), ("HD21", "ND2"), ("HE22", "NE2"), ("HZ", "NZ")]
)
def test_bonded_x_atom(atom, x):
    assert pk.bonded_x_atom(atom) == x


@pytest.mark.parametrize(
    "text, parts",
    [
        ("280b.hn", (None, 280, "b", "hn")),
        ("280B.hn", (None, 280, "b", "hn")),
        ("280a.hn", (None, 280, None, "hn")),  # a = major state
        ("W280c.he1", ("W", 280, "c", "he1")),
        ("-3b.hn", (None, -3, "b", "hn")),
        ("280.hn", (None, 280, None, "hn")),
        ("12N", (None, 12, None, "N")),  # no dot: the letters are the atom
        ("280bb.hn", (None, 280, None, "hn")),  # more than one letter: not a state
    ],
)
def test_split_label_states(text, parts):
    assert tuple(pk.split_label(text)) == parts


def test_states_in_table_and_matching():
    t = pk.concat(
        [
            make_peaks("a", [("280.hn", 8.17, 120.3), ("280b.hn", 8.46, 122.4)]),
            make_peaks("b", [("280a.hn", 8.18, 120.3), ("280b.hn", 8.47, 122.5)]),
        ]
    )
    assert t["label"].tolist() == ["280.HN", "280b.HN", "280.HN", "280b.HN"]
    assert t["state"].tolist() == [None, "b", None, "b"]
    assert set(t["resid"]) == {280}
    shifts = pk.label_shifts(t, "b")
    assert shifts.loc["280.HN", "ppm_h"] == 8.18 and shifts.loc["280b.HN", "ppm_h"] == 8.47


def test_major_with_and_without_a_is_a_duplicate():
    t = make_peaks("a", [("280.hn", 8.17, 120.3), ("280a.hn", 8.18, 120.3)])
    assert pk.duplicated_labels(t, "a") == ["280.HN"]


def test_renumber_keeps_state():
    t = make_peaks("a", [("280b.hn", 8.46, 122.4)])
    out = pk.renumber(t, offset=-200)
    assert out["label"].tolist() == ["80b.HN"] and out["label_h_raw"].tolist() == ["80b.hn"]
