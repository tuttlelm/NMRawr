# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from nmrtools import checks
from nmrtools import peaks as pk
from tests.conftest import make_peaks

# residue 5 is a Trp: backbone near 8.35/128.4, indole near 9.07/128.1 (FimH W103-like)
OTHER = [("5.hn", 8.35, 128.4), ("5.he1", 9.07, 128.1), ("7.hn", 8.60, 122.5),
         ("9.hn", 8.10, 115.0)]  # fmt: skip


@pytest.fixture
def table():
    lists = [make_peaks(s, OTHER) for s in ("a", "b")]
    odd = make_peaks(
        "odd",
        [
            ("5.hn", 8.34, 128.4),
            ("5.hn", 9.06, 128.0),  # indole labelled as backbone
            ("7.hn", 8.61, 122.5),
            ("7.hn", 8.65, 122.6),  # 0.045 ppm away: doubling?
            ("9.hn", 8.10, 115.0),
            ("9.hn", 8.10, 115.0),  # copied
            ("11.hn", 7.0, 110.0),
            ("11.hn", 8.0, 120.0),  # unexplained, not in other lists
        ],
    )
    return pk.concat([*lists, odd])


def test_causes(table):
    found = checks.check_duplicate_labels(table).set_index("label")
    assert set(found["peaklist"]) == {"odd"}
    assert found.loc["5.HN", "cause"] == "trp_indole"
    assert found.loc["5.HN", "note"] == "peak 1 matches 5.HE1 in other lists; peak 0 matches 5.HN"
    assert found.loc["7.HN", "cause"] == "doubling"
    assert found.loc["9.HN", "cause"] == "identical"
    assert found.loc["11.HN", "cause"] == "unexplained"
    assert "not found in other lists" in found.loc["11.HN", "note"]
    assert found.loc["9.HN", "peaks"] == [4, 5]


def test_overlapped_residues_are_not_duplicates():
    t = make_peaks("a", [("5.hn", 8.0, 120.0), ("6.hn", 8.0, 120.0)])
    assert checks.check_duplicate_labels(t).empty


def test_unexplained_note_names_matching_peak():
    t = pk.concat(
        [
            make_peaks("a", [("3.hn", 8.6, 122.5)]),
            make_peaks("b", [("3.hn", 9.0, 122.4), ("3.hn", 8.62, 121.6)]),
        ]
    )
    row = checks.check_duplicate_labels(t).iloc[0]
    assert row["cause"] == "unexplained"
    assert row["note"].startswith("position of 3.HN in other lists: nearest is peak 1")


def test_report_logs_once_per_list(table, caplog):
    with caplog.at_level("WARNING"):
        checks.report_duplicate_labels(table)
    assert caplog.text.count("labels on more than one peak") == 1
    assert "5.HN peaks [0, 1]: trp_indole" in caplog.text
