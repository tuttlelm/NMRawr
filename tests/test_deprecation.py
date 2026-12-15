# SPDX-License-Identifier: GPL-3.0-or-later
"""The former names of the peak table column ``peaklist`` (``sample``, Dec 2026) and of the
functions, arguments and attributes named after it still work, with a warning."""

import numpy as np
import pandas as pd
import pytest

from nmrtools import compare, io, sequence, tracking
from nmrtools import peaks as pk
from nmrtools._deprecation import NmrtoolsDeprecationWarning
from tests.conftest import make_peaks
from tests.test_io import XPK


@pytest.fixture
def table():
    a = make_peaks("A", [("1.hn", 8.0, 120.0), ("2.hn", 8.5, 115.0)])
    b = make_peaks("B", [("1.hn", 8.01, 120.1), ("2.hn", 8.52, 115.2)])
    return pk.concat([a, b])


def _old(table):
    """The table as scripts made it before the rename."""
    return table.rename(columns={"peaklist": "sample"})


def test_old_column_renamed_with_a_warning(table):
    with pytest.warns(NmrtoolsDeprecationWarning, match="column 'sample' is now 'peaklist'"):
        t = pk.make_table(_old(table))
    assert "sample" not in t.columns
    assert pk.peaklists(t) == ["A", "B"]


def test_warning_points_at_the_caller(table):
    with pytest.warns(NmrtoolsDeprecationWarning) as rec:
        compare.csd_matrix(_old(table))
    assert {w.filename for w in rec} == {__file__}


def test_old_column_accepted_where_a_table_is_used_directly(table):
    old = _old(table)
    with pytest.warns(NmrtoolsDeprecationWarning):
        r = compare.csd_matrix(old)
    assert r.peaklists == ["A", "B"]
    with pytest.warns(NmrtoolsDeprecationWarning):
        c = compare.assigned_csp(old, "A")
    assert c["peaklist"].unique().tolist() == ["B"]
    with pytest.warns(NmrtoolsDeprecationWarning):
        assert len(pk.renumber(old, offset=1)) == 4


def test_both_columns_keep_sample_as_an_extra_column(table):
    t = table.assign(sample="WT + mannose")
    with pytest.warns(NmrtoolsDeprecationWarning, match="columns 'peaklist' and 'sample'"):
        out = pk.make_table(t)
    assert (out["sample"] == "WT + mannose").all()
    # every use warns while the old name is deprecated: such a table most likely comes from a
    # script that still names lists with "sample"
    with pytest.warns(NmrtoolsDeprecationWarning):
        assert pk.peaklists(out) == ["A", "B"]


def test_old_function_names(table):
    with pytest.warns(NmrtoolsDeprecationWarning, match=r"samples\(\) is now peaklists\(\)"):
        assert pk.samples(table) == ["A", "B"]
    with pytest.warns(NmrtoolsDeprecationWarning, match="sample_rows"):
        assert len(pk.sample_rows(table, "A")) == 2
    with pytest.warns(NmrtoolsDeprecationWarning, match="sample_nucleus"):
        assert pk.sample_nucleus(table, "A") is None


def test_old_keyword_arguments(table, tmp_path):
    with pytest.warns(NmrtoolsDeprecationWarning, match="argument 'sample' is now 'peaklist'"):
        assert len(pk.label_shifts(table, sample="B")) == 2
    with pytest.warns(NmrtoolsDeprecationWarning, match="argument 'samples' is now 'peaklists'"):
        r = compare.csd_matrix(table, samples=["B", "A"])
    assert r.peaklists == ["B", "A"]
    path = tmp_path / "x.xpk"
    path.write_text(XPK)
    with pytest.warns(NmrtoolsDeprecationWarning):
        t = io.read_peaklist(path, sample="ref")
    assert pk.peaklists(t) == ["ref"]
    with pytest.warns(NmrtoolsDeprecationWarning):
        t = io.load_peaklists([path], samples=["ref2"])
    assert pk.peaklists(t) == ["ref2"]


def test_old_and_new_keyword_together_is_an_error(table):
    with pytest.raises(TypeError, match="both 'sample' and 'peaklist'"):
        pk.label_shifts(table, sample="A", peaklist="B")


def test_old_attribute_names(table):
    r = compare.csd_matrix(table)
    with pytest.warns(NmrtoolsDeprecationWarning, match="CsdResult.samples"):
        assert r.samples == ["A", "B"]
    p = r.pairings[("A", "B")]
    with pytest.warns(NmrtoolsDeprecationWarning, match="Pairing.sample is"):
        assert p.sample == "B"
    with pytest.warns(NmrtoolsDeprecationWarning, match="Pairing.n_sample"):
        assert p.n_sample == 2
    check = sequence.check_numbering(table, sequence.Sequence("MAG", start=1))["A"]
    with pytest.warns(NmrtoolsDeprecationWarning, match="NumberingCheck.sample"):
        assert check.sample == "A"
    res = tracking.TrackResult(["A", "B"], np.array([0.0, 1.0]), pd.DataFrame(), pd.DataFrame(),
                               0.01, 5.0, 1, 0.02)  # fmt: skip
    with pytest.warns(NmrtoolsDeprecationWarning, match="TrackResult.samples"):
        assert res.samples == ["A", "B"]


def test_track_series_old_names(table):
    fixed = pd.DataFrame({"track": [0], "sample": ["B"], "peak": [0]})
    with pytest.warns(NmrtoolsDeprecationWarning) as rec:
        res = tracking.track_series(_old(table), samples=["A", "B"], reference="A", fixed=fixed,
                                    leftover=False)  # fmt: skip
    text = " ".join(str(w.message) for w in rec)
    assert "argument 'samples'" in text and "fixed links table" in text
    assert res.peaklists == ["A", "B"]
    row = res.links[(res.links["track"] == 0) & (res.links["peaklist"] == "B")].iloc[0]
    assert row["peak"] == 0 and row["source"] == "fixed"
