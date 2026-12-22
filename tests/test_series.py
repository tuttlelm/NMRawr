# SPDX-License-Identifier: GPL-3.0-or-later
"""Series files, suggested values and the tracker's progress (docs/GUI.md, "Series: the part
track review needs first")."""

import math
import os
from pathlib import Path

import pytest

from nmrawr import series as S
from nmrawr.series import Point, Series, Suggestion

DATA = Path(os.environ.get("NMRAWR_TESTDATA", "/data/tuttle/nmrdata"))
L34K = DATA / "FimH/TempTitr_Oct2026/FimH_L34K_tempTitr"


def _touch(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_written_and_read_back(tmp_path):
    d = tmp_path / "data"
    a = _touch(d / "fimH_temp_1.nv")
    b = _touch(d / "fimH_temp_2.nv")
    hand = _touch(d / "lists" / "283K.xpk")
    elsewhere = _touch(tmp_path / "other" / "x.xpk")
    s = Series("FimH L34K temperature", [
        Point("278K", dataset=str(a), value=278.0, source="acqus TE 277.9958 (expno 1)"),
        Point("283K", dataset=str(b), peaklist=str(elsewhere), hand=str(hand), value=283.0),
        Point("298K after", value=298.0, track=False, note='back to "298 K" after 313 K'),
        Point("Inf", value=math.inf),
    ], sample="FimH L34K", factor="temperature")  # fmt: skip
    path = S.write_series(s, d / "fimh")
    assert path.name == "fimh.series.toml" and s.path == path
    text = path.read_text()
    assert 'dataset = "fimH_temp_1.nv"' in text and 'hand = "lists/283K.xpk"' in text
    assert f'peaklist = "{elsewhere.as_posix()}"' in text  # outside the folder: absolute
    assert "track = false" in text and "value = inf" in text
    back = S.read_series(path)
    assert back.name == s.name and back.sample == "FimH L34K" and back.unit == "K"
    assert [p.name for p in back.points] == ["278K", "283K", "298K after", "Inf"]
    assert back.points[1].hand == str(hand) and back.points[1].peaklist == str(elsewhere)
    assert back.points[2].note == 'back to "298 K" after 313 K' and not back.points[2].track
    assert back.points[0].source == "acqus TE 277.9958 (expno 1)"
    assert back.points[3].value == math.inf and back.missing() == []


def test_series_moved_alone_still_finds_its_data(tmp_path):
    d = tmp_path / "data"
    a = _touch(d / "a.nv")
    path = S.write_series(Series("s", [Point("a", dataset=str(a))]), d / "s.series.toml")
    moved = tmp_path / "elsewhere" / "s.series.toml"
    moved.parent.mkdir()
    path.rename(moved)
    assert S.read_series(moved).points[0].dataset == str(a)
    a.unlink()
    assert S.read_series(moved).missing() == [("a", "dataset", str(moved.parent / "a.nv"))]


def test_not_a_series(tmp_path):
    p = _touch(tmp_path / "x.series.toml", 'format = "something else"\n')
    with pytest.raises(ValueError, match="not an NMRawr series"):
        S.read_series(p)
    with pytest.raises(ValueError, match="factor"):
        Series("x", factor="pressure")


def test_problems_and_progress():
    s = Series("t", [Point("278K", dataset="a", value=278.0),
                     Point("298K", dataset="b", value=298.0),
                     Point("313K", dataset="c", value=313.0),
                     Point("298K after", dataset="d", value=298.0)],
               factor="temperature")  # fmt: skip
    assert s.problems() == ["298K and 298K after have the same value (298); only one can be in "
                            "the track", "the points in the track are not in order of value"]
    s.point("298K after").track = False
    assert s.problems() == []
    assert s.default_progress() == "values" and s.progress() == [278.0, 298.0, 313.0]
    assert s.progress("shared") == "shared"

    r = Series("r", [Point("0", dataset="a", value=0.0), Point("Inf", dataset="b",
                                                                 value=math.inf)],
               factor="ratio")  # fmt: skip
    assert r.default_progress() == "shared" and r.problems() == []
    with pytest.raises(ValueError, match="no finite value for Inf"):
        r.progress("values")
    assert Series("n", [Point("a"), Point("a")]).problems() == [
        "point names used twice: a", "no dataset or peak list: a, a"]
    assert Series("n", [Point("a", "x"), Point("b", "y")]).default_progress() == "index"
    assert Series("n", [Point("a", "x"), Point("b", "y")], factor="pH").problems() == [
        "no value: a, b"]


def test_sorted_and_named_from_values():
    s = Series("r", [Point("x", value=math.inf), Point("y"), Point("z", value=2.0),
                     Point("w", value=0.28), Point("v", value=0.28)], factor="ratio")
    s.sort()
    assert [p.name for p in s.points] == ["w", "v", "z", "x", "y"]
    s.name_points()
    assert [p.name for p in s.points] == ["0.28", "0.28 (2)", "2", "Inf", "y"]
    assert S.value_name(283.0, "temperature") == "283K"
    assert S.value_name(6.5, "pH") == "pH 6.5"
    assert S.value_name(50.0, "concentration") == "50 µM"


def test_from_files_names_unique(tmp_path):
    s = S.from_files([tmp_path / "a" / "x.nv", tmp_path / "b" / "x.nv"], "ratio")
    assert [p.name for p in s.points] == ["x", "x (2)"] and s.unit == ""


@pytest.mark.parametrize(
    "name, factor, value, source, extra",
    [
        ("FimHLD_293K.xpk", "temperature", 293.0, "file name 293K", ""),
        ("fimH_L34K_temp.nv", "temperature", None, "", ""),  # L34K is a mutation
        ("cnAD_ABD1_chsqcRatio0p28b.nv", "ratio", 0.28, "file name Ratio0p28", "b"),
        ("cnAD_ABD123_chsqcRatio2p0sum2.nv", "ratio", 2.0, "file name Ratio2p0", "sum2"),
        ("cnAD_ABD1_chsqcRatioInf.nv", "ratio", math.inf, "file name RatioInf", ""),
        ("abd1_1p5mM.nv", "concentration", 1500.0, "file name 1p5mM", ""),
        ("hsqc_pH6p5.nv", "pH", 6.5, "file name pH6p5", ""),
        ("hsqc_283K.nv", "none", None, "", ""),
    ],
)
def test_suggested_from_file_names(tmp_path, name, factor, value, source, extra):
    got = S.suggest(tmp_path / name, factor)
    if value is None:
        assert got is None
    else:
        assert (got.value, got.source, got.extra, got.conflict) == (value, source, extra, "")


def test_suggested_from_acqus_and_par_with_conflicts(tmp_path):
    _touch(tmp_path / "3" / "acqus", "##TITLE= x\n##$TE= 288.0007\n##$PULPROG= <hsqc>\n")
    got = S.suggest(tmp_path / "fimH_temp_3.nv", "temperature")
    assert got == Suggestion(288.0, "acqus TE 288.0007 (expno 3)")
    # the same expno processed under a name that says otherwise
    got = S.suggest(tmp_path / "fimH_temp_283K_3.nv", "temperature")
    assert got.value == 288.0 and got.conflict == "file name 283K"
    assert "but file name 283K" in got.describe()

    _touch(tmp_path / "t_1.par", "dim 4 4 4 4\nproperty ligcon 35.977\nproperty protcon 200\n")
    got = S.suggest(tmp_path / "t_1.nv", "ratio")
    assert got.value == pytest.approx(0.179885) and got.source.startswith(".par ligcon 35.977")
    assert S.suggest(tmp_path / "t_1.nv", "concentration").value == 35.977
    _touch(tmp_path / "t_Ratio2p0.par", "property ligcon 100\nproperty protcon 200\n")
    got = S.suggest(tmp_path / "t_Ratio2p0.nv", "ratio")
    assert got.value == 2.0 and got.conflict.startswith(".par ligcon 100")


def test_suggestions_accepted(tmp_path):
    s = S.from_files([tmp_path / "x_298K.nv", tmp_path / "x_283K.nv", tmp_path / "y.nv"],
                     "temperature")  # fmt: skip
    sugg = s.suggestions()
    assert [g and g.value for g in sugg] == [298.0, 283.0, None]
    for i, g in enumerate(sugg):
        if g:
            s.accept(i, g)
    s.sort()
    s.name_points()
    assert [(p.name, p.source) for p in s.points] == [
        ("283K", "file name 283K"), ("298K", "file name 298K"), ("y", "")]


@pytest.mark.skipif(not L34K.is_dir(), reason="no test data")
def test_fimh_l34k_expnos_from_acqus():
    """FimH L34K Oct 2026: datasets by expno take the set temperature from acqus; expno 9 is
    298 K again (after 313 K), so it cannot share the track with expno 5."""
    files = sorted(L34K.glob("fimH_L34K_temp_[0-9].nv"))
    s = S.from_files(files, "temperature", "FimH L34K temperature", "FimH L34K")
    for i, g in enumerate(s.suggestions()):
        s.accept(i, g)
    assert [p.value for p in s.points] == [278.0, 283.0, 288.0, 293.0, 298.0, 303.0, 308.0,
                                           313.0, 298.0]  # fmt: skip
    assert any("same value (298)" in m for m in s.problems())
    s.points[-1].track = False
    assert s.problems() == [] and len(s.progress()) == 8


def test_sampled_log_and_linear():
    # HDX: spectra every 2 min from 5 min after mixing, viewed in log time
    t = [5.0 + 2 * i for i in range(810)]
    log_idx = S.sample_indices(t, 12, "log")
    assert log_idx[0] == 0 and log_idx[-1] == 809 and len(set(log_idx)) == 12
    assert log_idx == sorted(log_idx) and log_idx[:4] == [0, 2, 5, 10]
    gaps = [b - a for a, b in zip(log_idx, log_idx[1:], strict=False)]
    assert gaps == sorted(gaps)  # wider apart later
    assert S.sample_indices(t, 5, "linear") == [0, 202, 404, 607, 809]  # ties: lower
    # more targets than points near the start: still n distinct points, in order
    assert S.sample_indices([1, 1, 1, 2, 3], 3, "log") == [0, 3, 4]
    assert S.sample_indices([1, 2], 5) == [0, 1] and S.sample_indices([1, 2, 3], 1) == [0]
    with pytest.raises(ValueError, match="log or linear"):
        S.sample_indices(t, 3, "cubic")


def test_series_sample_uses_points_in_the_track_and_their_values():
    s = Series("t", [Point(str(i), value=5.0 + 2 * i) for i in range(30)], factor="time")
    s.points[1].track = False
    idx = s.sample_points(4, "log")
    assert idx[0] == 0 and idx[-1] == 29 and 1 not in idx
    assert s.default_progress() == "values" and s.unit == "min"


# ---------------------------------------------------------------------- time (HDX)

HDX = DATA / "FimH/HDX_NMR/Oct2026_600MHz"


def _hdx_folder(tmp_path, n=4, aborted=()):
    """Expnos 1..n every 5 min from 16:03:08 (PDT), each with a dataset ``hdx_N.nv`` beside it;
    the scans are recorded from 24 s after zg starts, for 280 s."""
    from datetime import datetime, timedelta, timezone

    from tests.test_hdx import _write_expno

    pdt = timezone(timedelta(hours=-7))
    first = datetime(2026, 10, 14, 16, 3, 8, tzinfo=pdt)
    files = []
    for e in range(1, n + 1):
        start = first + timedelta(minutes=5 * (e - 1))
        _write_expno(tmp_path, e, start, start + timedelta(seconds=24),
                     start + timedelta(seconds=304), aborted=e in aborted)  # fmt: skip
        files.append(_touch(tmp_path / f"hdx_{e}.nv"))
    return files


def test_t0_read_with_a_zone():
    from datetime import timedelta, timezone

    pdt = timezone(timedelta(hours=-7))
    want = S.parse_t0("2026-10-14 15:55:30 -0700")
    assert want.utcoffset() == timedelta(hours=-7)
    assert S.parse_t0("2026-10-14T15:55:30-07:00") == want
    assert S.parse_t0("2026-10-14 15:55:30", pdt) == want
    assert S.parse_t0("2026-10-14  15:55 -0700") == want.replace(second=0)
    assert S.format_t0(want) == "2026-10-14 15:55:30 -0700"
    with pytest.raises(ValueError, match="no time zone"):
        S.parse_t0("2026-10-14 15:55:30")
    with pytest.raises(ValueError, match="not a time"):
        S.parse_t0("Wed Oct 14")
    with pytest.raises(ValueError, match="no time zone"):
        Series("t", factor="time", t0="2026-10-14 15:55:30")


def test_times_suggested_from_bruker_experiments_and_t0(tmp_path):
    files = _hdx_folder(tmp_path, aborted=(3,))
    s = S.from_files(files, name="hdx")
    assert S.guess_factor(s) == "time"  # expnos that differ in nothing else
    s.factor, s.unit = "time", "min"
    assert s.suggestions() == [None] * 4  # no t0, no table
    zone = S.bruker_zone(files)
    s.t0 = S.format_t0(S.parse_t0("2026-10-14 15:55:30", zone))
    assert s.t0 == "2026-10-14 15:55:30 -0700"
    got = s.suggestions()
    # t0 to zg 458 s, then 24 s to the scans and half of 280 s: 622 s
    assert [round(g.value * 60, 3) for g in got] == [622.0, 922.0, 1222.0, 1522.0]
    assert "expno 1" in got[0].source and "middle of the scans" in got[0].source
    assert got[2].extra == "aborted" and got[0].extra == ""
    s.set_time_unit("s")
    for i, g in enumerate(s.suggestions()):
        s.accept(i, g)
    assert [p.value for p in s.points] == [622.0, 922.0, 1222.0, 1522.0]
    s.set_time_unit("h")
    assert s.points[0].value == pytest.approx(622 / 3600)
    path = S.write_series(s, tmp_path / "hdx")
    back = S.read_series(path)
    assert back.t0 == s.t0 and back.unit == "h" and back.factor == "time"
    assert "t0 = \"2026-10-14 15:55:30 -0700\"" in path.read_text()
    # an expno before t0 (a reference in H2O) is named
    s.points[0].value = -0.1
    assert "at or before t0 (time not positive): hdx_1" in s.problems()


def test_times_from_a_table_before_the_bruker_times(tmp_path, caplog):
    files = _hdx_folder(tmp_path)
    s = S.from_files(files, "time", "hdx")
    s.t0 = "2026-10-14 15:55:30 -0700"
    table = tmp_path / "times.csv"
    table.write_text("expno,t,flagged\n1,622,False\n2,922.4,False\n3,2000,False\n"
                     "4,1522,False\n4,1600,False\n")  # fmt: skip
    cols = S.table_columns(table)
    assert S.guess_time_columns(cols) == ("expno", "t", "s")
    tt = S.read_time_table(table, "expno", "t", "s")
    assert "4" not in tt.times and "different times" in caplog.text  # ambiguous: left out
    got = s.suggestions(tt)
    assert [round(g.value, 3) for g in got] == [round(622 / 60, 3), round(922.4 / 60, 3),
                                                round(2000 / 60, 3), round(1522 / 60, 3)]
    assert got[0].source == "table times.csv, t (expno 1)" and got[0].conflict == ""
    assert got[1].conflict == ""  # within a second
    assert got[2].conflict.startswith("acqus and audit trail")
    assert got[2].conflict.endswith("says 20.3667 min")
    assert got[3].source.startswith("acqus")  # not in the table: the Bruker time
    # by name, in hours, without t0
    named = tmp_path / "named.tsv"
    named.write_text("dataset\ttime (h)\nhdx_1.nv\t0.5\nhdx_2\t1\n")
    key, col, unit = S.guess_time_columns(S.table_columns(named))
    assert (key, col, unit) == ("dataset", "time (h)", "h")
    s.t0 = ""
    got = s.suggestions(S.read_time_table(named, key, col, unit))
    assert [g and g.value for g in got] == [30.0, 60.0, None, None]
    with pytest.raises(ValueError, match="no column"):
        S.read_time_table(named, "expno", col, unit)
    assert S.guess_time_columns(["point", "time_min"]) == ("point", "time_min", "min")


def test_constant_temperature_is_not_the_factor(tmp_path):
    for e, te in ((1, 298.0), (2, 298.0), (3, 298.0)):
        _touch(tmp_path / str(e) / "acqus", f"##$TE= {te}\n")
    files = [_touch(tmp_path / f"x_{e}.nv") for e in (1, 2, 3)]
    assert S.guess_factor(S.from_files(files)) == "time"
    _touch(tmp_path / "3" / "acqus", "##$TE= 303.0\n")
    assert S.guess_factor(S.from_files(files)) == "temperature"


@pytest.mark.skipif(not (HDX / "claude_analysis").is_dir(), reason="no test data")
def test_fimh_hdx_times_from_acqus_match_the_analysis_table():
    """L34K + Man 50 % D2O, t0 Mon Oct 19 09:19:42 PDT 2026 (the owner's mixing time): the
    times from acqus and the audit trail are those of the analysis's times table."""
    folder = HDX / "FimHL34K_Mannose_HDX_50percent"
    files = [folder / f"L34K_Mannose_hdx50_{e}.nv" for e in (1, 2, 3, 300, 553)]
    s = S.from_files(files, "time", "L34K 50")
    s.t0 = S.format_t0(S.parse_t0("2026-10-19 09:19:42", S.bruker_zone(files)))
    table = HDX / "claude_analysis/times_L34K_Man_50.csv"
    key, col, unit = S.guess_time_columns(S.table_columns(table))
    got = s.suggestions(S.read_time_table(table, key, col, unit))
    assert all(g is not None and g.conflict == "" for g in got)
    assert got[0].value < 0  # expno 1: the H2O reference, before t0
    assert got[1].value == pytest.approx(611.912 / 60)
    assert got[4].extra == "aborted"  # the audit trail says so (kept, flagged)
