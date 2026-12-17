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
