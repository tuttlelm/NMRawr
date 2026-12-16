# SPDX-License-Identifier: GPL-3.0-or-later
"""Peak lists with every dimension kept (`nmrtools.peaklists`, `io.read_peaklists_nd`)."""

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nmrtools import io
from nmrtools.peaklists import PeakList
from tests.test_io import XPK
from tests.test_star import NEF, STAR

DATA = Path(os.environ.get("NMRTOOLS_TESTDATA", "/data/tuttle/nmrdata"))

# a 3D HNCACB-type list: HN, 13C, 15N; the second peak labelled in 15N only
XPK_3D = """label dataset sw sf
HN 13C 15N
hncacb.nv
2394.456 5030.181 1013.582
500.132 125.765 50.684

HN.L HN.P HN.W HN.B HN.E HN.J HN.U 13C.L 13C.P 13C.W 13C.B 13C.E 13C.J 13C.U 15N.L 15N.P 15N.W 15N.B 15N.E 15N.J 15N.U vol int stat comment flag0
0 {12.HN} 8.20 0.03 0.05 ++ {0.0} {} {12.CA} 56.10 0.40 0.5 ++ {0.0} {} {12.N} 120.30 0.30 0.4 ++ {0.0} {} 0.0 5.5 0 {} 0
3 {} 8.40 0.02 0.05 ++ {0.0} {} {} 38.20 0.35 0.5 ++ {0.0} {} {13.N} 118.70 0.25 0.4 ++ {0.0} {} 0.0 -2.1 0 {weak} 0
"""

# a 2D 1H-1H list whose dimension names say nothing: nuclei from the frequencies
XPK_HH = """label dataset sw sf
X Y
noesy.nv
6000 6000
600.13 600.13

X.L X.P X.W X.B X.E X.J X.U Y.L Y.P Y.W Y.B Y.E Y.J Y.U vol int stat comment flag0
1 {5.HA} 4.10 0.02 0.05 ++ {0.0} {} {5.HN} 8.30 0.02 0.05 ++ {0.0} {} 0.0 3.0 0 {} 0
"""

SPARKY_3D = """Assignment w1 w2 w3 Data Height
G12N-CA-H 120.30 56.10 8.20 5000
G12N-CB-H 120.30 30.20 8.20 -3000
?-?-? 118.70 38.20 8.40 1200
"""


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_xpk_3d(tmp_path):
    (pl,) = io.read_peaklists_nd(_write(tmp_path, "hncacb.xpk", XPK_3D))
    assert pl.name == "hncacb" and pl.ndim == 3
    assert [d.name for d in pl.dims] == ["HN", "13C", "15N"]
    assert pl.nuclei == ("1H", "13C", "15N")
    assert pl.dims[1].sf == pytest.approx(125.765)
    assert pl.dims[2].sw_ppm == pytest.approx(1013.582 / 50.684)
    assert pl.peaks["peak"].tolist() == [0, 3]  # the list's numbers, not row positions
    np.testing.assert_allclose(pl.ppm(1), [56.10, 38.20])
    np.testing.assert_allclose(pl.width(2), [0.30, 0.25])
    assert pl.labels(2).tolist() == ["12.N", "13.N"]
    # one label per peak for showing: the proton one, else the first labelled dimension, so a
    # label in 15N only is kept (the peak table reads that peak as unassigned)
    assert pl.label().tolist() == ["12.HN", "13.N"]
    assert pl.peaks["intensity"].tolist() == [5.5, -2.1]
    assert pl.peaks["comment"].tolist() == ["", "weak"]
    # the peak table of the list, as read_xpk makes it (HN and 15N)
    assert pl.table is not None
    pd.testing.assert_frame_equal(pl.table, io.read_xpk(tmp_path / "hncacb.xpk"))
    assert pl.table["label"].isna().tolist() == [False, True]
    # what was read is kept for writing the list back
    assert pl.source.header.dims == ["HN", "13C", "15N"]
    assert pl.describe() == "1H x 13C x 15N, 2 peaks"


def test_xpk_homonuclear_nuclei_from_frequencies(tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        (pl,) = io.read_peaklists_nd(_write(tmp_path, "noesy.xpk", XPK_HH))
    assert pl.nuclei == ("1H", "1H")
    assert pl.table is None  # no heteronucleus: no peak table, and it says so
    assert "no peak table" in caplog.text
    assert pl.label().tolist() == ["5.HA"]


def test_xpk_2d_matches_the_peak_table(tmp_path):
    p = _write(tmp_path, "test_283K.xpk", XPK)
    (pl,) = io.read_peaklists_nd(p)
    t = io.read_xpk(p)
    assert pl.nuclei == ("1H", "15N")
    np.testing.assert_allclose(pl.ppm(0), t["ppm_h"])
    np.testing.assert_allclose(pl.ppm(1), t["ppm_x"])
    assert pl.peaks["peak"].tolist() == t["peak"].tolist()


def test_sparky_3d(tmp_path):
    (pl,) = io.read_peaklists_nd(_write(tmp_path, "cbcanh.list", SPARKY_3D))
    assert [d.name for d in pl.dims] == ["w1", "w2", "w3"]
    assert pl.nuclei == ("15N", "13C", "1H")  # from the atoms assigned in each
    assert pl.labels(1).tolist() == ["G12.CA", "G12.CB", ""]  # residue carried from w1
    assert pl.labels(2).tolist() == ["G12.H", "G12.H", ""]
    assert pl.peaks["intensity"].tolist() == [5000, -3000, 1200]
    assert pl.table is not None  # 1H from w3, 15N from w1
    np.testing.assert_allclose(pl.table["ppm_h"], [8.20, 8.20, 8.40])
    np.testing.assert_allclose(pl.table["ppm_x"], [120.30, 120.30, 118.70])
    assert pl.table["nucleus_x"].iloc[0] == "15N"


def test_sparky_dimension_of_mixed_atoms_has_no_nucleus(tmp_path, caplog):
    text = "Assignment w1 w2\nG12N-H 120.3 8.2\nG13CA-HA 56.1 4.2\n"
    with caplog.at_level(logging.WARNING):
        (pl,) = io.read_peaklists_nd(_write(tmp_path, "mixed.list", text))
    assert pl.nuclei == (None, "1H")
    assert "nucleus is left unknown" in caplog.text
    assert pl.table is None  # no heteronucleus dimension known


def test_star_lists_as_two_dimensions_and_nef_shifts(tmp_path):
    pls = io.read_peaklists_nd(_write(tmp_path, "prot.str", STAR))
    assert [p.ndim for p in pls] == [2] * len(pls)
    t = io.read_peaklist(tmp_path / "prot.str")
    assert sum(len(p.peaks) for p in pls) == len(t)
    nef = io.read_peaklists_nd(_write(tmp_path, "x.nef", NEF))
    # the shifts as expected peaks; the one peak list whole, named after the file (tests/test_nef)
    assert [p.name for p in nef] == ["x_shifts_default", "x"]


def test_from_table_keeps_raw_labels():
    from nmrtools import peaks as pk

    t = pk.make_table([
        {"peaklist": "a", "peak": 4, "ppm_h": 8.1, "ppm_x": 120.0, "nucleus_x": "15N",
         "label_h_raw": "", "label_x_raw": "7.N", "intensity": 2.0},
        {"peaklist": "a", "peak": 9, "ppm_h": 7.9, "ppm_x": 118.0, "nucleus_x": "15N",
         "label_h_raw": "8.HN", "label_x_raw": "8.N"},
    ])  # fmt: skip
    pl = PeakList.from_table(t)
    assert pl.name == "a" and pl.nuclei == ("1H", "15N")
    assert pl.peaks["peak"].tolist() == [4, 9]
    assert pl.label().tolist() == ["7.N", "8.HN"]
    with pytest.raises(ValueError, match="one peak list"):
        PeakList.from_table(pk.concat([t, t.assign(peaklist="b")]))


@pytest.mark.skipif(not DATA.exists(), reason="test data not found")
def test_real_lists_read_whole():
    """Every .xpk among the first 400 under the test data that parses at all reads with all its
    dimensions, every dimension's nucleus is known, and where the peak table reader works the
    tables agree."""
    from nmrtools.io.xpk import parse_xpk

    files = sorted(DATA.rglob("*.xpk"))[:400]
    assert files
    n3 = n_read = 0
    for f in files:
        try:
            parse_xpk(f)
        except ValueError:
            continue  # not a readable .xpk (empty, cut short)
        try:
            t = io.read_xpk(f)
        except ValueError:
            t = None  # no proton and heteronucleus pair
        (pl,) = io.read_peaklists_nd(f)
        n_read += 1
        assert all(pl.nuclei), (f, pl.dims)
        n3 += pl.ndim == 3
        if t is not None:
            pd.testing.assert_frame_equal(pl.table, t)
            assert len(pl.peaks) == len(t)
    assert n_read > 300 and n3 > 0


def test_editing_keeps_numbers_and_the_table(tmp_path):
    (pl,) = io.read_peaklists_nd(_write(tmp_path, "hncacb.xpk", XPK_3D))
    assert pl.next_number() == 4  # after the highest (3), not the count
    numbers = pl.add([{"ppm_0": 7.9, "ppm_1": 60.0, "ppm_2": 121.0, "width_0": 0.03,
                       "intensity": 3.0, "peak": 99}])  # fmt: skip
    assert numbers == [4] and pl.peaks["peak"].tolist() == [0, 3, 4]
    assert pl.labels(0).tolist() == ["12.HN", "", ""]
    pl.update(3, ppm_0=8.45, label_0="13.HN", comment="moved")
    assert pl.peaks.loc[1, ["ppm_0", "label_0", "comment"]].tolist() == [8.45, "13.HN", "moved"]
    # the peak table follows the edits
    assert pl.table["peak"].tolist() == [0, 3, 4]
    assert pl.table.set_index("peak").loc[3, "label"] == "13.HN"
    assert pl.delete([0, 77]) == 1 and pl.peaks["peak"].tolist() == [3, 4]
    assert pl.table["peak"].tolist() == [3, 4]
    with pytest.raises(KeyError):
        pl.update(0, ppm_0=1.0)
    with pytest.raises(KeyError):
        pl.update(3, nonsense=1.0)


def test_xpk_round_trip_keeps_unchanged_fields(tmp_path):
    from nmrtools.io.xpk import parse_xpk

    src = _write(tmp_path, "hncacb.xpk", XPK_3D.replace("{0.0} {} {12.N}", "{0.0} {x} {12.N}"))
    (pl,) = io.read_peaklists_nd(src)
    out = tmp_path / "copy.xpk"
    io.write_xpk_peaklist(pl, out)
    assert parse_xpk(out)[1].equals(parse_xpk(src)[1])  # every field as read
    # an edit changes only its fields; the peak's other fields (user field "x") stay as read
    pl.update(0, ppm_2=120.5, intensity=6.0)
    pl.add([{"ppm_0": 7.9, "ppm_1": 60.0, "ppm_2": 121.0}])
    io.write_xpk_peaklist(pl, out)
    header, raw = parse_xpk(out)
    assert header.dims == ["HN", "13C", "15N"] and header.sf == [500.132, 125.765, 50.684]
    first = raw.iloc[0]
    assert first["15N.P"] == "120.50000" and first["int"] == "6"
    assert first["13C.U"] == "x" and first["HN.P"] == "8.20"  # unchanged text kept
    new = raw.iloc[2]
    assert new["pk"] == "4" and new["HN.E"] == "++" and new["HN.L"] == ""
    (back,) = io.read_peaklists_nd(out)
    np.testing.assert_allclose(back.ppm(2), [120.5, 118.7, 121.0])


def test_write_xpk_from_another_format(tmp_path):
    from tests.test_peaklists import SPARKY_3D

    (pl,) = io.read_peaklists_nd(_write(tmp_path, "c.list", SPARKY_3D))
    out = tmp_path / "c.xpk"
    io.write_xpk_peaklist(pl, out)
    (back,) = io.read_peaklists_nd(out)
    assert [d.name for d in back.dims] == ["w1", "w2", "w3"]
    np.testing.assert_allclose(back.ppm(1), pl.ppm(1))
    assert back.labels(2).tolist() == pl.labels(2).tolist()


@pytest.mark.skipif(not DATA.exists(), reason="test data not found")
def test_real_lists_written_back_as_read(tmp_path):
    """Every readable .xpk among the first 400 under the test data is written back field for
    field as read, and its peak table made again from the peaks equals the reader's."""
    from nmrtools.io.xpk import parse_xpk

    out = tmp_path / "x.xpk"
    n = 0
    for f in sorted(DATA.rglob("*.xpk"))[:400]:
        try:
            (pl,) = io.read_peaklists_nd(f)
        except ValueError:
            continue
        io.write_xpk_peaklist(pl, out)
        h1, r1 = parse_xpk(f)
        h2, r2 = parse_xpk(out)
        assert h1 == h2 and r1.equals(r2), f
        if pl.table is not None:
            pd.testing.assert_frame_equal(pl.to_table(), pl.table)
        n += 1
    assert n > 300


def test_sparky_written_whole_and_what_it_leaves_out(tmp_path):
    """`io.write_sparky_peaklist`: every dimension in Sparky's order (the direct one last;
    a list read from Sparky as read), assignments in Sparky's form, heights; `sparky_not_kept`
    names what is left out (docs/GUI.md, "Peak lists", "Writing")."""
    (pl,) = io.read_peaklists_nd(_write(tmp_path, "h.xpk", XPK_3D))
    pl.update(3, fixed=True)
    lost = io.sparky_not_kept(pl)
    assert lost == ["1 fixed peak", "1 comment", "linewidths and box sizes",
                    "peak numbers (Sparky lists number peaks by line, from 0)"]  # fmt: skip
    out = tmp_path / "h.list"
    io.write_sparky_peaklist(pl, out)
    lines = out.read_text().splitlines()
    assert lines[0].split() == ["Assignment", "w1", "w2", "w3", "Data", "Height"]
    assert lines[2].split() == ["12N-CA-H", "120.3000", "56.1000", "8.2000", "5.5"]
    assert lines[3].split()[0] == "13N-?-?"  # labelled in 15N only
    (back,) = io.read_peaklists_nd(out)
    assert back.nuclei == ("15N", "13C", "1H")
    np.testing.assert_allclose(back.ppm(2), pl.ppm(0))
    assert back.labels(0).tolist() == ["12.N", "13.N"] and back.labels(2).tolist() == ["12.H", ""]
    # read from Sparky: written back in the order read; nothing left out of it
    io.write_sparky_peaklist(back, tmp_path / "again.list")
    (again,) = io.read_peaklists_nd(tmp_path / "again.list")
    pd.testing.assert_frame_equal(again.peaks, back.peaks)
    assert io.sparky_not_kept(back) == []
    # labels that are not a residue and an atom: written as ?, and said so
    back.update(0, label_2="sc1")
    assert "1 label not of a residue and atom (written as ?)" in io.sparky_not_kept(back)
