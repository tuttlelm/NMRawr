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


def test_star_and_nef_lists_as_two_dimensions(tmp_path):
    pls = io.read_peaklists_nd(_write(tmp_path, "prot.str", STAR))
    assert [p.ndim for p in pls] == [2] * len(pls)
    t = io.read_peaklist(tmp_path / "prot.str")
    assert sum(len(p.peaks) for p in pls) == len(t)
    nef = io.read_peaklists_nd(_write(tmp_path, "x.nef", NEF))
    assert {p.name for p in nef} == {"x_shifts_default", "x_hsqc"}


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
