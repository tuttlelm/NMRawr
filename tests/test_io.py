# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pandas as pd
import pytest

from nmrtools import io

XPK = """label dataset sw sf
HN 15N
283K.nv
3863.50463867 2311.60400391
600.132995605 60.8180007935

HN.L HN.P HN.W HN.B HN.E HN.J HN.U 15N.L 15N.P 15N.W 15N.B 15N.E 15N.J 15N.U vol int stat comment flag0
0 {119.hn} 9.18638 0.05337 0.05609 ++ {0.0} {} {119.n} 135.50484 0.29021 0.31470 ++ {0.0} {} 0.0 1.8820 0 {} 0
1 {} 9.39879 0.04065 0.04479 ++ {0.0} {} {} 134.80594 0.36780 0.41050 ++ {0.0} {} 0.0 1.8641 0 {a comment} 0
5 {`140.hn} 7.73483 0.03591 0.05564 ++ {0.0} {} {140.n} 123.97549 0.25071 0.44543 ++ {0.0} {} 2.5 21.0214 -1 {} 0
"""

# header with a condition line and no blank line, 1H/N dimension names
XPK_CONDITION = """label dataset sw sf condition
1H N
x.nv
1000 2000
500.13 50.68
sample condition text
1H.L 1H.P 1H.W 1H.B 1H.E 1H.J 1H.U N.L N.P N.W N.B N.E N.J N.U vol int stat comment flag0
3 {7.H} 8.1 0.05 0.05 ++ {0.0} {?} {7.N} 121.2 0.4 0.4 ++ {0.0} {?} 0.0 1.1 0 {?} 0
"""


@pytest.fixture
def xpk_path(tmp_path):
    p = tmp_path / "test_283K.xpk"
    p.write_text(XPK)
    return p


def test_read_xpk(xpk_path):
    f = io.read_xpk_file(xpk_path)
    t = f.table
    assert f.header.dims == ["HN", "15N"]
    assert f.header.dataset == "283K.nv"
    assert f.header.sf == [600.132995605, 60.8180007935]
    assert t["peaklist"].unique().tolist() == ["test_283K"]
    assert t["peak"].tolist() == [0, 1, 5]
    assert t["label"].tolist() == ["119.HN", None, "140.HN"]
    np.testing.assert_allclose(t["ppm_x"], [135.50484, 134.80594, 123.97549])
    assert t["comment"].tolist() == ["", "a comment", ""]
    assert t["status"].tolist() == [0, 0, -1]
    np.testing.assert_allclose(t["intensity"], [1.8820, 1.8641, 21.0214])


def test_read_xpk_condition_header(tmp_path):
    p = tmp_path / "c.xpk"
    p.write_text(XPK_CONDITION)
    f = io.read_xpk_file(p, peaklist="s1")
    assert f.header.condition == "sample condition text"
    assert f.table["label"].tolist() == ["7.HN"]
    assert f.table["ppm_h"].tolist() == [8.1]
    assert f.table["peaklist"].tolist() == ["s1"]


def test_read_xpk_bad_line(tmp_path):
    p = tmp_path / "bad.xpk"
    p.write_text(XPK + "6 {1.hn} 8.0\n")
    with pytest.raises(ValueError, match="line 11"):
        io.read_xpk(p)


def test_xpk_round_trip(xpk_path, tmp_path):
    f = io.read_xpk_file(xpk_path)
    out = tmp_path / "out.xpk"
    io.write_xpk(f.table, out, f.header)
    g = io.read_xpk_file(out, peaklist="test_283K")
    cols = [
        "peak",
        "label",
        "ppm_h",
        "ppm_x",
        "label_h_raw",
        "label_x_raw",
        "width_h",
        "intensity",
        "volume",
        "status",
        "comment",
    ]
    pd.testing.assert_frame_equal(f.table[cols], g.table[cols])
    assert g.header.columns == f.header.columns


def test_sparky_round_trip(xpk_path, tmp_path):
    t = io.read_xpk(xpk_path)
    out = tmp_path / "s.list"
    io.write_sparky(t, out, intensity=True)
    text = out.read_text()
    assert "119N-H" in text and "?-?" in text and "Data Height" in text
    s = io.read_sparky(out)
    assert s["label"].tolist() == t["label"].tolist()
    np.testing.assert_allclose(s["ppm_h"], t["ppm_h"], atol=5e-4)
    np.testing.assert_allclose(s["ppm_x"], t["ppm_x"], atol=5e-4)


def test_read_sparky_forms(tmp_path):
    p = tmp_path / "x.list"
    p.write_text(
        "      Assignment         w1         w2   Data Height\n\n"
        "          G12N-H    118.702      7.671        123456\n"
        "      W45NE1-HE1    129.100     10.100          1000\n"
        "             ?-?    116.775      7.526         98765\n"
    )
    s = io.read_sparky(p)
    assert s["label"].tolist() == ["12.HN", "45.HE1", None]
    assert s["ppm_h"].tolist() == [7.671, 10.1, 7.526]
    assert s["intensity"].tolist() == [123456, 1000, 98765]


def test_load_peaklists(xpk_path, tmp_path):
    other = tmp_path / "other.xpk"
    other.write_text(XPK)
    t = io.load_peaklists([xpk_path, other])
    assert t["peaklist"].unique().tolist() == ["test_283K", "other"]
    t = io.load_peaklists([xpk_path, other], peaklists=["a", "b"])
    assert t["peaklist"].unique().tolist() == ["a", "b"]
    with pytest.raises(ValueError, match="not unique"):
        io.load_peaklists([xpk_path, other], peaklists=["a", "a"])


def test_write_labels_for_side_chains(tmp_path):
    """Heteronucleus labels made for peaks without one name the bonded atom (indole NE1)."""
    from tests.conftest import make_peaks

    t = make_peaks("s", [("103.he1", 10.1, 129.0), ("5.hn", 8.0, 120.0), ("20.HD21", 7.5, 112.0)])
    header = io.XpkHeader(dims=["HN", "15N"], dataset="s.nv", sw=[1.0, 1.0], sf=[600.0, 60.8])
    out = tmp_path / "s.xpk"
    io.write_xpk(t, out, header)
    assert io.read_xpk(out)["label_x_raw"].tolist() == ["103.NE1", "5.N", "20.ND2"]
    io.write_sparky(t, tmp_path / "s.list")
    text = (tmp_path / "s.list").read_text()
    assert "103NE1-HE1" in text and "5N-H" in text and "20ND2-HD21" in text


def test_sparky_negative_numbers_and_residue_names(tmp_path):
    p = tmp_path / "n.list"
    p.write_text(
        "      Assignment         w1         w2\n\n"
        "           M-1N-H    121.000      8.300\n"
        "            -3N-H    119.000      8.100\n"
        "          W0NE1-HE1  129.100     10.100\n"
        "           G12N-H    118.702      7.671\n"
    )
    s = io.read_sparky(p)
    assert s["label"].tolist() == ["-1.HN", "-3.HN", "0.HE1", "12.HN"]
    assert s["resname"].tolist() == ["M", None, "W", "G"]
    out = tmp_path / "out.list"
    io.write_sparky(s, out)
    assert "M-1N-H" in out.read_text() and "W0NE1-HE1" in out.read_text()
    assert io.read_sparky(out)["label"].tolist() == s["label"].tolist()


def test_xpk_negative_numbers(tmp_path):
    p = tmp_path / "neg.xpk"
    p.write_text(XPK.replace("{119.hn}", "{-5.hn}").replace("{119.n}", "{-5.n}"))
    f = io.read_xpk_file(p)
    assert f.table["label"].tolist()[0] == "-5.HN"
    out = tmp_path / "out.xpk"
    io.write_xpk(f.table, out, f.header)
    assert io.read_xpk(out)["resid"].tolist()[0] == -5


def test_load_peaklists_with_nomenclature(tmp_path):
    p = tmp_path / "k.xpk"
    p.write_text(XPK.replace("{119.hn}", "{K119.HE1}"))
    assert io.load_peaklists([p])["label"].tolist()[0] == "119.HE1"
    assert io.load_peaklists([p], nomenclature="XPLOR")["label"].tolist()[0] == "119.HE3"


def test_states_round_trip(tmp_path):
    from tests.conftest import make_peaks

    t = make_peaks(
        "s", [("280.hn", 8.17, 120.3), ("280b.hn", 8.46, 122.4), ("W45c.he1", 10.1, 129.0)]
    )
    header = io.XpkHeader(dims=["HN", "15N"], dataset="s.nv", sw=[1.0, 1.0], sf=[600.0, 60.8])
    io.write_xpk(t, tmp_path / "s.xpk", header)
    x = io.read_xpk(tmp_path / "s.xpk")
    assert x["label"].tolist() == ["280.HN", "280b.HN", "45c.HE1"]
    assert x["label_x_raw"].tolist() == ["280.N", "280b.N", "45c.NE1"]
    io.write_sparky(t, tmp_path / "s.list")
    text = (tmp_path / "s.list").read_text()
    assert "280bN-H" in text and "W45cNE1-HE1" in text
    s = io.read_sparky(tmp_path / "s.list")
    assert s["label"].tolist() == ["280.HN", "280b.HN", "45c.HE1"]
    assert s["state"].tolist() == [None, "b", "c"]
