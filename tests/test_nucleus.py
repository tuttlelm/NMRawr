# SPDX-License-Identifier: GPL-3.0-or-later
"""Heteronucleus handling: 15N and 13C lists, scaling, plots, checks and PyMOL targets."""

import numpy as np
import pandas as pd
import pytest

from nmrtools import compare, export, io, plots
from nmrtools import peaks as pk
from nmrtools.nomenclature import bonded_carbon
from nmrtools.sequence import Sequence, check_numbering
from tests.conftest import make_peaks

CHSQC = """label dataset sw sf
1H 13C
c.nv
8000 20000
600.13 150.9

1H.L 1H.P 1H.W 1H.B 1H.E 1H.J 1H.U 13C.L 13C.P 13C.W 13C.B 13C.E 13C.J 13C.U vol int stat comment flag0
0 {5.ha} 4.30 0.02 0.03 ++ {0.0} {} {5.ca} 55.0 0.2 0.3 ++ {0.0} {} 0.0 1.0 0 {} 0
1 {6.hd11} 0.80 0.02 0.03 ++ {0.0} {} {6.cd1} 24.0 0.2 0.3 ++ {0.0} {} 0.0 1.0 0 {} 0
"""


def _c13(peaklist, rows):
    return make_peaks(peaklist, rows).assign(nucleus_x="13C")


@pytest.mark.parametrize(
    "name, nucleus",
    [("15N", "15N"), ("N", "15N"), ("NH", "15N"), ("13C", "13C"), ("C", "13C"), ("CA", "13C"),
     ("HN", None), ("", None), (None, None)],
)  # fmt: skip
def test_normalize_nucleus(name, nucleus):
    assert pk.normalize_nucleus(name) == nucleus


def test_xpk_records_13c(tmp_path):
    p = tmp_path / "c.xpk"
    p.write_text(CHSQC)
    t = io.read_xpk(p)
    assert t["nucleus_x"].tolist() == ["13C", "13C"]
    assert t["label"].tolist() == ["5.HA", "6.HD11"]


def test_scale_defaults_and_overrides():
    n = pk.concat(
        [make_peaks("a", [("1.hn", 8.0, 120.0)]), make_peaks("b", [("1.hn", 8.0, 121.0)])]
    )
    n = n.assign(nucleus_x="15N")
    c = pk.concat([_c13("a", [("1.ha", 4.0, 55.0)]), _c13("b", [("1.ha", 4.0, 56.0)])])
    assert pk.resolve_scale(n, ["a", "b"]) == 5.0
    assert pk.resolve_scale(c, ["a", "b"]) == 1.0  # 13C unscaled by default
    assert pk.resolve_scale(n, ["a", "b"], {"15N": 6.5}) == 6.5
    assert pk.resolve_scale(c, ["a", "b"], 4) == 4.0
    assert compare.assigned_csp(n, "a")["csp"].tolist() == pytest.approx([0.2])
    assert compare.assigned_csp(c, "a")["csp"].tolist() == pytest.approx([1.0])
    assert compare.assigned_csp(c, "a", scale_x={"13C": 4})["csp"].tolist() == pytest.approx([0.25])
    unknown = make_peaks("u", [("1.hn", 8.0, 120.0)])
    assert pk.resolve_scale(unknown, ["u"]) == 5.0  # not recorded: taken as 15N


def test_mixed_nuclei_are_refused():
    t = pk.concat(
        [make_peaks("n", [("1.hn", 8.0, 120.0)]).assign(nucleus_x="15N"),
         _c13("c", [("1.ha", 4.0, 55.0)])]
    )  # fmt: skip
    with pytest.raises(ValueError, match="different heteronuclei"):
        compare.csd_matrix(t)
    with pytest.raises(ValueError, match="different heteronuclei"):
        compare.assigned_csp(t, "n")


def test_plot_axis_follows_nucleus():
    c = pk.concat([_c13("a", [("1.ha", 4.0, 55.0)]), _c13("b", [("1.ha", 4.1, 56.0)])])
    fig = plots.plot_overlay(c)
    assert "13" in fig.axes[0].get_ylabel()
    fig = plots.plot_pair(c, "a", "b", compare.pair_peaks(c, "a", "b"))
    assert all("13" in ax.get_ylabel() for ax in fig.axes)


def test_numbering_check_ignores_carbon_he1():
    # His HE1 is a CH: in a 13C list it is not a misplaced tryptophan indole
    seq = Sequence("GSHA", start=1)
    c = _c13("c", [("3.he1", 7.7, 137.0), ("4.ha", 4.3, 52.0)])
    assert check_numbering(c, seq)["c"].conflicts == 0
    n = make_peaks("n", [("3.he1", 10.1, 129.0)])
    assert check_numbering(n, seq)["n"].he1_off_trp == [3]


@pytest.mark.parametrize(
    "atom, resname, carbon",
    [("HA", "A", "CA"), ("HA2", "G", "CA"), ("HB2", "K", "CB"), ("HD2", "K", "CD"),
     ("HD2", "F", "CD2"), ("HD11", "L", "CD1"), ("HG21", "V", "CG2"), ("HG12", "I", "CG1"),
     ("HE1", "M", "CE"), ("HE1", "H", "CE1"), ("HD1*", "L", "CD1"), ("QD1", "L", "CD1"),
     ("QB", "A", "CB"), ("HH2", "W", "CH2"), ("HA", None, "CA"), ("HB3", None, "CB"),
     ("HD11", None, "CD1"), ("HE2", None, "CE2")],
)  # fmt: skip
def test_bonded_carbon(atom, resname, carbon):
    assert bonded_carbon(atom, resname) == carbon


def test_pymol_targets_carbons_for_13c(tmp_path):
    tab = pd.DataFrame(
        {"label": ["5.HA", "6.HD11"], "csp": [0.1, 0.2], "resname": ["A", "L"],
         "nucleus_x": ["13C", "13C"]}
    )  # fmt: skip
    vals = export.residue_values(tab, "csp", atoms=None)
    p = tmp_path / "c.pml"
    export.write_pymol_script(vals, p, "prot")
    text = p.read_text()
    assert "resi 5 and name CA, b=0.1" in text and "resi 5 and name N+CA+C+O" in text
    assert "resi 6 and name CD1, b=0.2" in text and "show spheres, (prot) and resi 6" in text
    assert np.isclose(vals["value"].sum(), 0.3)
