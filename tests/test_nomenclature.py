# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from nmrtools import nomenclature as nom


@pytest.mark.parametrize(
    "atom, resname, expected",
    [
        # residue-independent
        ("he1", None, "HE1"),
        ("HNE1", None, "HE1"),  # UCSF Trp indole
        ("NE1", None, "HE1"),
        ("E1", None, "HE1"),
        ("HE", None, "HE"),  # Arg NE-H
        ("HNE", None, "HE"),  # UCSF Arg
        ("NE", None, "HE"),
        ("E", None, "E"),  # Trp or Arg: kept
        ("1HD2", None, "HD21"),  # PDB version 2
        ("2HE2", None, "HE22"),
        ("1HH1", None, "HH11"),
        ("HND1", None, "HD1"),  # UCSF His
        ("ND1", None, "HD1"),
        ("HNZ2", None, "HZ2"),  # UCSF Lys
        ("HN21", None, "HN21"),  # Asn or Gln: kept
        ("", None, "HN"),
        ("n", None, "HN"),
        # with the residue type
        ("E", "W", "HE1"),
        ("HE", "W", "HE1"),
        ("NE", "W", "HE1"),
        ("E", "R", "HE"),
        ("NE", "R", "HE"),
        ("HN21", "N", "HD21"),
        ("HN21", "Q", "HE21"),
        ("HN11", "R", "HH11"),
        ("NE2", "H", "HE2"),
        ("NE2", "Q", "NE2"),  # which of the two NH2 protons: kept
        ("H", "A", "HN"),
        ("HD21", "N", "HD21"),
        ("HE1", "K", "HE1"),  # Lys CE proton: HE2 in UCSF/MSI, HE3 in XPLOR/SYBYL
        ("HB1", "K", "HB1"),  # likewise ambiguous
    ],
)
def test_normalize_atom(atom, resname, expected):
    assert nom.normalize_atom(atom, resname) == expected


@pytest.mark.parametrize(
    "atom, resname, system, expected",
    [
        ("HE1", "K", "UCSF", "HE2"),
        ("HE1", "K", "XPLOR", "HE3"),
        ("HB1", "K", "XPLOR", "HB3"),
        ("HH21", "R", "MSI", "HH22"),  # MSI swaps the Arg NH2 protons
        ("HN", "A", "UCSF", "HN"),
    ],
)
def test_normalize_atom_with_system(atom, resname, system, expected):
    assert nom.normalize_atom(atom, resname, system) == expected


def test_unknown_system():
    with pytest.raises(ValueError, match="unknown nomenclature"):
        nom.to_bmrb("K", "HE1", "CYANA")


@pytest.mark.parametrize(
    "name, code", [("W", "W"), ("trp", "W"), ("Arg", "R"), ("", None), ("X", None), ("Foo", None)]
)
def test_residue_code(name, code):
    assert nom.residue_code(name) == code


@pytest.mark.parametrize(
    "atom, x",
    [("HN", "N"), ("HE1", "NE1"), ("HE", "NE"), ("HD21", "ND2"), ("HE22", "NE2"),
     ("HH12", "NH1"), ("HZ1", "NZ"), ("HD1", "ND1"), ("HE2", "NE2")],
)  # fmt: skip
def test_bonded_x_atom(atom, x):
    assert nom.bonded_x_atom(atom) == x


def test_table_loads_all_residues():
    rows = nom._table()
    assert set(nom.ONE_LETTER) <= set(rows)
    assert {"NX", "CX"} <= set(rows)
