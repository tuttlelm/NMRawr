# SPDX-License-Identifier: GPL-3.0-or-later
"""Residue names and hydrogen atom names.

Atom names are normalised to BMRB (IUPAC) names, except that the backbone amide proton is
``HN`` (BMRB ``H``), as in the notebooks. Conversions between naming systems come from BMRB's
atom nomenclature table (``data/atom_nom.tsv``), which lists each hydrogen in the BMRB, PDB
(version 2, such as ``1HD2``), UCSF, MSI, XPLOR, SYBYL, MIDAS and DIANA systems.

Normalising an atom name (`normalize_atom`):

1. PDB version 2 names that start with a digit are rewritten (``1HD2`` -> ``HD21``).
2. Backbone amide spellings (``H``, ``HN``, ``NH``, ``N``) become ``HN``.
3. Without a residue type, names that mean one group in every residue are converted:
   tryptophan indole ``HE1``/``HNE1``/``NE1``/``E1`` -> ``HE1``; arginine Nε-H ``HE``/``HNE``/``NE``
   -> ``HE``; histidine ``ND1`` and UCSF ``HND1``/``HNE2`` (histidine) and ``HNZ1``-``3`` (lysine)
   to BMRB. A bare ``E`` (Trp or Arg?) and UCSF ``HN21`` (Asn or Gln?) are kept as written.
4. With a residue type: a bare ``E``, ``HE`` or ``NE`` on a tryptophan is its indole (``HE1``), and
   a bare ``E`` or ``NE`` on an arginine is ``HE``; ``ND1``/``NE2`` on a histidine is its
   imidazole proton. Then, if the list's naming system is given, its name is
   converted through the table; otherwise a name that is already a BMRB name for that residue
   is kept, and a name that matches exactly one BMRB atom of that residue in the other systems
   is converted (UCSF ``HN21`` on Asn -> ``HD21``, on Gln -> ``HE21``). Names that match several
   are kept as written.
"""

from __future__ import annotations

import functools
import re
from importlib import resources

SYSTEMS: tuple[str, ...] = ("BMRB", "PDB", "UCSF", "MSI", "XPLOR", "SYBYL", "MIDAS", "DIANA")

THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}  # fmt: skip
ONE_LETTER = frozenset(THREE_TO_ONE.values())

_BACKBONE = frozenset({"H", "HN", "NH", "N"})
_TRP_INDOLE = frozenset({"HE1", "HNE1", "NE1", "E1"})
_ARG_NE = frozenset({"HE", "HNE", "NE"})
# names that mean one proton in whichever residue has them: UCSF names, and ND1 (only His has an
# ND1-H; NE2 is His or the Gln NH2, so it is not here)
_UCSF_UNIQUE = {
    "HND1": "HD1", "HNE2": "HE2", "HNZ1": "HZ1", "HNZ2": "HZ2", "HNZ3": "HZ3", "ND1": "HD1",
}  # fmt: skip
_PDB_V2 = re.compile(r"(\d)(H[A-Z0-9]*)")


def residue_code(name: str | None) -> str | None:
    """One-letter code from a one- or three-letter residue name (any case), else None."""
    if not name:
        return None
    n = name.strip().upper()
    if len(n) == 1 and n in ONE_LETTER:
        return n
    return THREE_TO_ONE.get(n)


@functools.cache
def _table() -> dict[str, list[dict[str, str]]]:
    """Rows of the BMRB table by one-letter residue code (and NX/CX for the termini)."""
    text = resources.files("nmrtools.data").joinpath("atom_nom.tsv").read_text()
    columns = None
    rows: dict[str, list[dict[str, str]]] = {}
    for line in text.splitlines():
        if line.startswith("# A.A."):
            columns = [c.strip().rstrip("*") for c in line.lstrip("# ").split("\t")]
            continue
        if not line.strip() or line.startswith("#"):
            continue
        if columns is None:
            raise ValueError("atom_nom.tsv: data before the column line")
        fields = [f.strip() for f in line.split("\t")]
        rec = dict(zip(columns, fields, strict=False))
        rows.setdefault(rec["A.A."], []).append(rec)
    return rows


def to_bmrb(resname: str, atom: str, nomenclature: str | None = None) -> str | None:
    """The BMRB name of ``atom`` in residue ``resname`` (one-letter), or None if not resolved.

    With ``nomenclature`` (one of `SYSTEMS`), ``atom`` is looked up in that system. Otherwise a
    BMRB name is returned as is, and another system's name is converted only when it matches
    exactly one BMRB atom of the residue.
    """
    rows = [r for r in _table().get(resname, []) if r["BMRB"].startswith("H")]
    if nomenclature is not None:
        if nomenclature not in SYSTEMS:
            raise ValueError(f"unknown nomenclature {nomenclature!r}; choose from {SYSTEMS}")
        hits = {r["BMRB"] for r in rows if r.get(nomenclature) == atom}
        return hits.pop() if len(hits) == 1 else None
    if any(r["BMRB"] == atom for r in rows):
        return atom
    hits = {r["BMRB"] for r in rows if any(r.get(s) == atom for s in SYSTEMS[1:])}
    return hits.pop() if len(hits) == 1 else None


def normalize_atom(
    atom: str | None, resname: str | None = None, nomenclature: str | None = None
) -> str:
    """Normalise a proton atom name (see the module description). An empty name is ``HN``."""
    a = (atom or "").strip().upper()
    if not a:
        return "HN"
    m = _PDB_V2.fullmatch(a)
    if m:
        a = m.group(2) + m.group(1)
    if a in _BACKBONE:
        return "HN"
    if resname is not None:
        if resname == "W" and (a in _TRP_INDOLE or a in _ARG_NE or a == "E"):
            return "HE1"
        if resname == "R" and (a in _ARG_NE or a == "E"):
            return "HE"
        if resname == "H" and a in ("ND1", "NE2"):  # imidazole NH named by its nitrogen
            return "H" + a[1:]
        converted = to_bmrb(resname, a, nomenclature)
        if converted is not None:
            return converted
        if nomenclature is None:
            return a
        # not in that system's table: fall back to the residue-independent rules
    if a in _TRP_INDOLE:
        return "HE1"
    if a in _ARG_NE:
        return "HE"
    return _UCSF_UNIQUE.get(a, a)


_BONDED_N = {
    "HN": "N", "HE1": "NE1", "HE": "NE", "HD1": "ND1", "HE2": "NE2",
    "HH11": "NH1", "HH12": "NH1", "HH21": "NH2", "HH22": "NH2",
    "HD21": "ND2", "HD22": "ND2", "HE21": "NE2", "HE22": "NE2",
    "HZ1": "NZ", "HZ2": "NZ", "HZ3": "NZ", "H1": "N", "H2": "N", "H3": "N",
}  # fmt: skip


def bonded_x_atom(atom: str) -> str:
    """The nitrogen bonded to a normalised proton: HN -> N, HE1 -> NE1 (Trp indole), HE -> NE
    (Arg), HD21 -> ND2, HE21 -> NE2 (side-chain NH2), HZ1 -> NZ (Lys)."""
    return _BONDED_N.get(atom, "N" + (atom[1:-1] if len(atom) >= 4 else atom[1:]))


def _carbons(resname: str) -> set[str]:
    """BMRB carbon names of a residue (from the nomenclature table)."""
    return {r["BMRB"] for r in _table().get(resname, []) if r["BMRB"].startswith("C")}


def bonded_carbon(atom: str, resname: str | None = None) -> str:
    """The carbon bonded to a carbon-bound proton: HA -> CA, HB2 -> CB, HD11 -> CD1 (methyl),
    HD1 -> CD1 (aromatic), Lys HD2 -> CD, Met HE1 -> CE.

    Methyl pseudo-atoms (``HD1*``, ``HD1#``, CYANA ``QD1``, ``MD1``) map to their carbon. With the
    residue type the carbon is looked up in the BMRB table; without it, a proton index digit is
    dropped from Hα/Hβ/Hγ names and from names with two digits, and aromatic-style names
    (``HD1``, ``HE2``) keep theirs, which can be wrong for side chains such as Lys HD2.
    """
    a = atom.strip().upper().rstrip("*#%")
    if a[:1] in ("Q", "M"):
        a = "H" + a[1:]
    stem = a[1:]
    candidates = ["C" + stem]
    if stem[-1:].isdigit():
        candidates.append("C" + stem[:-1])
    if stem[-2:].isdigit():
        candidates.append("C" + stem[:-2])
    if resname is not None:
        carbons = _carbons(resname)
        for c in candidates:
            if c in carbons:
                return c
    digits = len(stem) - len(stem.rstrip("0123456789"))
    if digits >= 2 or (digits == 1 and stem[:1] in ("A", "B", "G")):
        return "C" + stem[:-1]
    return "C" + stem
