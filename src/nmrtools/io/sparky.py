# SPDX-License-Identifier: GPL-3.0-or-later
"""Sparky ``.list`` peak lists.

A Sparky list has a header line and one line per peak::

      Assignment         w1         w2   Data Height
          G12N-H    118.702      7.671        123456
             ?-?    116.775      7.526         98765

The assignment names one atom per dimension, joined by ``-``; later atoms may leave out the
residue (``G12N-H``). For a 15N HSQC, w1 is usually the 15N shift and w2 the proton shift.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from nmrtools import peaks as pk
from nmrtools._deprecation import renamed_kwargs

# residue name, number, optional minor-state letter (lower case), atom (starting upper case)
_ATOM = re.compile(r"^([A-Za-z]*?)(-?\d+)([a-z]?)([A-Z][A-Za-z0-9']*)$")
_KNOWN = {"Height": "intensity", "Data Height": "intensity", "Volume": "volume"}


def _split_assignment(assignment: str) -> list[str]:
    """Atoms of a Sparky assignment. ``-`` separates atoms, so a negative residue number shows
    up as an empty or residue-name-only part before a part starting with a digit
    (``M-1N-H`` -> ``M-1N``, ``H``)."""
    parts = assignment.split("-")
    out: list[str] = []
    i = 0
    while i < len(parts):
        part = parts[i]
        if (part == "" or part.isalpha()) and i + 1 < len(parts) and parts[i + 1][:1].isdigit():
            out.append(f"{part}-{parts[i + 1]}")
            i += 2
        else:
            out.append(part)
            i += 1
    return out


def _proton_label(assignment: str, h_index: int) -> str:
    """The proton label (``"<resname><resid>.<atom>"``) from a Sparky assignment, or "" if
    unassigned. Later atoms may leave out the residue, which carries over from earlier ones."""
    parts = _split_assignment(assignment)
    if h_index >= len(parts) or "?" in parts[h_index]:
        return ""
    residue = None
    for i, part in enumerate(parts):
        m = _ATOM.match(part)
        if m:
            residue = m.group(1) + m.group(2) + m.group(3)
            atom = m.group(4)
        else:
            atom = part
        if i == h_index:
            return f"{residue}.{atom}" if residue is not None else ""
    return ""


@renamed_kwargs(sample="peaklist")
def read_sparky(
    path: str | Path,
    peaklist: str | None = None,
    h_column: str = "w2",
    x_column: str = "w1",
    nucleus_x: str = "15N",
) -> pd.DataFrame:
    """Read a Sparky ``.list`` file into a peak table.

    ``h_column`` and ``x_column`` say which shift columns hold the proton and heteronucleus
    shifts (by default w2 and w1, as in a 15N HSQC); Sparky lists do not record nuclei, so
    ``nucleus_x`` says which heteronucleus it is. Peaks are numbered from 0 in file order.
    ``Height``/``Data Height`` become ``intensity`` and ``Volume`` becomes ``volume``.
    """
    path = Path(path)
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"{path}: empty file")
    header = lines[0].replace("Data Height", "Data_Height").split()
    header = [h.replace("Data_Height", "Data Height") for h in header]
    if header[0] != "Assignment":
        raise ValueError(f"{path}: first column is {header[0]!r}, expected 'Assignment'")
    for col in (h_column, x_column):
        if col not in header:
            raise ValueError(f"{path}: no column {col!r} in {header}")
    h_index = int(h_column.lstrip("w")) - 1

    records = []
    for n, line in enumerate(lines[1:]):
        fields = line.split()
        if len(fields) < len(header):
            raise ValueError(
                f"{path}: line {n + 2} has {len(fields)} fields, expected {len(header)}"
            )
        values = dict(zip(header, fields, strict=False))
        assignment = values["Assignment"]
        rec = {
            "peaklist": peaklist if peaklist is not None else path.stem,
            "peak": n,
            "ppm_h": float(values[h_column]),
            "ppm_x": float(values[x_column]),
            "nucleus_x": pk.normalize_nucleus(nucleus_x),
            "label_h_raw": _proton_label(assignment, h_index),
            "label_x_raw": assignment,
        }
        for col, name in _KNOWN.items():
            if col in values:
                rec[name] = float(values[col])
        records.append(rec)
    return pk.make_table(records)


def sparky_assignment(
    resid: object, atom: object, resname: object = None, state: object = None
) -> str:
    """The Sparky assignment for a normalised label, such as ``W103NE1-HE1``, ``88N-H`` or, for
    a minor state, ``280bN-H`` (``?-?`` if unassigned)."""
    if resid is None or pd.isna(resid) or atom is None:
        return "?-?"
    h_atom = "H" if atom == "HN" else atom
    prefix = resname if isinstance(resname, str) else ""
    suffix = state if isinstance(state, str) else ""
    return f"{prefix}{int(resid)}{suffix}{pk.bonded_x_atom(atom)}-{h_atom}"


def write_sparky(table: pd.DataFrame, path: str | Path, intensity: bool = False) -> None:
    """Write one peak list's table as a Sparky list (w1 = heteronucleus, w2 = proton).

    Assignments come from the normalised labels. With ``intensity`` a ``Data Height`` column is
    added.
    """
    table = pk.peaklist_column(table)
    if table["peaklist"].nunique() > 1:
        raise ValueError("write_sparky writes one peak list; select its rows first")
    head = f"{'Assignment':>17}{'w1':>11}{'w2':>11}"
    if intensity:
        head += f"{'Data Height':>15}"
    out = [head, ""]
    for row in table.itertuples(index=False):
        assignment = sparky_assignment(row.resid, row.atom, row.resname, row.state)
        line = f"{assignment:>17}{row.ppm_x:>11.3f}{row.ppm_h:>11.3f}"
        if intensity:
            line += f"{(row.intensity if pd.notna(row.intensity) else 0):>15.0f}"
        out.append(line)
    Path(path).write_text("\n".join(out) + "\n")
