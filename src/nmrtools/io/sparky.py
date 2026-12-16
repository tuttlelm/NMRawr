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

import logging
import re
from pathlib import Path

import pandas as pd

from nmrtools import peaks as pk
from nmrtools._deprecation import renamed_kwargs
from nmrtools.peaklists import ListDim, PeakList

log = logging.getLogger(__name__)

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


def _parse_sparky(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """The header (column names) and one dict of fields per peak of a Sparky list."""
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"{path}: empty file")
    header = lines[0].replace("Data Height", "Data_Height").split()
    header = [h.replace("Data_Height", "Data Height") for h in header]
    if header[0] != "Assignment":
        raise ValueError(f"{path}: first column is {header[0]!r}, expected 'Assignment'")
    rows = []
    for n, line in enumerate(lines[1:]):
        fields = line.split()
        if len(fields) < len(header):
            raise ValueError(
                f"{path}: line {n + 2} has {len(fields)} fields, expected {len(header)}"
            )
        rows.append(dict(zip(header, fields, strict=False)))
    return header, rows


def _dim_labels(assignment: str, n: int) -> list[str]:
    """A label per dimension (``"<resname><resid>.<atom>"``) from a Sparky assignment, the
    residue carried from earlier atoms; "" for ``?`` or a missing atom."""
    parts = _split_assignment(assignment)
    out, residue = [], None
    for i in range(n):
        part = parts[i] if i < len(parts) else "?"
        m = _ATOM.match(part)
        if m:
            residue = m.group(1) + m.group(2) + m.group(3)
            atom = m.group(4)
        else:
            atom = part
        if "?" in part or not part:
            out.append("")
        elif m is None and residue is None:
            out.append(part)  # not understood (lower-case atoms...): kept as written
        else:
            out.append(f"{residue}.{atom}")
    return out


def _atom_nucleus(label: str) -> str | None:
    """The nucleus of a label's atom (``H``, ``HN``, ``HA`` -> 1H; ``N`` -> 15N; ``C``, ``CA``
    -> 13C; in a label not understood, such as ``881hn``, the letters after the number), else
    None."""
    atom = label.rsplit(".", 1)[-1] if "." in label else re.sub(r"^.*\d", "", label)
    return {"H": "1H", "N": "15N", "C": "13C"}.get(atom[:1].upper())


def read_sparky_peaklist(path: str | Path, peaklist: str | None = None) -> PeakList:
    """Read a Sparky ``.list`` with every dimension (`nmrtools.peaklists.PeakList`), named
    ``w1``, ``w2``... as in the file. Sparky lists do not record nuclei; each dimension's is
    taken from the atoms assigned in it when they agree (None otherwise). The peak table uses
    the last 1H dimension (the direct one, in Sparky's order) and a 15N dimension, else a 13C
    one (None when there is no such pair)."""
    path = Path(path)
    name = peaklist if peaklist is not None else path.stem
    header, rows = _parse_sparky(path)
    wcols = [h for h in header if re.fullmatch(r"w\d+", h)]
    if not wcols:
        raise ValueError(f"{path}: no shift columns (w1, w2...) in {header}")
    labels = [_dim_labels(r["Assignment"], len(wcols)) for r in rows]
    nuclei = []
    for i, w in enumerate(wcols):
        seen = {_atom_nucleus(lab[i]) for lab in labels if lab[i]} - {None}
        if len(seen) > 1:
            log.warning("%s: %s has atoms of %s; its nucleus is left unknown", path.name, w,
                        ", ".join(sorted(seen)))  # fmt: skip
        nuclei.append(seen.pop() if len(seen) == 1 else None)
    peaks = {"peak": range(len(rows))}
    for i, w in enumerate(wcols):
        peaks[f"label_{i}"] = [lab[i] for lab in labels]
        peaks[f"ppm_{i}"] = [float(r[w]) for r in rows]
    for col, target in _KNOWN.items():
        if col in header:
            peaks[target] = [float(r[col]) for r in rows]
    dims = tuple(ListDim(w, n) for w, n in zip(wcols, nuclei, strict=True))
    protons = [w for w, n in zip(wcols, nuclei, strict=True) if n == "1H"]
    hetero = [w for n_ in ("15N", "13C") for w, n in zip(wcols, nuclei, strict=True) if n == n_]
    table = None
    if protons and hetero:
        x = hetero[0]
        table = read_sparky(path, name, h_column=protons[-1], x_column=x,
                            nucleus_x=nuclei[wcols.index(x)])  # fmt: skip
    return PeakList(name, dims, pd.DataFrame(peaks), str(path), table)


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
    header, rows = _parse_sparky(path)
    for col in (h_column, x_column):
        if col not in header:
            raise ValueError(f"{path}: no column {col!r} in {header}")
    h_index = int(h_column.lstrip("w")) - 1

    records = []
    for n, values in enumerate(rows):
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


def _sparky_order(pl: PeakList) -> list[int]:
    """The list's dimensions in Sparky's order: as read for a list read from Sparky (``w1``,
    ``w2``...), else reversed (the direct dimension last, as Sparky writes w1 = 15N, w2 = 1H
    for an HSQC; lists from ``.xpk`` and those picked here have it first)."""
    names = [d.name for d in pl.dims]
    if names == [f"w{i + 1}" for i in range(pl.ndim)]:
        return list(range(pl.ndim))
    return list(reversed(range(pl.ndim)))


def _sparky_atom(label: str) -> tuple[str, str] | None:
    """(residue part, atom) of a label in Sparky's form (``G12``, ``N``; ``HN`` as ``H``), or
    None when the label is not a residue and an atom."""
    parts = pk.split_label(label)
    if parts.resid is None or not parts.atom or not re.fullmatch(r"[A-Za-z][A-Za-z0-9']*",
                                                                 parts.atom):  # fmt: skip
        return None
    atom = parts.atom.upper()
    atom = "H" if atom in ("HN", "NH") else atom
    return f"{parts.resname or ''}{parts.resid}{parts.state or ''}", atom


def sparky_peaklist_assignment(labels: list[str]) -> str:
    """The Sparky assignment of one peak from its labels in Sparky's dimension order: one atom
    per dimension joined by ``-``, the residue left out where it repeats the one before
    (``G12N-H``), ``?`` for a dimension without a residue-and-atom label."""
    out, last = [], None
    for lab in labels:
        got = _sparky_atom(lab)
        if got is None:
            out.append("?")
            continue
        residue, atom = got
        out.append(atom if residue == last else residue + atom)
        last = residue
    return "-".join(out)


def sparky_not_kept(pl: PeakList) -> list[str]:
    """What a Sparky list leaves out of ``pl``, as words ("3 comments"): Sparky lists hold an
    assignment, the shifts and the height. Labels are written in Sparky's form (``11.HN`` as
    ``11N-H`` for an HSQC); those that are not a residue and an atom are written as ``?``."""
    d = pl.peaks
    out = []

    def count(n: int, what: str, plural: str | None = None) -> None:
        if n:
            out.append(f"{n} {what if n == 1 else plural or what + 's'}")

    count(int(d["fixed"].sum()), "fixed peak")
    count(int((d["comment"] != "").sum()), "comment")
    bad = sum(1 for i in range(pl.ndim) for lab in d[f"label_{i}"]
              if lab and _sparky_atom(lab) is None)  # fmt: skip
    count(bad, "label not of a residue and atom (written as ?)",
          "labels not of a residue and atom (written as ?)")  # fmt: skip
    if any(d[f"{c}_{i}"].notna().any() for i in range(pl.ndim) for c in ("width", "bounds")):
        out.append("linewidths and box sizes")
    if (d["volume"].notna() & (d["volume"] != 0)).any():  # .xpk writes 0 for none
        out.append("volumes")
    numbers = d["peak"].dropna().astype(int).tolist()
    if numbers != list(range(len(d))):
        out.append("peak numbers (Sparky lists number peaks by line, from 0)")
    return out


def write_sparky_peaklist(pl: PeakList, path: str | Path) -> None:
    """Write a peak list with all its dimensions as a Sparky ``.list``: the assignment
    (`sparky_peaklist_assignment`), a shift per dimension in Sparky's order (`_sparky_order`)
    and the height where the list has heights. `sparky_not_kept` says what is left out."""
    order = _sparky_order(pl)
    heights = pl.peaks["intensity"].notna().any()
    head = f"{'Assignment':>17}" + "".join(f"{f'w{k + 1}':>11}" for k in range(pl.ndim))
    if heights:
        head += f"{'Data Height':>15}"
    out = [head, ""]
    for rec in pl.peaks.to_dict("records"):
        assignment = sparky_peaklist_assignment([rec[f"label_{i}"] for i in order])
        line = f"{assignment:>17}" + "".join(f"{rec[f'ppm_{i}']:>11.4f}" for i in order)
        if heights:
            h = rec["intensity"]
            line += f"{(h if pd.notna(h) else 0):>15.6g}"
        out.append(line)
    Path(path).write_text("\n".join(out) + "\n")
    log.info("%s: %d peaks written (Sparky)", path, len(pl.peaks))
