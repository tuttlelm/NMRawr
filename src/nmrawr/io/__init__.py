# SPDX-License-Identifier: GPL-3.0-or-later
"""Peak-list reading and writing.

Peak lists: NMRViewJ ``.xpk`` (`xpk`), Sparky ``.list`` (`sparky`), and NMR-STAR v2.1 and v3,
BMRB entries and NEF (`star`, assigned shifts as HSQC-type peak tables). `read_peaklists_nd`
keeps every dimension of a list (`nmrawr.peaklists.PeakList`), for showing lists over 3D
spectra. NEF is also NMRawr's own list format (`nef`: `read_nef_peaklists`,
`write_nef_peaklist`), holding what nmrawr adds to a list.

Spectra (`spectra`): NMRViewJ ``.nv`` with its ``.par`` (`nmrview`), NMRPipe and Sparky
``.ucsf`` (through nmrglue).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from nmrawr import peaks as pk
from nmrawr._deprecation import renamed_kwargs
from nmrawr.checks import report_duplicate_labels
from nmrawr.io.nef import NefSource, read_nef_peaklists, write_nef_peaklist
from nmrawr.io.nmrview import read_nv
from nmrawr.io.sparky import (
    read_sparky,
    read_sparky_peaklist,
    sparky_not_kept,
    write_sparky,
    write_sparky_peaklist,
)
from nmrawr.io.spectra import read_pipe, read_spectrum, read_spectrum_axes, read_ucsf
from nmrawr.io.star import StarData, hsqc_from_shifts, read_bmrb, read_nef, read_nmrstar
from nmrawr.io.xpk import (
    XpkFile,
    XpkHeader,
    read_xpk,
    read_xpk_file,
    read_xpk_peaklist,
    write_xpk,
    write_xpk_peaklist,
)
from nmrawr.peaklists import PeakList

__all__ = [
    "NefSource",
    "StarData",
    "XpkFile",
    "XpkHeader",
    "hsqc_from_shifts",
    "read_bmrb",
    "read_nef",
    "read_nef_peaklists",
    "read_nmrstar",
    "read_nv",
    "read_pipe",
    "read_spectrum",
    "read_spectrum_axes",
    "read_ucsf",
    "load_peaklists",
    "read_peaklist",
    "read_peaklists_nd",
    "read_sparky",
    "read_sparky_peaklist",
    "read_xpk",
    "read_xpk_file",
    "read_xpk_peaklist",
    "write_nef_peaklist",
    "sparky_not_kept",
    "write_sparky",
    "write_sparky_peaklist",
    "write_xpk",
    "write_xpk_peaklist",
]


@renamed_kwargs(sample="peaklist")
def read_peaklist(path: str | Path, peaklist: str | None = None) -> pd.DataFrame:
    """Read one peak list, choosing the reader by suffix: ``.xpk``, ``.list``, ``.str`` (NMR-STAR
    v3) or ``.nef``. A STAR or NEF file can hold several lists; ``peaklist`` then names them all
    as a prefix (see `read_nmrstar`, `read_nef`), and their sequences are not returned."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".xpk":
        return read_xpk(path, peaklist)
    if suffix == ".list":
        return read_sparky(path, peaklist)
    if suffix == ".str":
        return read_nmrstar(path, peaklist).table
    if suffix == ".nef":
        return read_nef(path, peaklist).table
    raise ValueError(
        f"{path}: unknown peak-list type {suffix!r} (expected .xpk, .list, .str or .nef)"
    )


def read_peaklists_nd(path: str | Path, peaklist: str | None = None) -> list[PeakList]:
    """Read the peak lists of a file with every dimension kept (`nmrawr.peaklists.PeakList`),
    choosing the reader by suffix as `read_peaklist` does. ``.xpk`` and Sparky ``.list`` files
    hold one list, kept with all its dimensions, as are the peak lists of a NEF file
    (`read_nef_peaklists`; its shift lists come as expected peaks, as from `read_nef`, before
    them). NMR-STAR files can hold several; their lists are read as peak
    tables, so two dimensions each for now (1H and the heteronucleus)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".xpk":
        return [read_xpk_peaklist(path, peaklist)]
    if suffix == ".list":
        return [read_sparky_peaklist(path, peaklist)]
    if suffix == ".nef":
        # the peak lists whole, and the shift lists as expected peaks (two dimensions)
        prefix = peaklist or path.stem
        shifts = read_nef(path, peaklist).table
        shifts = shifts[shifts["peaklist"].astype(str).str.startswith(f"{prefix}_shifts_")]
        return [*(PeakList.from_table(rows, str(name), str(path))
                  for name, rows in shifts.groupby("peaklist", sort=False)),
                *read_nef_peaklists(path, peaklist)]  # fmt: skip
    table = read_peaklist(path, peaklist)
    return [PeakList.from_table(rows, str(name), str(path))
            for name, rows in table.groupby("peaklist", sort=False)]  # fmt: skip


@renamed_kwargs(samples="peaklists")
def load_peaklists(
    paths: Iterable[str | Path],
    peaklists: Sequence[str] | None = None,
    nomenclature: str | None = None,
) -> pd.DataFrame:
    """Read several peak lists into one peak table.

    ``peaklists`` gives the peak list names in the order of ``paths``; by default each file's
    name without its suffix is used. The names must be unique. ``nomenclature`` names the atom
    naming system of the labels (`nmrawr.nomenclature.SYSTEMS`); by default BMRB names and
    unambiguous aliases are recognised. Labels used by more than one peak in a list are logged
    with their probable cause (`nmrawr.checks.check_duplicate_labels`).
    """
    paths = [Path(p) for p in paths]
    if peaklists is not None and len(peaklists) != len(paths):
        raise ValueError(f"{len(peaklists)} peak list names for {len(paths)} files")
    names = list(peaklists) if peaklists is not None else [p.stem for p in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"peak list names are not unique: {names}")
    table = pk.concat(read_peaklist(p, s) for p, s in zip(paths, names, strict=True))
    if nomenclature is not None:
        table = pk.renormalize(table, nomenclature)
    report_duplicate_labels(table)
    return table
