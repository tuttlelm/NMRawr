# SPDX-License-Identifier: GPL-3.0-or-later
"""Peak-list reading and writing.

Peak lists: NMRViewJ ``.xpk`` (`xpk`), Sparky ``.list`` (`sparky`), and NMR-STAR v2.1 and v3,
BMRB entries and NEF (`star`, assigned shifts as HSQC-type peak tables).

Spectra (`spectra`): NMRViewJ ``.nv`` with its ``.par`` (`nmrview`), NMRPipe and Sparky
``.ucsf`` (through nmrglue).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from nmrtools import peaks as pk
from nmrtools.checks import report_duplicate_labels
from nmrtools.io.nmrview import read_nv
from nmrtools.io.sparky import read_sparky, write_sparky
from nmrtools.io.spectra import read_pipe, read_spectrum, read_ucsf
from nmrtools.io.star import StarData, hsqc_from_shifts, read_bmrb, read_nef, read_nmrstar
from nmrtools.io.xpk import XpkFile, XpkHeader, read_xpk, read_xpk_file, write_xpk

__all__ = [
    "StarData",
    "XpkFile",
    "XpkHeader",
    "hsqc_from_shifts",
    "read_bmrb",
    "read_nef",
    "read_nmrstar",
    "read_nv",
    "read_pipe",
    "read_spectrum",
    "read_ucsf",
    "load_peaklists",
    "read_peaklist",
    "read_sparky",
    "read_xpk",
    "read_xpk_file",
    "write_sparky",
    "write_xpk",
]


def read_peaklist(path: str | Path, sample: str | None = None) -> pd.DataFrame:
    """Read one peak list, choosing the reader by suffix: ``.xpk``, ``.list``, ``.str`` (NMR-STAR
    v3) or ``.nef``. A STAR or NEF file can hold several lists; ``sample`` then names them all
    as a prefix (see `read_nmrstar`, `read_nef`), and their sequences are not returned."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".xpk":
        return read_xpk(path, sample)
    if suffix == ".list":
        return read_sparky(path, sample)
    if suffix == ".str":
        return read_nmrstar(path, sample).table
    if suffix == ".nef":
        return read_nef(path, sample).table
    raise ValueError(
        f"{path}: unknown peak-list type {suffix!r} (expected .xpk, .list, .str or .nef)"
    )


def load_peaklists(
    paths: Iterable[str | Path],
    samples: Sequence[str] | None = None,
    nomenclature: str | None = None,
) -> pd.DataFrame:
    """Read several peak lists into one peak table.

    ``samples`` gives the sample names in the order of ``paths``; by default each file's name
    without its suffix is used. Sample names must be unique. ``nomenclature`` names the atom
    naming system of the labels (`nmrtools.nomenclature.SYSTEMS`); by default BMRB names and
    unambiguous aliases are recognised. Labels used by more than one peak in a list are logged
    with their probable cause (`nmrtools.checks.check_duplicate_labels`).
    """
    paths = [Path(p) for p in paths]
    if samples is not None and len(samples) != len(paths):
        raise ValueError(f"{len(samples)} sample names for {len(paths)} files")
    names = list(samples) if samples is not None else [p.stem for p in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"sample names are not unique: {names}")
    table = pk.concat(read_peaklist(p, s) for p, s in zip(paths, names, strict=True))
    if nomenclature is not None:
        table = pk.renormalize(table, nomenclature)
    report_duplicate_labels(table)
    return table
