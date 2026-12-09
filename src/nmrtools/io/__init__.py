# SPDX-License-Identifier: GPL-3.0-or-later
"""Peak-list reading and writing.

Phase 0: NMRViewJ ``.xpk`` (`xpk`) and Sparky ``.list`` (`sparky`). Phase 1 adds spectra
(NMRPipe first, then NMRViewJ ``.nv``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from nmrtools import peaks as pk
from nmrtools.checks import report_duplicate_labels
from nmrtools.io.sparky import read_sparky, write_sparky
from nmrtools.io.xpk import XpkFile, XpkHeader, read_xpk, read_xpk_file, write_xpk

__all__ = [
    "XpkFile",
    "XpkHeader",
    "load_peaklists",
    "read_peaklist",
    "read_sparky",
    "read_xpk",
    "read_xpk_file",
    "write_sparky",
    "write_xpk",
]


def read_peaklist(path: str | Path, sample: str | None = None) -> pd.DataFrame:
    """Read one peak list, choosing the reader by suffix (``.xpk`` or ``.list``)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".xpk":
        return read_xpk(path, sample)
    if suffix == ".list":
        return read_sparky(path, sample)
    raise ValueError(f"{path}: unknown peak-list type {suffix!r} (expected .xpk or .list)")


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
