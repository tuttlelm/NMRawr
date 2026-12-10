# SPDX-License-Identifier: GPL-3.0-or-later
"""Sites where a target's sequence differs from a source's (deletion junctions, construct ends
the target continues past, mutations), and the looser spread of the residues near them.

Shifts carried from one construct to another (`nmrtools.transfer`, anchors in
`nmrtools.tracking`) hold where a residue's surroundings are the same. Next to a difference
they may not: mini-nAD residues within a few of a deletion sit 0.05-0.4 ppm from their nAD
shifts, nAD's last residues move in cnAD (99 by 0.08, the terminal 100 by 1.2 ppm), where the
rest agree to about 0.01 ppm. Positions are in the target's numbering; a site between two
residues is written with .5 (100.5: after residue 100). Effects through space (folded
proteins) are not covered here; give those residues a factor through ``spread_scale``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping

import pandas as pd

from nmrtools import peaks as pk

log = logging.getLogger(__name__)

Residues = Mapping[int, int] | Callable[[int], int | None]


def _image(mapping: Residues | None, r: int) -> int | None:
    if mapping is None:
        return r
    if callable(mapping):
        return mapping(r)
    return mapping.get(r)


def mapping_sites(mapping: Residues | None, resids: Iterable[int]) -> list[float]:
    """Junctions a residue mapping implies, in the target's numbering: wherever residues
    consecutive in the source are not consecutive in the target (a deletion, an insertion), or
    one of them has no counterpart. ``resids``: the source residues to look over (their range
    is used)."""
    rs = sorted({int(r) for r in resids})
    if mapping is None or not rs:
        return []
    sites = set()
    for r in range(rs[0], rs[-1]):
        a, b = _image(mapping, r), _image(mapping, r + 1)
        if a is not None and (b is None or b != a + 1):
            sites.add(a + 0.5)
        if b is not None and (a is None or a != b - 1):
            sites.add(b - 0.5)
    return sorted(sites)


def site_factors(
    resids: Iterable[int], sites: Iterable[float], width: float = 4, factor: float = 4.0
) -> dict[int, float]:
    """Spread factor per residue (target numbering): ``factor`` within ``width`` residues of a
    site (a site at residue 83 covers 79-87; one at 100.5 covers 97-104), else 1."""
    sites = list(sites)
    out = {}
    for r in resids:
        near = any(abs(int(r) - s) <= width for s in sites)
        out[int(r)] = factor if near else 1.0
    return out


def map_residues(table: pd.DataFrame, mapping: Residues | None) -> pd.DataFrame:
    """The labelled rows of ``table`` renumbered into the target's numbering; residues the
    mapping leaves out (or maps to None) have no counterpart in the target (deleted, or a gap of
    the alignment) and are dropped, unlike `peaks.renumber`, which keeps them."""
    if mapping is None:
        return table
    has = table["resid"].map(lambda r: pd.notna(r) and _image(mapping, int(r)) is not None)
    if (~has).any():
        log.info("%d labelled rows have no counterpart in the mapping", int((~has).sum()))
    kept = table[has.to_numpy(bool)]
    return pk.renumber(kept, mapping=lambda r: int(_image(mapping, int(r))))
