# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-residue values for structure figures in PyMOL.

`write_pymol_script` writes a ``.pml`` script that sets the b-factors of chosen atoms residue
by residue (by residue number, so gaps in the structure or in the data cannot shift values onto
the wrong residue) and colours them with PyMOL's built-in ``spectrum``. `write_pymol_values` writes
the older format of the notebooks: one value per line for a range of residues, missing ones as
-10.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

MISSING = -10.0


def _as_series(values: Mapping[int, float] | pd.Series) -> pd.Series:
    s = pd.Series(values, dtype=float)
    s.index = s.index.astype(int)
    return s


def _resi(r: int) -> str:
    """A residue number for a PyMOL selection; a minus sign is escaped (``resi \\-3``), since an
    unescaped one means a range."""
    return f"\\{int(r)}" if int(r) < 0 else str(int(r))


def write_pymol_values(
    values: Mapping[int, float] | pd.Series,
    path: str | Path,
    residues: Iterable[int] | None = None,
    missing: float = MISSING,
) -> None:
    """Write one value per line for each residue in ``residues`` (default: lowest to highest
    residue with a value), using ``missing`` for residues without a value."""
    s = _as_series(values)
    if residues is None:
        residues = range(int(s.index.min()), int(s.index.max()) + 1) if len(s) else []
    lines = []
    for r in residues:
        v = s.get(r, np.nan)
        lines.append(str(missing if pd.isna(v) else float(v)))
    Path(path).write_text("\n".join(lines) + "\n")


def write_pymol_script(
    values: Mapping[int, float] | pd.Series,
    path: str | Path,
    selection: str,
    atoms: str = "name CA",
    palette: str = "white_red",
    minimum: float | None = None,
    maximum: float | None = None,
    missing_color: str = "grey70",
) -> None:
    """Write a ``.pml`` script that maps per-residue values onto ``selection``.

    The script sets ``b`` to the value on the ``atoms`` of each residue with a value, colours
    those atoms with ``spectrum b, palette`` between ``minimum`` and ``maximum`` (by default the
    value range) and colours residues without a value ``missing_color``.
    """
    s = _as_series(values).dropna()
    if minimum is None:
        minimum = float(s.min()) if len(s) else 0.0
    if maximum is None:
        maximum = float(s.max()) if len(s) else 1.0
    sel = f"({selection}) and {atoms}"
    out = [
        "# per-residue values written by nmrtools",
        f"alter {sel}, b={MISSING}",
    ]
    out += [f"alter ({sel}) and resi {_resi(r)}, b={float(v)!r}" for r, v in s.items()]
    out += [
        f"color {missing_color}, {selection}",
        f"spectrum b, {palette}, ({sel}) and b > {MISSING + 0.5}, "
        f"minimum={minimum}, maximum={maximum}",
        "rebuild",
    ]
    Path(path).write_text("\n".join(out) + "\n")
