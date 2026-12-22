# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-residue values on structures in PyMOL.

`write_pymol_script` writes a self-contained ``.pml`` script. It matches values to the structure
by residue number (and atom), never by order, so gaps in the structure or the data cannot shift
values onto the wrong residues; it needs no other script (such as ``color_b.py``).

For each value the script

- stores it in the b-factor of one atom: CA for a backbone amide, and the nitrogen of a
  side-chain NH (NE1 of a tryptophan indole, ND2/NE2 of an NH2 group, ...), so it remains
  available to ``spectrum`` or ``color_b``;
- colours the residue's backbone (or the side-chain nitrogen) explicitly, with colours from the
  same `ColorScale` that `nmrawr.plots.plot_colorbar` draws, so the structure matches the
  figures; side-chain nitrogens are shown as spheres;
- colours residues without a value grey;
- checks that every value found its atom, and prints those that did not (residue numbers that
  do not match the structure).

`residue_values` picks one value per residue and atom from a per-label table (CSPs,
temperature coefficients, nearest-peak distances).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, Normalize

from nmrawr import peaks as pk
from nmrawr.nomenclature import bonded_carbon, bonded_x_atom


@dataclass(frozen=True)
class ColorScale:
    """A colour scale: a matplotlib colormap between ``vmin`` and ``vmax``, continuous or in
    ``bins`` equal steps. Values outside the range get the end colours."""

    cmap: str = "Reds"
    vmin: float = 0.0
    vmax: float = 1.0
    bins: int | None = None

    def norm(self) -> Normalize:
        if self.bins:
            cmap = mpl.colormaps[self.cmap]
            return BoundaryNorm(np.linspace(self.vmin, self.vmax, self.bins + 1), cmap.N)
        return Normalize(self.vmin, self.vmax)

    def rgb(self, values: Iterable[float]) -> np.ndarray:
        """RGB rows (0 to 1) for the values."""
        v = np.clip(np.asarray(list(values), dtype=float), self.vmin, self.vmax)
        return np.asarray(mpl.colormaps[self.cmap](self.norm()(v)))[:, :3]


def residue_values(
    table: pd.DataFrame,
    column: str,
    atoms: Iterable[str] | None = ("HN",),
    state: str | None = None,
) -> pd.DataFrame:
    """One value per residue and atom from a per-label table.

    ``table`` has a ``label`` column and the value ``column``: for example the CSPs of one
    peak list (`nmrawr.compare.assigned_csp`), temperature coefficients or nearest-peak
    distances. ``atoms`` chooses which labels to use (by default backbone amides; None for all,
    including side chains) and ``state`` which state (None: the major state). Rows without a
    value are dropped. Returns ``resid``, ``atom``, ``value``, ``resname`` and ``nucleus`` (from
    the table's ``resname`` and ``nucleus_x`` columns when it has them). Raises ValueError if a
    label occurs more than once (select one peak list first).
    """
    parts = [pk.split_label(lab) for lab in table["label"]]
    resname = table["resname"] if "resname" in table else pd.Series([p.resname for p in parts])
    nucleus = table["nucleus_x"] if "nucleus_x" in table else pd.Series([None] * len(table))
    df = pd.DataFrame(
        {
            "label": table["label"].to_numpy(),
            "resid": [p.resid for p in parts],
            "state": [p.state for p in parts],
            "atom": [pk.parse_label(lab)[1] for lab in table["label"]],
            "value": pd.to_numeric(table[column], errors="coerce").to_numpy(),
            "resname": resname.to_numpy(),
            "nucleus": nucleus.to_numpy(),
        }
    )
    df = df[df["resid"].notna() & df["value"].notna()]
    df = df[df["state"].isna()] if state is None else df[df["state"] == state]
    if atoms is not None:
        df = df[df["atom"].isin(set(atoms))]
    dup = df["label"].duplicated(keep=False)
    if dup.any():
        raise ValueError(
            f"labels with more than one value (select one peak list first): "
            f"{sorted(set(df.loc[dup, 'label']))}"
        )
    out = df[["resid", "atom", "value", "resname", "nucleus"]].astype({"resid": int})
    out = out.reset_index(drop=True)
    return out.sort_values(["resid", "atom"], ignore_index=True)


def _resi(r: int) -> str:
    """A residue number for a PyMOL selection; a minus sign is escaped (``resi \\-3``), since an
    unescaped one means a range."""
    return f"\\{int(r)}" if int(r) < 0 else str(int(r))


def _comment(text: str) -> str:
    """A ``.pml`` comment line. PyMOL splits command lines at ``;`` even after ``#`` and runs
    the rest as a command, so semicolons are replaced."""
    return "# " + text.replace(";", ",")


def _colour_prefix(selection: str) -> str:
    """A colour-name prefix of this selection's own.

    PyMOL's ``set_color`` redefines a colour **everywhere it is already used**, so scripts that
    shared colour names would repaint each other's objects: running several in one session left
    every object coloured by the last script's palette. Naming the colours after the selection
    keeps each script's palette to itself. The digest keeps two selections apart when their
    names sanitise to the same text.
    """
    stem = re.sub(r"[^0-9A-Za-z]+", "_", selection).strip("_")[:24].rstrip("_")
    digest = hashlib.sha1(selection.encode()).hexdigest()[:6]
    return f"nmrawr_{stem}_{digest}_c" if stem else f"nmrawr_{digest}_c"


def _target_atom(atom: str, resname: str | None, nucleus: str | None) -> str:
    """The structure atom that carries a value: CA for the backbone amide; the nitrogen of a
    side-chain NH; the carbon of a 13C-bound proton (CA for HA)."""
    if nucleus == "13C":
        return bonded_carbon(atom, resname)
    return "CA" if atom == "HN" else bonded_x_atom(atom)


def write_pymol_script(
    values: pd.DataFrame | Mapping[int, float] | pd.Series,
    path: str | Path,
    selection: str,
    scale: ColorScale | None = None,
    offset: int = 0,
    mapping: Mapping[int, int] | None = None,
    missing_color: str = "grey70",
    side_chain_spheres: bool = True,
    title: str = "",
    nucleus: str | None = None,
    color_prefix: str | None = None,
) -> ColorScale:
    """Write a ``.pml`` script that colours ``selection`` by per-residue values.

    ``values`` is a table from `residue_values` (``resid``, ``atom``, ``value``), or a mapping
    from residue number to a backbone value. ``selection`` is the PyMOL selection to colour (an
    object, or for example ``"1x23 and chain A"``). Structure residue numbers are
    ``mapping[resid]`` where given, else ``resid + offset``. ``scale`` defaults to a white-to-red
    scale over the range of the values. Returns the scale, for `nmrawr.plots.plot_colorbar`.

    Values from a 13C list (``nucleus`` column, or the ``nucleus`` argument for a mapping) go on
    the bonded carbon (`nmrawr.nomenclature.bonded_carbon`; CA for HA, which colours the
    backbone); others on CA (amide) or the side-chain nitrogen.

    The colours this script defines are named after ``selection``, so that several of these
    scripts can run in one PyMOL session (one per sample, say) without repainting each other:
    PyMOL's ``set_color`` changes a colour wherever it is already in use. Pass
    ``color_prefix`` to name them something else; two scripts given the same prefix share
    colours again, so give each its own.

    Raises ValueError if two values would land on one atom (for example both protons of an NH2
    group: choose one with ``residue_values(..., atoms=...)``).
    """
    if isinstance(values, pd.DataFrame):
        v = values.copy()
        for col, default in (("resname", None), ("nucleus", nucleus)):
            if col not in v:
                v[col] = default
        v = v[["resid", "atom", "value", "resname", "nucleus"]]
    else:
        s = pd.Series(values, dtype=float)
        v = pd.DataFrame(
            {"resid": s.index.astype(int), "atom": "HA" if nucleus == "13C" else "HN",
             "value": s.to_numpy(), "resname": None, "nucleus": nucleus}
        )  # fmt: skip
    v = v.dropna(subset=["value"])
    v["resi"] = [
        int(mapping[r]) if mapping and r in mapping else int(r) + offset for r in v["resid"]
    ]
    v["target"] = [
        _target_atom(a, r if isinstance(r, str) else None, n if isinstance(n, str) else None)
        for a, r, n in zip(v["atom"], v["resname"], v["nucleus"], strict=True)
    ]
    clash = v.duplicated(["resi", "target"], keep=False)
    if clash.any():
        rows = v[clash]
        raise ValueError(
            "more than one value for the same structure atom: "
            + ", ".join(f"{r.resid}.{r.atom} -> {r.target}" for r in rows.itertuples())
        )
    if scale is None:
        lo = float(v["value"].min()) if len(v) else 0.0
        hi = float(v["value"].max()) if len(v) else 1.0
        scale = ColorScale("Reds", min(lo, 0.0), hi if hi > min(lo, 0.0) else 1.0)
    rgb = scale.rgb(v["value"]) if len(v) else np.empty((0, 3))

    sel = f"({selection})"
    prefix = color_prefix if color_prefix is not None else _colour_prefix(selection)
    numbering = "residue numbers as in the peak lists"
    if mapping:
        numbering = f"structure residue numbers from a mapping ({len(mapping)} entries)"
    elif offset:
        numbering = f"structure residue number = peak-list number {offset:+d}"
    bins = f" in {scale.bins} steps" if scale.bins else ""
    n_bb = int((v["target"] == "CA").sum())
    header = [
        f"NMRawr: {title}" if title else "NMRawr per-residue values",
        f"selection: {selection}",
        f"{len(v)} values: {n_bb} on CA (backbone), {len(v) - n_bb} on side-chain atoms",
        f"colours: {scale.cmap} from {scale.vmin:g} to {scale.vmax:g}{bins}, "
        f"no value: {missing_color}",
        f"colour names: {prefix}0, {prefix}1, ... (this script's own, so running it beside "
        f"others does not repaint them)",
        numbering,
        "the b-factors of the atoms that carry values are replaced by the values",
    ]
    # PyMOL splits lines at ";" even inside comments, so none may appear in them
    out = [_comment(h) for h in header] + [
        f"color {missing_color}, {sel}",
    ]
    names: dict[tuple, str] = {}
    lines = []
    checks = []
    for row, colour in zip(v.itertuples(), rgb, strict=True):
        key = tuple(np.round(colour, 4))
        if key not in names:
            names[key] = f"{prefix}{len(names)}"
            out.append(f"set_color {names[key]}, [{key[0]:.4f}, {key[1]:.4f}, {key[2]:.4f}]")
        res = f"{sel} and resi {_resi(row.resi)}"
        atom = f"{res} and name {row.target}"
        lines.append(f"alter {atom}, b={float(row.value)!r}")
        if row.target == "CA":
            lines.append(f"color {names[key]}, {res} and name N+CA+C+O")
        else:
            lines.append(f"color {names[key]}, {atom}")
            if side_chain_spheres:
                lines.append(f"show spheres, {atom}")
        checks.append(atom)
    out += lines
    if checks:
        out += [
            "python",
            f"_nmrawr_atoms = {checks!r}",
            "_nmrawr_missing = [s for s in _nmrawr_atoms if cmd.count_atoms(s) == 0]",
            "if _nmrawr_missing:",
            "    print('NMRawr: %d values found no atom in the structure (check numbering):'"
            " % len(_nmrawr_missing))",
            "    for _s in _nmrawr_missing:",
            "        print('  ' + _s)",
            "python end",
        ]
    Path(path).write_text("\n".join(out) + "\n")
    return scale
