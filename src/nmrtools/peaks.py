# SPDX-License-Identifier: GPL-3.0-or-later
"""The peak table shared by every nmrtools module, residue-label parsing and renumbering.

A peak table is a pandas DataFrame with one row per peak, in the order of the source list:

============  ========  =============================================================
column        dtype     meaning
============  ========  =============================================================
sample        str       name of the peak list (by default the file name without suffix)
peak          Int64     peak number in the source list
label         str/NA    normalised assignment, ``"<resid>.<atom>"`` such as ``"88.HN"``
resid         Int64     residue number (NA when unassigned); may be 0 or negative
resname       str/NA    one-letter residue type, from the label (``W103``) or a sequence
atom          str/NA    normalised proton atom name (`nmrtools.nomenclature`)
ppm_h         float     proton shift
ppm_x         float     heteronucleus shift (15N or 13C)
label_h_raw   str       proton-dimension label as written in the source (renumbered by
                        `renumber`)
label_x_raw   str       heteronucleus-dimension label as written in the source (likewise)
width_h       float     proton linewidth as written in the source (NaN if absent)
width_x       float     heteronucleus linewidth as written in the source (NaN if absent)
volume        float     peak volume (NaN if absent)
intensity     float     peak height (NaN if absent)
status        Int64     NMRViewJ ``stat`` field (NA if absent)
comment       str       comment field ("" if absent)
============  ========  =============================================================

Peaks are matched between lists by ``label``, which comes from the proton-dimension label only.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from nmrtools.nomenclature import bonded_x_atom, normalize_atom, residue_code

__all__ = [
    "COLUMNS",
    "bonded_x_atom",
    "concat",
    "coordinates",
    "format_label",
    "label_shifts",
    "make_table",
    "parse_label",
    "renormalize",
    "renumber",
    "sample_rows",
    "samples",
    "split_label",
]

log = logging.getLogger(__name__)

COLUMNS: tuple[str, ...] = (
    "sample",
    "peak",
    "label",
    "resid",
    "resname",
    "atom",
    "ppm_h",
    "ppm_x",
    "label_h_raw",
    "label_x_raw",
    "width_h",
    "width_x",
    "volume",
    "intensity",
    "status",
    "comment",
)

_DTYPES: dict[str, str] = {
    "sample": "object",
    "peak": "Int64",
    "label": "object",
    "resid": "Int64",
    "resname": "object",
    "atom": "object",
    "ppm_h": "float64",
    "ppm_x": "float64",
    "label_h_raw": "object",
    "label_x_raw": "object",
    "width_h": "float64",
    "width_x": "float64",
    "volume": "float64",
    "intensity": "float64",
    "status": "Int64",
    "comment": "object",
}

# the residue part of a label: anything (residue name, stray characters), the number with an
# optional minus sign directly before it, then anything
_RESIDUE = re.compile(r"^(?P<pre>.*?)(?P<num>-?\d+)(?P<post>.*)$")


def split_label(text: object) -> tuple[str | None, int | None, str | None]:
    """Split an assignment label into residue type, residue number and atom name as written.

    The residue number is the first run of digits before the first ``.``, negative when a minus
    sign comes directly before it (``-3.hn``, ``M-1.HN``). Letters before the number are read as
    a one- or three-letter residue name (``W103``, ``Trp103``); other characters are ignored
    (``\\`140.hn`` is residue 140). Returns ``(None, None, None)`` for an empty or unassigned
    label (``""``, ``"?"``, ``".hn"``, ``"?-?"``).
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None, None, None
    s = str(text).strip().strip("{}").strip()
    if not s or s.startswith("?"):
        return None, None, None
    resi, _, atom = s.partition(".")
    m = _RESIDUE.match(resi.strip())
    if m is None:
        return None, None, None
    resname = residue_code(re.sub(r"[^A-Za-z]", "", m.group("pre")))
    atom = atom.strip() or m.group("post").strip()
    return resname, int(m.group("num")), atom


def parse_label(
    text: object, resname: str | None = None, nomenclature: str | None = None
) -> tuple[int | None, str | None]:
    """Residue number and normalised atom name of a label (see `split_label` and
    `nmrtools.nomenclature.normalize_atom`). ``resname`` overrides a residue type in the label.
    A label without an atom part is the backbone amide."""
    label_res, resid, atom = split_label(text)
    if resid is None:
        return None, None
    return resid, normalize_atom(atom, resname or label_res, nomenclature)


def format_label(resid: int, atom: str) -> str:
    """The normalised label for a residue number and atom name, such as ``"88.HN"``."""
    return f"{int(resid)}.{atom}"


def _derive_labels(df: pd.DataFrame, nomenclature: str | None) -> pd.DataFrame:
    """Fill ``resid``, ``resname``, ``atom`` and ``label`` from ``label_h_raw`` (and an existing
    ``resname`` column, which takes precedence over a residue name in the label)."""
    raw = df["label_h_raw"] if "label_h_raw" in df.columns else pd.Series([""] * len(df))
    given = df["resname"] if "resname" in df.columns else pd.Series([None] * len(df))
    resids, resnames, atoms = [], [], []
    for text, res in zip(raw, given, strict=True):
        label_res, resid, atom = split_label(text)
        res = residue_code(res) if isinstance(res, str) else label_res
        resids.append(resid)
        resnames.append(res if resid is not None else None)
        atoms.append(normalize_atom(atom, res, nomenclature) if resid is not None else None)
    n_bare_e = sum(a == "E" for a in atoms)
    if n_bare_e:
        log.warning(
            "%d labels with atom 'E' and no residue type: Trp indole or Arg NE-H? Kept as 'E'; "
            "give a sequence to resolve them",
            n_bare_e,
        )
    df["resid"] = resids
    df["resname"] = resnames
    df["atom"] = atoms
    df["label"] = [
        format_label(r, a) if r is not None else None for r, a in zip(resids, atoms, strict=True)
    ]
    return df


def make_table(
    records: Iterable[dict] | pd.DataFrame, nomenclature: str | None = None
) -> pd.DataFrame:
    """Build a peak table from row dictionaries (or a DataFrame), filling absent columns.

    ``label``, ``resid``, ``resname`` and ``atom`` are derived from ``label_h_raw`` when ``label``
    is absent; ``nomenclature`` names the atom-naming system of the labels (see
    `nmrtools.nomenclature`).
    """
    df = pd.DataFrame(records).copy()
    if "label" not in df.columns:
        df = _derive_labels(df, nomenclature)
    for col in COLUMNS:
        if col not in df.columns:
            if col in ("label_h_raw", "label_x_raw", "comment"):
                df[col] = ""
            elif _DTYPES[col] == "object":
                df[col] = None
            else:
                df[col] = np.nan
    df = df[list(COLUMNS) + [c for c in df.columns if c not in COLUMNS]]
    for col, dtype in _DTYPES.items():
        if dtype == "object":
            df[col] = df[col].astype(object).where(df[col].notna(), None)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(dtype)
    return df.reset_index(drop=True)


def renormalize(
    table: pd.DataFrame,
    nomenclature: str | None = None,
    samples: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Recompute ``atom`` and ``label`` from the raw labels, the current residue numbers and the
    current ``resname`` column (after `renumber` or `nmrtools.sequence.apply_sequence`), in all
    samples or only in ``samples``."""
    out = table.copy()
    rows = out["resid"].notna()
    if samples is not None:
        rows &= out["sample"].isin(set(samples))
    for i in out.index[rows]:
        atom = normalize_atom(
            split_label(out.at[i, "label_h_raw"])[2], out.at[i, "resname"], nomenclature
        )
        out.at[i, "atom"] = atom
        out.at[i, "label"] = format_label(out.at[i, "resid"], atom)
    return make_table(out)


def _replace_number(text: object, new: int) -> object:
    """A raw label with its residue number replaced (the rest kept as written)."""
    if not isinstance(text, str) or not text:
        return text
    resi, dot, atom = text.partition(".")
    m = _RESIDUE.match(resi)
    if m is None:
        return text
    return f"{m.group('pre')}{new}{m.group('post')}{dot}{atom}"


def renumber(
    table: pd.DataFrame,
    offset: int = 0,
    mapping: Mapping[int, int] | Callable[[int], int] | None = None,
    samples: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Renumber residues, in all samples or only in ``samples``.

    Each residue number ``r`` becomes ``mapping[r]`` when ``mapping`` (a dict or a function)
    gives one, else ``r + offset``. Results may be 0 or negative. The labels and the raw labels
    are renumbered, so written lists use the new numbers; residue types are kept (a residue is
    the same amino acid under its new number).
    """
    out = table.copy()
    rows = out["resid"].notna()
    if samples is not None:
        rows &= out["sample"].isin(set(samples))

    def _new(r: int) -> int:
        if callable(mapping):
            return int(mapping(r))
        if mapping is not None and r in mapping:
            return int(mapping[r])
        return r + offset

    new = {i: _new(int(out.at[i, "resid"])) for i in out.index[rows]}
    for i, r in new.items():
        out.at[i, "resid"] = r
        out.at[i, "label"] = format_label(r, out.at[i, "atom"])
        out.at[i, "label_h_raw"] = _replace_number(out.at[i, "label_h_raw"], r)
        if split_label(out.at[i, "label_x_raw"])[1] is not None:
            out.at[i, "label_x_raw"] = _replace_number(out.at[i, "label_x_raw"], r)
    log.info("renumbered %d labelled peaks", len(new))
    return make_table(out)


def concat(tables: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Join peak tables (one per list) into one table."""
    tables = list(tables)
    if not tables:
        return make_table([])
    return make_table(pd.concat(tables, ignore_index=True))


def samples(table: pd.DataFrame) -> list[str]:
    """Sample names in order of first appearance."""
    return list(dict.fromkeys(table["sample"]))


def sample_rows(table: pd.DataFrame, sample: str) -> pd.DataFrame:
    """The rows of one sample, raising KeyError for an unknown sample."""
    rows = table[table["sample"] == sample]
    if rows.empty:
        raise KeyError(f"no peaks for sample {sample!r}; samples are {samples(table)}")
    return rows


def label_shifts(table: pd.DataFrame, sample: str) -> pd.DataFrame:
    """Shifts of the labelled peaks of one sample, indexed by label.

    When a label occurs more than once, the last peak is used (as the notebooks did) and a
    warning is logged.
    """
    rows = sample_rows(table, sample)
    rows = rows[rows["label"].notna()]
    dup = rows["label"].duplicated(keep="last")
    if dup.any():
        log.warning(
            "sample %s: labels used by more than one peak (the last is used): %s",
            sample,
            sorted(set(rows.loc[rows["label"].duplicated(keep=False), "label"])),
        )
    rows = rows[~dup]
    return rows.set_index("label")[["peak", "resid", "ppm_h", "ppm_x"]]


def coordinates(
    table: pd.DataFrame, sample: str, scale_x: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    """Scaled shift coordinates ``[ppm_h, ppm_x / scale_x]`` of every peak of one sample.

    Returns the coordinates (n, 2) and the matching peak numbers. Peaks with a missing shift
    are left out, with a warning.
    """
    rows = sample_rows(table, sample)
    ok = rows["ppm_h"].notna() & rows["ppm_x"].notna()
    if not ok.all():
        log.warning("sample %s: %d peaks without shifts left out", sample, int((~ok).sum()))
        rows = rows[ok]
    xy = np.column_stack([rows["ppm_h"].to_numpy(float), rows["ppm_x"].to_numpy(float) / scale_x])
    return xy, rows["peak"].to_numpy()
