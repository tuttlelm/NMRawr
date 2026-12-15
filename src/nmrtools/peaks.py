# SPDX-License-Identifier: GPL-3.0-or-later
"""The peak table shared by every nmrtools module, residue-label parsing and renumbering.

A peak table is a pandas DataFrame with one row per peak, in the order of the source list:

============  ========  =============================================================
column        dtype     meaning
============  ========  =============================================================
peaklist      str       name of the peak list (by default the file name without suffix)
peak          Int64     peak number in the source list
label         str/NA    normalised assignment, ``"<resid><state>.<atom>"`` such as ``"88.HN"``
                        or ``"280b.HN"``
resid         Int64     residue number (NA when unassigned); may be 0 or negative
state         str/NA    minor-state letter after the residue number (``b`` in ``280b.hn``);
                        NA for the major state (no letter, or ``a``)
resname       str/NA    one-letter residue type, from the label (``W103``) or a sequence
atom          str/NA    normalised proton atom name (`nmrtools.nomenclature`)
ppm_h         float     proton shift
ppm_x         float     heteronucleus shift (15N or 13C): the true shift when ``fold_x`` is set
                        or the peak is assigned, else the position seen in the spectrum
nucleus_x     str/NA    the heteronucleus, ``"15N"`` or ``"13C"`` (NA if the source does not say)
sw_x          float     heteronucleus spectral width in ppm, the folding period (NaN if unknown)
top_x         float     upper edge of the heteronucleus window in ppm (NaN if unknown)
fold_x        Int64     folds: the peak appears at ``ppm_x - fold_x * sw_x``; NA if not known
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

Folding (`nmrtools.folding`): lists that carry assignments give true shifts; lists of bare
positions (picked peaks) give positions as seen, which may be folded. A fold is never guessed: it
is set by hand, from a full-width spectrum or from assignments.

Peaks are matched between lists by ``label``, which comes from the proton-dimension label only.

The column ``peaklist`` was called ``sample`` before Dec 2026. A table with ``sample`` and no
``peaklist`` is still accepted: the column is renamed, with a deprecation warning
(`peaklist_column`). So are the former names of the functions and arguments named after it
(``samples``, ``sample_rows``, ``sample_nucleus``; ``sample=``, ``samples=``).

Combined shifts weight the heteronucleus as ``d_x / scale``; `resolve_scale` picks the divisor
from the lists' heteronucleus (`DEFAULT_SCALES`: 15N 5, 13C 1, that is unscaled) unless one is
given, as a number or per nucleus (``{"15N": 6.5}``; values differ between groups and between
folded and disordered proteins). Lists with different heteronuclei are not compared.
A minor state matches only the same state in other lists (``280b`` with ``280b``); it shares
the residue number and type of the major state. Insertion codes (``52A`` in antibody numbering)
are not supported: a letter after the residue number is always read as a state.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from nmrtools._deprecation import deprecated_alias, renamed_kwargs, warn_deprecated
from nmrtools.nomenclature import bonded_x_atom, normalize_atom, residue_code

__all__ = [
    "COLUMNS",
    "DEFAULT_SCALES",
    "normalize_nucleus",
    "resolve_scale",
    "peaklist_nucleus",
    "bonded_x_atom",
    "concat",
    "coordinates",
    "format_label",
    "LabelParts",
    "DUPLICATE_POLICIES",
    "DuplicateLabelError",
    "duplicated_labels",
    "label_shifts",
    "make_table",
    "parse_label",
    "peaklist_column",
    "peaklist_rows",
    "peaklists",
    "renormalize",
    "renumber",
    "split_label",
]

log = logging.getLogger(__name__)

COLUMNS: tuple[str, ...] = (
    "peaklist",
    "peak",
    "label",
    "resid",
    "state",
    "resname",
    "atom",
    "ppm_h",
    "ppm_x",
    "nucleus_x",
    "sw_x",
    "top_x",
    "fold_x",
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
    "peaklist": "object",
    "peak": "Int64",
    "label": "object",
    "resid": "Int64",
    "state": "object",
    "resname": "object",
    "atom": "object",
    "ppm_h": "float64",
    "ppm_x": "float64",
    "nucleus_x": "object",
    "sw_x": "float64",
    "top_x": "float64",
    "fold_x": "Int64",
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


class LabelParts(NamedTuple):
    """The parts of an assignment label as written (atom not yet normalised)."""

    resname: str | None
    resid: int | None
    state: str | None
    atom: str | None


_EMPTY = LabelParts(None, None, None, None)


def _state(letter: str) -> str | None:
    """Normalised state letter: lower case, with ``a`` (the major state) and "" as None."""
    s = letter.lower()
    return None if s in ("", "a") else s


def split_label(text: object) -> LabelParts:
    """Split an assignment label into residue type, residue number, state and atom as written.

    The residue number is the first run of digits before the first ``.``, negative when a minus
    sign comes directly before it (``-3.hn``, ``M-1.HN``). Letters before the number are read as
    a one- or three-letter residue name (``W103``, ``Trp103``); other characters are ignored
    (``\\`140.hn`` is residue 140). A single letter right after the number, before the ``.``, is
    a state (``280b.hn``: state ``b``; ``a`` is the major state). In a label without a ``.``,
    what follows the number is the atom (``12N``). Returns all None for an empty or unassigned
    label (``""``, ``"?"``, ``".hn"``, ``"?-?"``).
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return _EMPTY
    s = str(text).strip().strip("{}").strip()
    if not s or s.startswith("?"):
        return _EMPTY
    resi, dot, atom = s.partition(".")
    m = _RESIDUE.match(resi.strip())
    if m is None:
        return _EMPTY
    resname = residue_code(re.sub(r"[^A-Za-z]", "", m.group("pre")))
    post = m.group("post").strip()
    state = None
    if dot:
        if len(post) == 1 and post.isalpha():
            state = _state(post)
        atom = atom.strip()
    else:
        atom = post
    return LabelParts(resname, int(m.group("num")), state, atom)


def parse_label(
    text: object, resname: str | None = None, nomenclature: str | None = None
) -> tuple[int | None, str | None]:
    """Residue number and normalised atom name of a label (see `split_label` and
    `nmrtools.nomenclature.normalize_atom`). ``resname`` overrides a residue type in the label.
    A label without an atom part is the backbone amide."""
    parts = split_label(text)
    if parts.resid is None:
        return None, None
    return parts.resid, normalize_atom(parts.atom, resname or parts.resname, nomenclature)


def format_label(resid: int, atom: str, state: str | None = None) -> str:
    """The normalised label, such as ``"88.HN"`` or, for state ``b``, ``"280b.HN"``."""
    return f"{int(resid)}{state if isinstance(state, str) else ''}.{atom}"


def _derive_labels(df: pd.DataFrame, nomenclature: str | None) -> pd.DataFrame:
    """Fill ``resid``, ``state``, ``resname``, ``atom`` and ``label`` from ``label_h_raw`` (and an
    existing ``resname`` column, which takes precedence over a residue name in the label)."""
    raw = df["label_h_raw"] if "label_h_raw" in df.columns else pd.Series([""] * len(df))
    given = df["resname"] if "resname" in df.columns else pd.Series([None] * len(df))
    resids, states, resnames, atoms = [], [], [], []
    for text, res in zip(raw, given, strict=True):
        parts = split_label(text)
        res = residue_code(res) if isinstance(res, str) else parts.resname
        assigned = parts.resid is not None
        resids.append(parts.resid)
        states.append(parts.state)
        resnames.append(res if assigned else None)
        atoms.append(normalize_atom(parts.atom, res, nomenclature) if assigned else None)
    n_bare_e = sum(a == "E" for a in atoms)
    if n_bare_e:
        log.warning(
            "%d labels with atom 'E' and no residue type: Trp indole or Arg NE-H? Kept as 'E'; "
            "give a sequence to resolve them",
            n_bare_e,
        )
    df["resid"] = resids
    df["state"] = states
    df["resname"] = resnames
    df["atom"] = atoms
    df["label"] = [
        format_label(r, a, st) if r is not None else None
        for r, a, st in zip(resids, atoms, states, strict=True)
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
    df = peaklist_column(pd.DataFrame(records)).copy()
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


@renamed_kwargs(samples="peaklists")
def renormalize(
    table: pd.DataFrame,
    nomenclature: str | None = None,
    peaklists: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Recompute ``atom`` and ``label`` from the raw labels, the current residue numbers and the
    current ``resname`` column (after `renumber` or `nmrtools.sequence.apply_sequence`), in all
    peak lists or only in ``peaklists``."""
    out = peaklist_column(table).copy()
    rows = out["resid"].notna()
    if peaklists is not None:
        rows &= out["peaklist"].isin(set(peaklists))
    for i in out.index[rows]:
        atom = normalize_atom(
            split_label(out.at[i, "label_h_raw"]).atom, out.at[i, "resname"], nomenclature
        )
        out.at[i, "atom"] = atom
        out.at[i, "label"] = format_label(out.at[i, "resid"], atom, out.at[i, "state"])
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


@renamed_kwargs(samples="peaklists")
def renumber(
    table: pd.DataFrame,
    offset: int = 0,
    mapping: Mapping[int, int] | Callable[[int], int] | None = None,
    peaklists: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Renumber residues, in all peak lists or only in ``peaklists``.

    Each residue number ``r`` becomes ``mapping[r]`` when ``mapping`` (a dict or a function)
    gives one, else ``r + offset``. Results may be 0 or negative. The labels and the raw labels
    are renumbered, so written lists use the new numbers; residue types are kept (a residue is
    the same amino acid under its new number).
    """
    out = peaklist_column(table).copy()
    rows = out["resid"].notna()
    if peaklists is not None:
        rows &= out["peaklist"].isin(set(peaklists))

    def _new(r: int) -> int:
        if callable(mapping):
            return int(mapping(r))
        if mapping is not None and r in mapping:
            return int(mapping[r])
        return r + offset

    new = {i: _new(int(out.at[i, "resid"])) for i in out.index[rows]}
    for i, r in new.items():
        out.at[i, "resid"] = r
        out.at[i, "label"] = format_label(r, out.at[i, "atom"], out.at[i, "state"])
        out.at[i, "label_h_raw"] = _replace_number(out.at[i, "label_h_raw"], r)
        if split_label(out.at[i, "label_x_raw"]).resid is not None:
            out.at[i, "label_x_raw"] = _replace_number(out.at[i, "label_x_raw"], r)
    log.info("renumbered %d labelled peaks", len(new))
    return make_table(out)


def concat(tables: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Join peak tables (one per list) into one table."""
    tables = list(tables)
    if not tables:
        return make_table([])
    return make_table(pd.concat(tables, ignore_index=True))


def peaklist_column(table: pd.DataFrame, what: str = "peak table") -> pd.DataFrame:
    """``table`` with its peak list names in the column ``peaklist``.

    A table with the former column ``sample`` and no ``peaklist`` gets it renamed, with a
    deprecation warning; the table is returned as it is otherwise. A table with both keeps
    ``sample`` as an extra column (the sample, not the list), with a warning, since scripts
    written before the rename set ``sample`` to name the list. ``what`` names the table in the
    warning.
    """
    if "sample" not in table.columns:
        return table
    if "peaklist" in table.columns:
        warn_deprecated(
            f"the {what} has columns 'peaklist' and 'sample': the list name is taken from "
            "'peaklist' ('sample' was its former name and is kept as an extra column)"
        )
        return table
    warn_deprecated(f"the {what} column 'sample' is now 'peaklist'; renamed")
    return table.rename(columns={"sample": "peaklist"})


def peaklists(table: pd.DataFrame) -> list[str]:
    """Peak list names in order of first appearance."""
    return list(dict.fromkeys(peaklist_column(table)["peaklist"]))


@renamed_kwargs(sample="peaklist")
def peaklist_rows(table: pd.DataFrame, peaklist: str) -> pd.DataFrame:
    """The rows of one peak list, raising KeyError for an unknown list."""
    table = peaklist_column(table)
    rows = table[table["peaklist"] == peaklist]
    if rows.empty:
        raise KeyError(f"no peaks for peak list {peaklist!r}; peak lists are {peaklists(table)}")
    return rows


DUPLICATE_POLICIES = ("skip", "error")


class DuplicateLabelError(ValueError):
    """A label is used by more than one peak in a list (with ``duplicates="error"``)."""


@renamed_kwargs(sample="peaklist")
def duplicated_labels(table: pd.DataFrame, peaklist: str) -> list[str]:
    """Labels used by more than one peak in one peak list."""
    rows = peaklist_rows(table, peaklist)
    rows = rows[rows["label"].notna()]
    return sorted(set(rows.loc[rows["label"].duplicated(keep=False), "label"]))


@renamed_kwargs(sample="peaklist")
def label_shifts(
    table: pd.DataFrame, peaklist: str, duplicates: str = "skip", warn: bool = True
) -> pd.DataFrame:
    """Shifts of the labelled peaks of one peak list, indexed by label.

    A label used by more than one peak is ambiguous. ``duplicates`` says what to do:
    ``"skip"`` (default) leaves the label out, logged as a warning when ``warn`` is set, and
    ``"error"`` raises `DuplicateLabelError`. `nmrtools.checks.check_duplicate_labels` suggests
    causes.
    """
    if duplicates not in DUPLICATE_POLICIES:
        raise ValueError(f"duplicates must be one of {DUPLICATE_POLICIES}, not {duplicates!r}")
    rows = peaklist_rows(table, peaklist)
    rows = rows[rows["label"].notna()]
    dup_labels = duplicated_labels(table, peaklist)
    if dup_labels:
        if duplicates == "error":
            raise DuplicateLabelError(
                f"{peaklist}: labels on more than one peak: {', '.join(dup_labels)}"
            )
        if warn:
            log.warning(
                "%s: labels on more than one peak, left out: %s",
                peaklist,
                ", ".join(dup_labels),
            )
        rows = rows[~rows["label"].isin(dup_labels)]
    return rows.set_index("label")[["peak", "resid", "state", "atom", "ppm_h", "ppm_x"]]


DEFAULT_SCALES: dict[str, float] = {"15N": 5.0, "13C": 1.0}
"""Default divisors of the heteronucleus shift in combined shifts: 15N divided by 5; 13C
unscaled."""

ScaleX = float | Mapping[str, float] | None


def normalize_nucleus(name: object) -> str | None:
    """``"15N"`` or ``"13C"`` from a dimension or atom-type name (``N``, ``15N``, ``NH``, ``C``,
    ``13C``, ``CA``...), else None."""
    if not isinstance(name, str):
        return None
    n = name.strip().upper().lstrip("0123456789")
    if n.startswith("N"):
        return "15N"
    if n.startswith("C"):
        return "13C"
    return None


@renamed_kwargs(sample="peaklist")
def peaklist_nucleus(table: pd.DataFrame, peaklist: str) -> str | None:
    """The heteronucleus of one peak list (None if not recorded)."""
    nuclei = set(peaklist_rows(table, peaklist)["nucleus_x"].dropna())
    if len(nuclei) > 1:
        raise ValueError(f"peak list {peaklist} mixes heteronuclei: {sorted(nuclei)}")
    return nuclei.pop() if nuclei else None


@renamed_kwargs(samples="peaklists")
def resolve_scale(table: pd.DataFrame, peaklists: Sequence[str], scale_x: ScaleX = None) -> float:
    """The heteronucleus divisor for comparing ``peaklists``.

    ``scale_x`` may be a number (used as given), a mapping from nucleus to divisor (overriding
    `DEFAULT_SCALES`) or None. Lists whose nucleus is not recorded are taken as 15N. Raises
    ValueError for lists with different heteronuclei.
    """
    by_list = {s: peaklist_nucleus(table, s) for s in peaklists}
    nuclei = {n for n in by_list.values() if n is not None}
    if len(nuclei) > 1:
        raise ValueError(
            "lists with different heteronuclei cannot be compared: "
            + ", ".join(f"{s} ({n or '?'})" for s, n in by_list.items())
        )
    if isinstance(scale_x, int | float):
        return float(scale_x)
    scales = {**DEFAULT_SCALES, **(scale_x or {})}
    nucleus = nuclei.pop() if nuclei else "15N"
    if nucleus not in scales:
        raise ValueError(f"no scale for nucleus {nucleus}; give scale_x")
    return float(scales[nucleus])


@renamed_kwargs(sample="peaklist")
def coordinates(
    table: pd.DataFrame, peaklist: str, scale_x: ScaleX = None
) -> tuple[np.ndarray, np.ndarray]:
    """Scaled shift coordinates ``[ppm_h, ppm_x / scale]`` of every peak of one peak list (see
    `resolve_scale` for ``scale_x``).

    Returns the coordinates (n, 2) and the matching peak numbers. Peaks with a missing shift
    are left out, with a warning.
    """
    scale = resolve_scale(table, [peaklist], scale_x)
    rows = peaklist_rows(table, peaklist)
    ok = rows["ppm_h"].notna() & rows["ppm_x"].notna()
    if not ok.all():
        log.warning("%s: %d peaks without shifts left out", peaklist, int((~ok).sum()))
        rows = rows[ok]
    xy = np.column_stack([rows["ppm_h"].to_numpy(float), rows["ppm_x"].to_numpy(float) / scale])
    return xy, rows["peak"].to_numpy()


samples = deprecated_alias(peaklists, "samples")
sample_rows = deprecated_alias(peaklist_rows, "sample_rows")
sample_nucleus = deprecated_alias(peaklist_nucleus, "sample_nucleus")
