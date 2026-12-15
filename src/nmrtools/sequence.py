# SPDX-License-Identifier: GPL-3.0-or-later
"""Protein sequences and residue types for peak tables.

A `Sequence` is a one-letter sequence with the number of its first residue, which may be 0 or
negative (for example ``start=-3`` for tag residues before the native numbering).

`apply_sequence` gives each labelled peak the residue type at its number, which resolves atom
names that depend on the residue (`nmrtools.nomenclature`). It looks residues up by the list's
current numbers, so a list numbered differently from the sequence would get wrong types; before
applying, `check_numbering` looks for signs of that and `apply_sequence` refuses when another
numbering fits better (see `check_numbering`). Renumber such lists with
`nmrtools.peaks.renumber`, using the offset the check suggests.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nmrtools import peaks as pk
from nmrtools._deprecation import renamed_kwargs, warn_deprecated
from nmrtools.nomenclature import ONE_LETTER

log = logging.getLogger(__name__)

_ALLOWED = ONE_LETTER | {"X"}


@dataclass(frozen=True)
class Sequence:
    """A one-letter protein sequence; residue ``i`` of ``residues`` is number ``start + i``."""

    residues: str
    start: int = 1

    def __post_init__(self) -> None:
        bad = sorted(set(self.residues) - _ALLOWED)
        if bad:
            raise ValueError(f"unknown residue codes {bad} (one-letter codes or X expected)")

    @classmethod
    def from_text(cls, text: str, start: int = 1) -> Sequence:
        """From a plain or FASTA sequence: header lines (``>``), whitespace and digits are
        ignored, and lower case is accepted. Only the first FASTA record is used."""
        lines = []
        seen_header = False
        for line in text.splitlines():
            if line.startswith(">"):
                if seen_header and lines:
                    break
                seen_header = True
                continue
            lines.append(line)
        residues = "".join(c for c in "".join(lines).upper() if c.isalpha())
        return cls(residues, start)

    @classmethod
    def read(cls, path: str | Path, start: int = 1) -> Sequence:
        """From a plain-text or FASTA file (see `from_text`)."""
        return cls.from_text(Path(path).read_text(), start)

    @property
    def end(self) -> int:
        """Number of the last residue."""
        return self.start + len(self.residues) - 1

    def numbers(self) -> range:
        """All residue numbers."""
        return range(self.start, self.end + 1)

    def resname(self, resid: int) -> str | None:
        """One-letter code of residue ``resid``, or None outside the sequence."""
        i = int(resid) - self.start
        return self.residues[i] if 0 <= i < len(self.residues) else None


class NumberingError(ValueError):
    """A peak list's residue numbers do not fit the sequence (see `check_numbering`)."""


@dataclass
class NumberingCheck:
    """How one peak list's labels fit a sequence at its current numbering.

    Conflicts are amide (``HN``) labels on a proline, which has no amide proton; indole
    (``HE1``) labels on a residue other than tryptophan (both for 15N lists only); and residue
    names in labels that differ from the sequence. ``outside`` lists labelled residues beyond
    the sequence.

    ``best_offsets`` are the offsets (for `nmrtools.peaks.renumber`) with the fewest conflicts,
    0 first when it is among them, then by fewest residues outside and smallest shift; only
    offsets that leave no more labelled residues outside the sequence than the current numbering
    are compared. ``n_best`` counts all offsets with that many conflicts.
    """

    peaklist: str
    n_labels: int
    hn_on_pro: list[int] = field(default_factory=list)
    he1_off_trp: list[int] = field(default_factory=list)
    name_mismatch: list[str] = field(default_factory=list)
    outside: list[int] = field(default_factory=list)
    best_offsets: list[int] = field(default_factory=list)
    best_conflicts: int = 0
    n_best: int = 0

    @property
    def sample(self) -> str:
        """Former name of `peaklist`."""
        warn_deprecated("NumberingCheck.sample is now NumberingCheck.peaklist")
        return self.peaklist

    @property
    def conflicts(self) -> int:
        return len(self.hn_on_pro) + len(self.he1_off_trp) + len(self.name_mismatch)

    @property
    def all_outside(self) -> bool:
        return self.n_labels > 0 and len(self.outside) == self.n_labels

    @property
    def ok(self) -> bool:
        """False when another numbering has fewer conflicts than the current one, or when every
        labelled residue lies outside the sequence."""
        return not self.all_outside and self.conflicts <= self.best_conflicts

    def summary(self) -> str:
        parts = []
        if self.hn_on_pro:
            parts.append(f"{len(self.hn_on_pro)} HN labels on Pro ({_short(self.hn_on_pro)})")
        if self.he1_off_trp:
            parts.append(
                f"{len(self.he1_off_trp)} HE1 labels not on Trp ({_short(self.he1_off_trp)})"
            )
        if self.name_mismatch:
            parts.append(
                f"{len(self.name_mismatch)} residue names differ ({_short(self.name_mismatch)})"
            )
        if self.all_outside:
            parts.append(f"all {self.n_labels} labelled residues outside the sequence")
        text = f"{self.peaklist}: " + ("; ".join(parts) if parts else "no conflicts")
        if not self.ok:
            more = (
                f" (and {self.n_best - len(self.best_offsets)} more)"
                if (self.n_best > len(self.best_offsets))
                else ""
            )
            text += f"; offset {self.best_offsets[0]:+d} gives {self.best_conflicts}" + (
                f", also {', '.join(f'{o:+d}' for o in self.best_offsets[1:])}{more}"
                if len(self.best_offsets) > 1
                else ""
            )
        return text


def _short(items: list, n: int = 5) -> str:
    return ", ".join(str(x) for x in items[:n]) + (" ..." if len(items) > n else "")


def _check_peaklist(rows: pd.DataFrame, peaklist: str, sequence: Sequence) -> NumberingCheck:
    rows = rows.drop_duplicates("label")
    resid = rows["resid"].to_numpy(dtype=np.int64)
    atom = rows["atom"].to_numpy(dtype=object)
    # the amide and indole checks apply to 15N lists (a 13C HE1 is a CH, as in His)
    n15 = (rows["nucleus_x"].fillna("15N") == "15N").to_numpy()
    named = [pk.split_label(x).resname for x in rows["label_h_raw"]]
    label_res = np.array([x or "" for x in named], dtype=object)
    seq = np.array(list(sequence.residues), dtype=object)
    check = NumberingCheck(peaklist=peaklist, n_labels=len(rows))
    if not len(rows) or not len(seq):
        return check

    def _evaluate(offset: int):
        idx = resid + offset - sequence.start
        inside = (idx >= 0) & (idx < len(seq))
        res = np.where(inside, seq[np.clip(idx, 0, len(seq) - 1)], "")
        pro = inside & n15 & (atom == "HN") & (res == "P")
        trp = inside & n15 & (atom == "HE1") & (res != "W")
        name = inside & (label_res != "") & (label_res != res)
        return pro, trp, name, inside, res

    pro, trp, name, inside, res = _evaluate(0)
    check.hn_on_pro = sorted(resid[pro].tolist())
    check.he1_off_trp = sorted(resid[trp].tolist())
    check.name_mismatch = [
        f"{lr}{r} (sequence {s})"
        for lr, r, s in zip(label_res[name], resid[name], res[name], strict=True)
    ]
    check.outside = sorted(resid[~inside].tolist())
    n_out0 = len(check.outside)

    # compare offsets that keep at least as many labels inside the sequence; when none is inside
    # now, rank offsets by how many labels they bring inside first
    scores = [(check.conflicts, False, n_out0, 0, 0)]
    for o in range(sequence.start - int(resid.max()), sequence.end - int(resid.min()) + 1):
        if o == 0:
            continue
        p, t, nm, ins, _ = _evaluate(o)
        n_out = int((~ins).sum())
        if n_out > n_out0:
            continue
        scores.append((int(p.sum() + t.sum() + nm.sum()), True, n_out, abs(o), o))
    if check.all_outside:
        scores = [(sc[2], *sc) for sc in scores[1:]] or [(n_out0, *scores[0])]
        scores.sort()
        top = scores[0][:2]
        check.best_conflicts = scores[0][1]
        best = [sc[5] for sc in scores if sc[:2] == top]
        check.n_best = len(best)
        check.best_offsets = best[:5]
        return check
    scores.sort()
    check.best_conflicts = scores[0][0]
    best = [sc[4] for sc in scores if sc[0] == check.best_conflicts]
    check.n_best = len(best)
    check.best_offsets = best[:5]
    return check


@renamed_kwargs(samples="peaklists")
def check_numbering(
    table: pd.DataFrame, sequence: Sequence, peaklists: Iterable[str] | None = None
) -> dict[str, NumberingCheck]:
    """Check each peak list's residue numbering against ``sequence`` (see `NumberingCheck`)."""
    table = pk.peaklist_column(table)
    names = pk.peaklists(table) if peaklists is None else list(peaklists)
    labelled = table[table["resid"].notna() & table["label"].notna()]
    return {s: _check_peaklist(labelled[labelled["peaklist"] == s], s, sequence) for s in names}


@renamed_kwargs(samples="peaklists")
def apply_sequence(
    table: pd.DataFrame,
    sequence: Sequence,
    peaklists: Iterable[str] | None = None,
    nomenclature: str | None = None,
    prefer_sequence: bool = False,
    force: bool = False,
) -> pd.DataFrame:
    """Set residue types from ``sequence`` and renormalise atom names.

    Applies to all peak lists, or only to ``peaklists``. Each list's numbering is checked
    first (`check_numbering`); if another offset fits a list better, `NumberingError` is raised with
    the suggested offset, unless ``force``. Conflicts at a numbering that fits best (probably
    labelling errors) are logged as warnings.

    Where a label names its residue type (``F103``) and the sequence differs, the label's type is
    kept and reported; with ``prefer_sequence`` the sequence's type is used. Labelled peaks
    outside the sequence keep the type from their label, if any, with a warning.
    """
    table = pk.peaklist_column(table)
    names = pk.peaklists(table) if peaklists is None else list(peaklists)
    checks = check_numbering(table, sequence, names)
    bad = [c for c in checks.values() if not c.ok]
    if bad and not force:
        raise NumberingError(
            "residue numbering does not fit the sequence "
            f"({sequence.start} to {sequence.end}); renumber with the suggested offset "
            "(nmrtools.peaks.renumber) or pass force=True:\n  "
            + "\n  ".join(c.summary() for c in bad)
        )
    for c in checks.values():
        if c.conflicts and (c.ok or force):
            log.warning("labels that do not fit the sequence: %s", c.summary())
        if c.outside:
            log.warning(
                "%s: %d labelled residues outside the sequence (%d to %d): %s",
                c.peaklist,
                len(c.outside),
                sequence.start,
                sequence.end,
                _short(c.outside, 10),
            )

    out = table.copy()
    rows = out["resid"].notna() & out["peaklist"].isin(set(names))
    for i in out.index[rows]:
        seq_res = sequence.resname(int(out.at[i, "resid"]))
        label_res = pk.split_label(out.at[i, "label_h_raw"]).resname
        if seq_res is None:
            continue
        if label_res is not None and label_res != seq_res and not prefer_sequence:
            out.at[i, "resname"] = label_res
        else:
            out.at[i, "resname"] = seq_res
    return pk.renormalize(out, nomenclature, names)
