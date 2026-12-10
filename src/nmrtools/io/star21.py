# SPDX-License-Identifier: GPL-3.0-or-later
"""NMR-STAR version 2.1 files (and bare STAR loops), which pynmrstar does not read.

`parse_star` is a small parser for STAR syntax: ``data_`` blocks, ``save_`` frames, tags with
values, ``loop_ ... stop_`` loops, quoted values and ``;``-delimited text fields, and ``#``
comments. `read_star21` takes from its result

- assigned shifts: the loop with ``_Chem_shift_value``, ``_Residue_seq_code`` (or
  ``_Residue_author_seq_code``), ``_Residue_label`` and ``_Atom_name``;
- the sequence: the loop with ``_Residue_label`` and ``_Residue_seq_code`` (and, when present,
  ``_Residue_author_seq_code``) outside the shifts;
- NMRViewJ peak lists: loops with ``_Dim_<n>_chem_shift`` and ``_Dim_<n>_label`` for two
  dimensions, a proton (``H``/``HN``) and a heteronucleus, in a ``spectral_peak_list`` frame.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class Loop:
    tags: list[str]
    rows: list[list[str]]

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.tags)


@dataclass
class Frame:
    """A save frame (or, with name "", the items outside any frame)."""

    name: str
    tags: dict[str, str] = field(default_factory=dict)
    loops: list[Loop] = field(default_factory=list)

    @property
    def category(self) -> str:
        return self.tags.get("_Saveframe_category", "")


def _tokens(text: str):
    """(token, quoted) pairs of STAR text."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):  # multi-line text field
            parts = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                parts.append(lines[i])
                i += 1
            yield "\n".join(parts).strip("\n"), True
            i += 1
            continue
        j, n = 0, len(line)
        while j < n:
            c = line[j]
            if c.isspace():
                j += 1
            elif c == "#":
                break
            elif c in "'\"":
                # a closing quote must be followed by whitespace or the end of the line
                k = j + 1
                while k < n and not (line[k] == c and (k + 1 == n or line[k + 1].isspace())):
                    k += 1
                yield line[j + 1 : k], True
                j = k + 1
            else:
                k = j
                while k < n and not line[k].isspace():
                    k += 1
                yield line[j:k], False
                j = k
        i += 1


def parse_star(text: str) -> list[Frame]:
    """Parse STAR text into frames (the first holds the items outside any save frame)."""
    frames = [Frame("")]
    current = frames[0]
    toks = list(_tokens(text))
    i = 0

    def keyword(tok: str, quoted: bool) -> bool:
        low = tok.lower()
        return not quoted and (
            low.startswith(("data_", "save_", "global_")) or low in ("loop_", "stop_")
        )

    while i < len(toks):
        tok, quoted = toks[i]
        low = tok.lower()
        if not quoted and low.startswith("data_"):
            i += 1
        elif not quoted and low.startswith("save_"):
            if low == "save_":
                current = frames[0]
            else:
                current = Frame(tok[5:])
                frames.append(current)
            i += 1
        elif not quoted and low == "loop_":
            i += 1
            tags = []
            while i < len(toks) and not toks[i][1] and toks[i][0].startswith("_"):
                tags.append(toks[i][0])
                i += 1
            values = []
            while i < len(toks):
                t, q = toks[i]
                if keyword(t, q) or (not q and t.startswith("_")):
                    break
                values.append(t)
                i += 1
            if i < len(toks) and not toks[i][1] and toks[i][0].lower() == "stop_":
                i += 1
            if tags:
                if len(values) % len(tags):
                    log.warning(
                        "STAR loop %s: %d values for %d tags; the last row is incomplete",
                        tags[0], len(values), len(tags),
                    )  # fmt: skip
                n = len(tags)
                rows = [values[k : k + n] for k in range(0, len(values) - n + 1, n)]
                current.loops.append(Loop(tags, rows))
        elif not quoted and tok.startswith("_"):
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            if nxt is None or keyword(*nxt) or (not nxt[1] and nxt[0].startswith("_")):
                current.tags[tok] = ""  # a tag without a value
                i += 1
            else:
                current.tags[tok] = nxt[0]
                i += 2
        else:
            i += 1
    return frames


def _find_loop(frames: list[Frame], required: set[str], exclude: set[str] = frozenset()):
    for fr in frames:
        for lp in fr.loops:
            if required <= set(lp.tags) and not (exclude & set(lp.tags)):
                yield fr, lp


def shifts_21(frames: list[Frame]) -> list[tuple[str, pd.DataFrame]]:
    """Assigned shifts per shift loop: (frame name, DataFrame with resid, resname, atom, value)."""
    out = []
    for fr, lp in _find_loop(frames, {"_Chem_shift_value", "_Residue_label", "_Atom_name"}):
        df = lp.frame()
        num = (
            "_Residue_author_seq_code"
            if "_Residue_author_seq_code" in df
            and pd.to_numeric(df["_Residue_author_seq_code"], errors="coerce").notna().all()
            else "_Residue_seq_code"
        )
        res = pd.DataFrame(
            {
                "resid": pd.to_numeric(df[num], errors="coerce"),
                "resname": df["_Residue_label"],
                "atom": df["_Atom_name"],
                "value": pd.to_numeric(df["_Chem_shift_value"], errors="coerce"),
            }
        ).dropna(subset=["resid", "value"])
        res["resid"] = res["resid"].astype(int)
        out.append((fr.name, res))
    return out


def sequence_21(frames: list[Frame]) -> list[tuple[str, list[tuple[int, str]]]]:
    """Sequences: (frame name, [(residue number, three-letter name)]), author numbers when
    the loop gives them."""
    out = []
    for fr, lp in _find_loop(frames, {"_Residue_seq_code", "_Residue_label"}, {"_Atom_name"}):
        df = lp.frame()
        num = "_Residue_seq_code"
        if "_Residue_author_seq_code" in df:
            auth = pd.to_numeric(df["_Residue_author_seq_code"], errors="coerce")
            if auth.notna().all():
                num = "_Residue_author_seq_code"
        nums = pd.to_numeric(df[num], errors="coerce")
        items = [
            (int(n), r) for n, r in zip(nums, df["_Residue_label"], strict=True) if pd.notna(n)
        ]
        if items:
            out.append((fr.name, items))
    return out


def peaklists_21(frames: list[Frame]) -> list[tuple[str, pd.DataFrame]]:
    """NMRViewJ 2D peak lists: (list name, DataFrame of peak-table columns)."""
    out = []
    for fr, lp in _find_loop(frames, {"_Dim_1_chem_shift", "_Dim_2_chem_shift"}):
        if "_Dim_3_chem_shift" in lp.tags:
            log.info("STAR 2.1 peak list %s skipped (only 2D lists are read)", fr.name)
            continue
        df = lp.frame()
        # which dimension is the proton: from the dimension names of the list, else by shift
        dim_names = {}
        for lp2 in fr.loops:
            if {"_Peaklist_label", "_Peaklist_dim"} <= set(lp2.tags):
                for lab, d in zip(lp2.frame()["_Peaklist_label"], lp2.frame()["_Peaklist_dim"],
                                  strict=True):  # fmt: skip
                    dim_names[int(d) + 1] = lab
        h = next((d for d, n in dim_names.items() if n.upper().lstrip("1").startswith("H")), None)
        if h is None:
            med = {d: pd.to_numeric(df[f"_Dim_{d}_chem_shift"], errors="coerce").median()
                   for d in (1, 2)}  # fmt: skip
            h = min(med, key=med.get)
        x = 3 - h
        nucleus = dim_names.get(x)

        def col(name: str, df: pd.DataFrame = df) -> pd.Series:
            return df[name] if name in df else pd.Series([""] * len(df))

        num = pd.to_numeric
        table = pd.DataFrame(
            {
                "peak": num(col("_Peak_list_number"), errors="coerce"),
                "ppm_h": num(df[f"_Dim_{h}_chem_shift"], errors="coerce"),
                "ppm_x": num(df[f"_Dim_{x}_chem_shift"], errors="coerce"),
                "nucleus_x": nucleus,
                "label_h_raw": col(f"_Dim_{h}_label"),
                "label_x_raw": col(f"_Dim_{x}_label"),
                "width_h": num(col(f"_Dim_{h}_line_width"), errors="coerce"),
                "width_x": num(col(f"_Dim_{x}_line_width"), errors="coerce"),
                "intensity": num(col("_Intensity_height"), errors="coerce"),
                "volume": num(col("_Intensity_volume"), errors="coerce"),
                "status": num(col("_Peak_status"), errors="coerce"),
                "comment": col("_comment"),
            }
        )
        name = fr.name.removeprefix("spectral_peak_list_") or "peaks"
        out.append((name, table))
    return out
