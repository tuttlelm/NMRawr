# SPDX-License-Identifier: GPL-3.0-or-later
"""NMR-STAR (version 3) files, BMRB entries and NEF files, read with pynmrstar.

Assigned chemical shifts become 15N HSQC-type peak tables: one peak for each proton whose bonded
nitrogen also has a shift (backbone amides, Trp indole, Asn/Gln NH2, Arg NE-H, His imidazole,
Lys NZ when given). Each shift list is one sample. NEF peak lists of 2D spectra with a 1H and a
heteronucleus axis are read as peak tables too. Sequences come with them, ready for
`nmrtools.sequence.apply_sequence`.

NMR-STAR version 2.1 files are not read (pynmrstar does not support them); every BMRB entry is
available as version 3 through `read_bmrb`.

Residue numbering for NMR-STAR: ``numbering="author"`` (default) uses the depositors' numbers
(``Auth_seq_ID``), as in their papers and structures; ``"entity"`` uses BMRB's sequential numbers
(``Comp_index_ID``, from 1).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pynmrstar

from nmrtools import peaks as pk
from nmrtools.nomenclature import THREE_TO_ONE, bonded_x_atom, normalize_atom
from nmrtools.sequence import Sequence

log = logging.getLogger(__name__)

_MISSING = {".", "?", ""}


@dataclass
class StarData:
    """What was read from a STAR file: a peak table (one sample per shift or peak list) and the
    sequence of each entity (NMR-STAR) or chain (NEF), keyed by its ID or chain code."""

    table: pd.DataFrame
    sequences: dict[str, Sequence] = field(default_factory=dict)


def _one_letter(name: str) -> str | None:
    return THREE_TO_ONE.get(str(name).upper())


def _int(text: object) -> int | None:
    try:
        return int(str(text))
    except ValueError:
        return None


def hsqc_from_shifts(shifts: pd.DataFrame, sample: str) -> pd.DataFrame:
    """A 15N HSQC-type peak table from assigned shifts.

    ``shifts`` has ``resid`` (int), ``resname`` (three-letter), ``atom`` (as written) and
    ``value`` (ppm). Each proton whose bonded nitrogen has a shift gives one peak, numbered from
    0 in residue order.
    """
    rows = []
    for (resid, resname), grp in shifts.groupby(["resid", "resname"], sort=True):
        res1 = _one_letter(resname)
        values = dict(zip(grp["atom"].str.upper(), grp["value"], strict=False))
        for atom, ppm_h in values.items():
            if not atom.startswith("H"):
                continue
            n_atom = bonded_x_atom(normalize_atom(atom, res1))
            if n_atom not in values:
                continue
            prefix = f"{res1 or ''}{int(resid)}"
            rows.append(
                {
                    "sample": sample,
                    "ppm_h": float(ppm_h),
                    "ppm_x": float(values[n_atom]),
                    "label_h_raw": f"{prefix}.{atom}",
                    "label_x_raw": f"{prefix}.{n_atom}",
                }
            )
    for i, r in enumerate(rows):
        r["peak"] = i
    return pk.make_table(rows)


# ---------------------------------------------------------------------------------------------
# NMR-STAR version 3


def _entity_sequences(entry: pynmrstar.Entry, offsets: dict[str, int]) -> dict[str, Sequence]:
    """Sequences of the polypeptide entities, numbered as the shifts are (``offsets`` maps entity
    ID to author number minus BMRB number)."""
    polymers = {
        sf.get_tag("ID")[0]
        for sf in entry.get_saveframes_by_category("entity")
        if "polypeptide" in str((sf.get_tag("Polymer_type") or [""])[0]).lower()
    }
    seqs = {}
    for loop in entry.get_loops_by_category("Entity_comp_index"):
        rows = loop.get_tag(["Entity_ID", "ID", "Comp_ID"])
        by_entity: dict[str, list] = {}
        for ent, idx, comp in rows:
            by_entity.setdefault(ent, []).append((int(idx), comp))
        for ent, items in by_entity.items():
            if polymers and ent not in polymers:
                continue
            items.sort()
            codes = "".join(_one_letter(c) or "X" for _, c in items)
            seqs[ent] = Sequence(codes, start=items[0][0] + offsets.get(ent, 0))
    return seqs


def _from_entry(entry: pynmrstar.Entry, name: str, numbering: str, entity: str | None) -> StarData:
    if numbering not in ("author", "entity"):
        raise ValueError(f"numbering must be 'author' or 'entity', not {numbering!r}")
    loops = entry.get_loops_by_category("Atom_chem_shift")
    if not loops:
        raise ValueError(f"{name}: no assigned chemical shifts (Atom_chem_shift loop)")
    tags = ["Entity_ID", "Comp_index_ID", "Auth_seq_ID", "Comp_ID", "Atom_ID", "Val",
            "Assigned_chem_shift_list_ID"]  # fmt: skip
    frames = []
    for loop in loops:
        present = [t for t in tags if t in loop.tags]
        df = pd.DataFrame(loop.get_tag(present), columns=present)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if "Auth_seq_ID" not in df:
        df["Auth_seq_ID"] = "."
    if "Assigned_chem_shift_list_ID" not in df:
        df["Assigned_chem_shift_list_ID"] = "1"
    df = df[~df["Val"].isin(_MISSING)]
    df["value"] = df["Val"].astype(float)
    df["comp"] = df["Comp_index_ID"].map(_int)
    df["auth"] = df["Auth_seq_ID"].map(_int)

    offsets: dict[str, int] = {}
    if numbering == "author":
        for ent, grp in df.groupby("Entity_ID"):
            both = grp.dropna(subset=["comp", "auth"])
            diff = set((both["auth"] - both["comp"]).astype(int))
            if both.empty:
                log.info("%s entity %s: no author numbering; using BMRB numbering", name, ent)
                offsets[ent] = 0
            elif len(diff) == 1 and len(both) == len(grp):
                offsets[ent] = diff.pop()
            else:
                log.warning(
                    "%s entity %s: author numbering is incomplete or not a constant offset from "
                    "BMRB numbering; using BMRB numbering",
                    name,
                    ent,
                )
                offsets[ent] = 0
    df["resid"] = df["comp"] + df["Entity_ID"].map(offsets).fillna(0).astype(int)
    df = df.rename(columns={"Comp_ID": "resname", "Atom_ID": "atom"})
    if entity is not None:
        df = df[df["Entity_ID"] == str(entity)]

    entities = sorted(set(df["Entity_ID"]))
    lists = sorted(set(df["Assigned_chem_shift_list_ID"]), key=lambda x: (_int(x) or 0, x))
    tables = []
    for lst in lists:
        for ent in entities:
            sub = df[(df["Assigned_chem_shift_list_ID"] == lst) & (df["Entity_ID"] == ent)]
            if sub.empty:
                continue
            sample = name
            if len(lists) > 1:
                sample += f"_list{lst}"
            if len(entities) > 1:
                sample += f"_entity{ent}"
            tables.append(hsqc_from_shifts(sub, sample))
    seqs = _entity_sequences(entry, offsets)
    if entity is not None:
        seqs = {k: v for k, v in seqs.items() if k == str(entity)}
    return StarData(pk.concat(tables), seqs)


def read_nmrstar(
    path: str | Path, sample: str | None = None, numbering: str = "author", entity=None
) -> StarData:
    """Read an NMR-STAR version 3 file (see the module description). Samples are named after
    ``sample`` (default: the file name), with ``_list<n>`` and ``_entity<n>`` added when the file
    has several shift lists or entities; ``entity`` reads one entity only."""
    path = Path(path)
    entry = pynmrstar.Entry.from_file(str(path))
    return _from_entry(entry, sample or path.stem, numbering, entity)


def read_bmrb(entry_id: int | str, numbering: str = "author", entity=None) -> StarData:
    """Fetch a BMRB entry (version 3, over the internet) and read it like `read_nmrstar`.
    Samples are named ``bmr<ID>``."""
    entry = pynmrstar.Entry.from_database(str(entry_id))
    return _from_entry(entry, f"bmr{entry_id}", numbering, entity)


# ---------------------------------------------------------------------------------------------
# NEF


def _nef_sequence_code(code: object) -> str | None:
    """A NEF sequence code as a residue label part, or None for an unassigned one (``@12``)."""
    text = str(code)
    if text in _MISSING or text.startswith(("@", "#")):
        return None
    return text


def _nef_atom(atom: object) -> str:
    """NEF non-stereospecific names (``HD2x``, ``HD2y``) as numbered ones (``HD21``, ``HD22``)."""
    a = str(atom)
    if len(a) > 1 and a[-1] in "xy":
        return a[:-1] + ("1" if a[-1] == "x" else "2")
    return a


def read_nef(path: str | Path, sample: str | None = None) -> StarData:
    """Read a NEF file: the sequence (per chain), chemical shift lists (as HSQC-type peak tables)
    and the peak lists of 2D spectra with a 1H and a heteronucleus axis. Samples are named
    ``<sample>_<saveframe name>``. NEF ``HD2x``/``HD2y`` names become ``HD21``/``HD22``."""
    path = Path(path)
    prefix = sample or path.stem
    entry = pynmrstar.Entry.from_file(str(path))
    seqs: dict[str, Sequence] = {}
    for loop in entry.get_loops_by_category("nef_sequence"):
        by_chain: dict[str, list] = {}
        for idx, chain, code, res in loop.get_tag(
            ["index", "chain_code", "sequence_code", "residue_name"]
        ):
            by_chain.setdefault(chain, []).append((int(idx), _int(code), res))
        for chain, items in by_chain.items():
            items.sort()
            nums = [n for _, n, _ in items]
            start = nums[0] if None not in nums else 1
            if None in nums or nums != list(range(start, start + len(nums))):
                log.warning("%s chain %s: sequence codes are not consecutive numbers", path, chain)
            seqs[chain] = Sequence("".join(_one_letter(r) or "X" for _, _, r in items), start)

    tables = []
    for sf in entry.get_saveframes_by_category("nef_chemical_shift_list"):
        loop = sf.get_loop("_nef_chemical_shift")
        df = pd.DataFrame(
            loop.get_tag(["sequence_code", "residue_name", "atom_name", "value"]),
            columns=["code", "resname", "atom", "value"],
        )
        df["code"] = df["code"].map(_nef_sequence_code)
        df = df[df["code"].notna() & ~df["value"].isin(_MISSING)]
        df["resid"] = df["code"].map(_int)
        df = df[df["resid"].notna()]
        df["atom"] = df["atom"].map(_nef_atom)
        df["value"] = df["value"].astype(float)
        name = sf.name.removeprefix("nef_chemical_shift_list_")
        tables.append(hsqc_from_shifts(df, f"{prefix}_shifts_{name}"))

    for sf in entry.get_saveframes_by_category("nef_nmr_spectrum"):
        name = sf.name.removeprefix("nef_nmr_spectrum_")
        dims = sf.get_loop("_nef_spectrum_dimension").get_tag(["dimension_id", "axis_code"])
        codes = {int(d): code for d, code in dims}
        h = [d for d, c in codes.items() if c == "1H"]
        x = [d for d, c in codes.items() if c in ("15N", "13C")]
        if len(codes) != 2 or len(h) != 1 or len(x) != 1:
            log.info("%s: spectrum %s skipped (only 2D 1H-15N/13C peak lists are read)", path, name)
            continue
        h, x = h[0], x[0]
        loop = sf.get_loop("_nef_peak")
        cols = ["peak_id", "height", "volume", f"position_{h}", f"position_{x}",
                f"sequence_code_{h}", f"residue_name_{h}", f"atom_name_{h}",
                f"sequence_code_{x}", f"atom_name_{x}"]  # fmt: skip
        present = [c for c in cols if c in loop.tags]
        df = pd.DataFrame(loop.get_tag(present), columns=present)
        records = []
        for r in df.to_dict("records"):
            code_h = _nef_sequence_code(r.get(f"sequence_code_{h}", "."))
            res1 = _one_letter(r.get(f"residue_name_{h}", "")) or ""
            atom_h = _nef_atom(r.get(f"atom_name_{h}", "."))
            code_x = _nef_sequence_code(r.get(f"sequence_code_{x}", "."))
            atom_x = _nef_atom(r.get(f"atom_name_{x}", "."))
            records.append(
                {
                    "sample": f"{prefix}_{name}",
                    "peak": _int(r.get("peak_id")),
                    "ppm_h": float(r[f"position_{h}"]),
                    "ppm_x": float(r[f"position_{x}"]),
                    "label_h_raw": f"{res1}{code_h}.{atom_h}" if code_h else "",
                    "label_x_raw": f"{res1}{code_x}.{atom_x}" if code_x else "",
                    "intensity": pd.to_numeric(r.get("height"), errors="coerce"),
                    "volume": pd.to_numeric(r.get("volume"), errors="coerce"),
                }
            )
        tables.append(pk.make_table(records))
    return StarData(pk.concat(tables), seqs)
