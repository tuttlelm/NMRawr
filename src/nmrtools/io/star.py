# SPDX-License-Identifier: GPL-3.0-or-later
"""NMR-STAR files (versions 3 and 2.1), BMRB entries and NEF files.

Assigned chemical shifts become 15N HSQC-type peak tables: one peak for each proton whose bonded
nitrogen also has a shift (backbone amides, Trp indole, Asn/Gln NH2, Arg NE-H, His imidazole,
Lys NZ when given). Each shift list is one peak list. Peak lists of 2D spectra with a 1H and a
heteronucleus dimension are read as peak tables too (NMR-STAR spectral peak lists, including
NMRViewJ project saves, and NEF peak lists), one peak list each, named after the list.
Sequences come with them, ready for `nmrtools.sequence.apply_sequence`.

Version 3 files and NEF are read with pynmrstar; files without the ``data_`` line that STAR
requires (NMRViewJ saves start with ``save_``) get one. Version 2.1 files, which pynmrstar
does not read, and bare STAR loops are read by `nmrtools.io.star21`.

Residue numbering for NMR-STAR: ``numbering="author"`` (default) uses the depositors' numbers
(``Auth_seq_ID``), as in their papers and structures; ``"entity"`` uses BMRB's sequential numbers
(``Comp_index_ID``, from 1).
"""

from __future__ import annotations

import contextlib
import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pynmrstar

from nmrtools import peaks as pk
from nmrtools._deprecation import renamed_kwargs
from nmrtools.io import star21
from nmrtools.nomenclature import THREE_TO_ONE, bonded_x_atom, normalize_atom
from nmrtools.sequence import Sequence

log = logging.getLogger(__name__)

_MISSING = {".", "?", ""}


@dataclass
class StarData:
    """What was read from a STAR file: a peak table (one ``peaklist`` per shift or peak list)
    and the sequence of each entity (NMR-STAR) or chain (NEF), keyed by its ID or chain code."""

    table: pd.DataFrame
    sequences: dict[str, Sequence] = field(default_factory=dict)


def _one_letter(name: str) -> str | None:
    return THREE_TO_ONE.get(str(name).upper())


def _float(text: object) -> float:
    try:
        return float(str(text))
    except ValueError:
        return float("nan")


def _sequence(items: list[tuple[int, str]], where: str) -> Sequence:
    """A sequence from (number, three-letter name) pairs, starting at the first number."""
    items = sorted(items)
    nums = [n for n, _ in items]
    if nums != list(range(nums[0], nums[0] + len(nums))):
        log.warning("%s: residue numbers are not consecutive; the sequence assumes they are", where)
    return Sequence("".join(_one_letter(r) or "X" for _, r in items), nums[0])


def _int(text: object) -> int | None:
    try:
        return int(str(text))
    except ValueError:
        return None


@renamed_kwargs(sample="peaklist")
def hsqc_from_shifts(shifts: pd.DataFrame, peaklist: str) -> pd.DataFrame:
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
                    "peaklist": peaklist,
                    "ppm_h": float(ppm_h),
                    "ppm_x": float(values[n_atom]),
                    "nucleus_x": "15N",
                    "label_h_raw": f"{prefix}.{atom}",
                    "label_x_raw": f"{prefix}.{n_atom}",
                }
            )
    for i, r in enumerate(rows):
        r["peak"] = i
    return pk.make_table(rows)


# ---------------------------------------------------------------------------------------------
# NMR-STAR version 3


def _entity_sequences(
    entry: pynmrstar.Entry, offsets: dict[str, int], use_author: bool = True
) -> dict[str, Sequence]:
    """Sequences of the polypeptide entities, numbered as the shifts are (``offsets`` maps entity
    ID to author number minus BMRB number). Entities without an offset from the shifts use the
    sequence's own author numbers when ``use_author`` and they are consecutive."""
    polymers = {
        sf.get_tag("ID")[0]
        for sf in entry.get_saveframes_by_category("entity")
        if "polypeptide" in str((sf.get_tag("Polymer_type") or [""])[0]).lower()
    }
    seqs = {}
    for loop in entry.get_loops_by_category("Entity_comp_index"):
        auth_tag = "Auth_seq_ID" if "Auth_seq_ID" in loop.tags else "ID"
        rows = loop.get_tag(["Entity_ID", "ID", auth_tag, "Comp_ID"])
        by_entity: dict[str, list] = {}
        for ent, idx, auth, comp in rows:
            by_entity.setdefault(ent, []).append((int(idx), _int(auth), comp))
        for ent, items in by_entity.items():
            if polymers and ent not in polymers:
                continue
            items.sort()
            codes = "".join(_one_letter(c) or "X" for _, _, c in items)
            start = items[0][0] + offsets.get(ent, 0)
            auths = [a for _, a, _ in items]
            if ent not in offsets and use_author and None not in auths:
                if auths == list(range(auths[0], auths[0] + len(auths))):
                    start = auths[0]
            seqs[ent] = Sequence(codes, start=start)
    return seqs


def _from_entry(entry: pynmrstar.Entry, name: str, numbering: str, entity: str | None) -> StarData:
    if numbering not in ("author", "entity"):
        raise ValueError(f"numbering must be 'author' or 'entity', not {numbering!r}")
    peak_tables = _peaklists_v3(entry, numbering)
    loops = entry.get_loops_by_category("Atom_chem_shift")
    if not loops and not peak_tables:
        raise ValueError(f"{name}: no assigned chemical shifts or peak lists")
    if not loops:
        seqs = _entity_sequences(entry, {}, numbering == "author")
        return StarData(pk.concat(peak_tables), seqs)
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
            peaklist = name
            if len(lists) > 1:
                peaklist += f"_list{lst}"
            if len(entities) > 1:
                peaklist += f"_entity{ent}"
            table = hsqc_from_shifts(sub, peaklist)
            if table.empty:
                log.warning("%s: no proton-nitrogen pairs among the shifts", peaklist)
            tables.append(table)
    seqs = _entity_sequences(entry, offsets, numbering == "author")
    if entity is not None:
        seqs = {k: v for k, v in seqs.items() if k == str(entity)}
    return StarData(pk.concat(tables + peak_tables), seqs)


_V3_TAG = re.compile(r"^\s*_[A-Za-z0-9_]+\.[A-Za-z0-9_]", re.M)


def _entry_from_text(text: str, name: str) -> pynmrstar.Entry:
    """Parse version 3 text with pynmrstar, adding a missing ``data_`` line. pynmrstar's
    messages about non-standard content (common in NMRViewJ saves) are not shown."""
    if not re.match(r"\s*(#.*\n\s*)*data_", text):
        text = f"data_{re.sub(r'[^A-Za-z0-9_]', '_', name) or 'entry'}\n\n{text}"
    out, err = io.StringIO(), io.StringIO()
    star_log = logging.getLogger("pynmrstar")
    level, star_log.level = star_log.level, logging.CRITICAL
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            entry = pynmrstar.Entry.from_string(text)
    finally:
        star_log.setLevel(level)
    noise = (out.getvalue() + err.getvalue()).strip()
    if noise:
        log.debug("%s: pynmrstar: %s", name, noise)
    return entry


def _peaklists_v3(entry: pynmrstar.Entry, numbering: str) -> list[pd.DataFrame]:
    """2D spectral peak lists (one proton and one heteronucleus dimension) as peak tables."""
    names = {}
    for loop in entry.get_loops_by_category("Resonance"):
        if {"ID", "Name"} <= set(loop.tags):
            names.update(dict(loop.get_tag(["ID", "Name"])))
    tables = []
    for sf in entry.get_saveframes_by_category("spectral_peak_list"):
        list_name = (sf.get_tag("Sf_framecode") or [sf.name])[0]
        try:
            dims = dict(sf.get_loop("_Spectral_dim").get_tag(["ID", "Atom_type"]))
            chars = sf.get_loop("_Peak_char")
        except KeyError:
            log.info("peak list %s skipped (no _Spectral_dim or _Peak_char loop)", list_name)
            continue
        h = [d for d, a in dims.items() if a.upper() == "H"]
        x = [d for d, a in dims.items() if a.upper() in ("N", "C")]
        if len(dims) != 2 or len(h) != 1 or len(x) != 1:
            log.info("peak list %s skipped (only 2D 1H-15N/13C lists are read)", list_name)
            continue
        h, x = h[0], x[0]
        pos: dict[tuple[str, str], tuple[float, float]] = {}
        width_tag = "Line_width_val" if "Line_width_val" in chars.tags else None
        tags = ["Peak_ID", "Spectral_dim_ID", "Chem_shift_val"] + ([width_tag] if width_tag else [])
        for row in chars.get_tag(tags):
            key = (row[0], row[1])
            if key not in pos:  # first contribution
                pos[key] = (_float(row[2]), _float(row[3]) if width_tag else float("nan"))
        height, volume = {}, {}
        with contextlib.suppress(KeyError):
            for pid, val, method in sf.get_loop("_Peak_general_char").get_tag(
                ["Peak_ID", "Intensity_val", "Measurement_method"]
            ):
                (height if "height" in method.lower() else volume)[pid] = _float(val)
        status = {}
        with contextlib.suppress(KeyError):
            status = dict(sf.get_loop("_Peak").get_tag(["ID", "Status"]))
        labels: dict[tuple[str, str], str] = {}
        with contextlib.suppress(KeyError):
            apcs = sf.get_loop("_Assigned_peak_chem_shift")
            if {"Atom_ID", "Comp_ID"} <= set(apcs.tags) and (
                "Auth_seq_ID" in apcs.tags or "Comp_index_ID" in apcs.tags
            ):
                num = (
                    "Auth_seq_ID"
                    if numbering == "author" and "Auth_seq_ID" in apcs.tags
                    else ("Comp_index_ID")
                )
                for pid, dim, res, comp, atom in apcs.get_tag(
                    ["Peak_ID", "Spectral_dim_ID", num, "Comp_ID", "Atom_ID"]
                ):
                    if res not in _MISSING and atom not in _MISSING:
                        labels[(pid, dim)] = f"{_one_letter(comp) or ''}{res}.{atom}"
            elif "Resonance_ID" in apcs.tags:
                for pid, dim, rid in apcs.get_tag(["Peak_ID", "Spectral_dim_ID", "Resonance_ID"]):
                    name = names.get(rid, "")
                    if name not in _MISSING:
                        labels[(pid, dim)] = name
        records = []
        for pid in dict.fromkeys(p for p, _ in pos):
            ph, wh = pos.get((pid, h), (float("nan"),) * 2)
            px, wx = pos.get((pid, x), (float("nan"),) * 2)
            records.append(
                {
                    "peaklist": list_name,
                    "peak": _int(pid),
                    "ppm_h": ph,
                    "ppm_x": px,
                    "nucleus_x": pk.normalize_nucleus(dims[x]),
                    "width_h": wh,
                    "width_x": wx,
                    "label_h_raw": labels.get((pid, h), ""),
                    "label_x_raw": labels.get((pid, x), ""),
                    "intensity": height.get(pid, float("nan")),
                    "volume": volume.get(pid, float("nan")),
                    "status": _int(status.get(pid, "")),
                }
            )
        tables.append(pk.make_table(records))
    return tables


def _from_star21(text: str, name: str) -> StarData:
    frames = star21.parse_star(text)
    shift_loops = star21.shifts_21(frames)
    tables = [
        hsqc_from_shifts(df, name if len(shift_loops) == 1 else f"{name}_list{i + 1}")
        for i, (_, df) in enumerate(shift_loops)
    ]
    for list_name, df in star21.peaklists_21(frames):
        df = df.assign(peaklist=list_name, nucleus_x=df["nucleus_x"].map(pk.normalize_nucleus))
        tables.append(pk.make_table(df))
    seqs = {
        fname or str(i + 1): _sequence(items, f"{name} {fname}")
        for i, (fname, items) in enumerate(star21.sequence_21(frames))
    }
    if not tables:
        raise ValueError(f"{name}: no chemical shifts or peak lists found")
    return StarData(pk.concat(tables), seqs)


@renamed_kwargs(sample="peaklist")
def read_nmrstar(
    path: str | Path, peaklist: str | None = None, numbering: str = "author", entity=None
) -> StarData:
    """Read an NMR-STAR file, version 3 or 2.1 (see the module description).

    Shift lists are named after ``peaklist`` (default: the file name), with ``_list<n>``
    and ``_entity<n>`` added when the file has several shift lists or entities; peak lists are
    named after their own names in the file. ``entity`` reads one entity only (version 3).
    """
    path = Path(path)
    name = peaklist or path.stem
    text = path.read_text(errors="replace")
    if not _V3_TAG.search(text):
        return _from_star21(text, name)
    entry = _entry_from_text(text, name)
    return _from_entry(entry, name, numbering, entity)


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


@renamed_kwargs(sample="peaklist")
def read_nef(path: str | Path, peaklist: str | None = None) -> StarData:
    """Read a NEF file: the sequence (per chain), chemical shift lists (as HSQC-type peak tables)
    and the peak lists of 2D spectra with a 1H and a heteronucleus axis. Samples are named
    ``<peaklist>_<saveframe name>``. NEF ``HD2x``/``HD2y`` names become ``HD21``/``HD22``."""
    path = Path(path)
    prefix = peaklist or path.stem
    entry = _entry_from_text(path.read_text(errors="replace"), prefix)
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
                    "peaklist": f"{prefix}_{name}",
                    "peak": _int(r.get("peak_id")),
                    "ppm_h": float(r[f"position_{h}"]),
                    "ppm_x": float(r[f"position_{x}"]),
                    "nucleus_x": pk.normalize_nucleus(codes[x]),
                    "label_h_raw": f"{res1}{code_h}.{atom_h}" if code_h else "",
                    "label_x_raw": f"{res1}{code_x}.{atom_x}" if code_x else "",
                    "intensity": pd.to_numeric(r.get("height"), errors="coerce"),
                    "volume": pd.to_numeric(r.get("volume"), errors="coerce"),
                }
            )
        tables.append(pk.make_table(records))
    return StarData(pk.concat(tables), seqs)
