# SPDX-License-Identifier: GPL-3.0-or-later
"""NEF peak lists with every dimension: nmrtools' own list format (docs/GUI.md, "Peak lists",
"Writing").

A list is a ``nef_nmr_spectrum`` saveframe: the standard tags (per dimension the nucleus,
spectrometer frequency and spectral width; per peak the height, volume, positions and the
assignment as chain, sequence code, residue name and atom), and tags prefixed ``nmrtools_``
for what NEF has no tag for, which other programs skip:

======================================  ==========================================================
tag                                     holds
======================================  ==========================================================
``_nef_nmr_spectrum.nmrtools_dataset``  the dataset named by the list (``.xpk`` header), if any
``_nef_spectrum_dimension.nmrtools_name``  the dimension's name in the list (``HN``, ``15N``)
``_nef_peak.nmrtools_label_<i>``        the label as written (read back before the assignment)
``_nef_peak.nmrtools_width_<i>``        linewidth (ppm)
``_nef_peak.nmrtools_bounds_<i>``       width of the peak's box (ppm)
``_nef_peak.nmrtools_comment``          comment
``_nef_peak.nmrtools_status``           the ``.xpk`` ``stat`` field of a list read from one
``_nef_peak.nmrtools_fixed``            ``true``: kept in place by re-centring
======================================  ==========================================================

A label that is a residue and an atom (``11.HN``, ``A11.H``, ``W146.HE1``) is also written as
the standard assignment: chain code empty unless the label names one (it never does yet), the
sequence code, the residue name from the label's letter (else empty) and the atom, ``HN`` as
``H`` and a trailing ``*`` or ``#`` as NEF's ``%``. Other labels (``?``, ``sc1``, a minor state
``280b.HN``) leave the assignment empty.

A NEF file written here holds the metadata saveframe and one list. Saving a list into the NEF
file it was read from replaces its saveframe and keeps every other saveframe as it is in the
file then (other lists, shifts, the sequence). nmrtools writes no molecular system (it does not
know the sequence of a list); programs that require one may refuse such a file.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pynmrstar

from nmrtools import __version__
from nmrtools.io.star import _entry_from_text
from nmrtools.nomenclature import THREE_TO_ONE
from nmrtools.peaklists import ListDim, PeakList
from nmrtools.peaks import split_label

log = logging.getLogger(__name__)

__all__ = ["NefSource", "nef_assignment", "read_nef_peaklists", "write_nef_peaklist"]

_MISSING = {".", "?", ""}
ONE_TO_THREE = {one: three for three, one in THREE_TO_ONE.items()}
_ATOM = re.compile(r"^[A-Za-z][A-Za-z0-9'\"]*[*#%]?$")


@dataclass
class NefSource:
    """Where a list read from NEF came from: the file and its saveframe, and the dataset the
    list names."""

    path: str
    frame: str
    dataset: str = ""


def nef_assignment(label: str) -> tuple[str, str, str, str]:
    """NEF chain code, sequence code, residue name and atom of a label; ``"."`` for each when
    the label is not a residue and an atom (see the module notes)."""
    empty = (".", ".", ".", ".")
    text = str(label).strip()
    parts = split_label(text)
    if parts.resid is None or parts.state is not None or not parts.atom:
        return empty
    # letters before the number that are not a residue name (sc1); other characters are
    # ignored, as `split_label` does (`140.hn)
    pre = re.sub(r"[^A-Za-z]", "", re.match(r"^\D*", text.partition(".")[0]).group(0))
    if pre and parts.resname is None:
        return empty
    atom = parts.atom.upper()
    if not _ATOM.match(atom):
        return empty
    atom = {"HN": "H", "NH": "H"}.get(atom, atom)
    atom = re.sub(r"[*#]$", "%", atom)
    resname = ONE_TO_THREE.get(parts.resname or "", ".")
    return ".", str(parts.resid), resname, atom


def _text(value) -> str:
    if value is None or value is pd.NA:
        return "."
    if isinstance(value, float) and not np.isfinite(value):
        return "."
    return str(value)


def _num(value) -> str:
    """A number as written back exactly (the shortest text that reads as the same float)."""
    if value is None or value is pd.NA:
        return "."
    v = float(value)
    return repr(v) if np.isfinite(v) else "."


def _framecode(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name) or "peaks"


def _spectrum_frame(pl: PeakList, frame: str, dataset: str) -> pynmrstar.Saveframe:
    sf = pynmrstar.Saveframe.from_scratch(f"nef_nmr_spectrum_{frame}", "_nef_nmr_spectrum")
    sf.add_tag("sf_category", "nef_nmr_spectrum")
    sf.add_tag("sf_framecode", f"nef_nmr_spectrum_{frame}")
    sf.add_tag("num_dimensions", str(pl.ndim))
    sf.add_tag("chemical_shift_list", ".")
    sf.add_tag("nmrtools_dataset", dataset or ".")

    dims = pynmrstar.Loop.from_scratch("_nef_spectrum_dimension")
    dims.add_tag(["dimension_id", "axis_unit", "axis_code", "spectrometer_frequency",
                  "spectral_width", "nmrtools_name"])  # fmt: skip
    for i, d in enumerate(pl.dims, start=1):
        dims.add_data([str(i), "ppm", d.nucleus or ".", _num(d.sf), _num(d.sw_ppm), d.name])
    sf.add_loop(dims)

    n = pl.ndim
    tags = ["index", "peak_id", "volume", "height",
            *(f"position_{i}" for i in range(1, n + 1))]  # fmt: skip
    for i in range(1, n + 1):
        tags += [f"chain_code_{i}", f"sequence_code_{i}", f"residue_name_{i}", f"atom_name_{i}"]
    for i in range(1, n + 1):
        tags += [f"nmrtools_label_{i}", f"nmrtools_width_{i}", f"nmrtools_bounds_{i}"]
    tags += ["nmrtools_comment", "nmrtools_status", "nmrtools_fixed"]
    peaks = pynmrstar.Loop.from_scratch("_nef_peak")
    peaks.add_tag(tags)
    for k, rec in enumerate(pl.peaks.to_dict("records"), start=1):
        row = [str(k), _text(rec["peak"]), _num(rec["volume"]), _num(rec["intensity"]),
               *(_num(rec[f"ppm_{i}"]) for i in range(n))]  # fmt: skip
        for i in range(n):
            row += list(nef_assignment(rec[f"label_{i}"]))
        for i in range(n):
            row += [rec[f"label_{i}"] or ".", _num(rec[f"width_{i}"]),
                    _num(rec[f"bounds_{i}"])]  # fmt: skip
        row += [rec["comment"] or ".", _text(rec["status"]),
                "true" if rec["fixed"] else "false"]  # fmt: skip
        peaks.add_data(row)
    sf.add_loop(peaks)
    return sf


def _meta_frame() -> pynmrstar.Saveframe:
    sf = pynmrstar.Saveframe.from_scratch("nef_nmr_meta_data", "_nef_nmr_meta_data")
    for tag, value in (
        ("sf_category", "nef_nmr_meta_data"),
        ("sf_framecode", "nef_nmr_meta_data"),
        ("format_name", "nmr_exchange_format"),
        ("format_version", "1.1"),
        ("program_name", "nmrtools"),
        ("program_version", __version__),
        ("creation_date", datetime.now(UTC).isoformat(timespec="seconds")),
    ):
        sf.add_tag(tag, value)
    return sf


def write_nef_peaklist(pl: PeakList, path: str | Path) -> None:
    """Write ``pl`` as NEF (see the module notes). Into the NEF file it was read from: its
    saveframe replaced, the rest of the file kept; elsewhere: a new file with this list
    alone."""
    path = Path(path)
    src = pl.source if isinstance(pl.source, NefSource) else None
    dataset = src.dataset if src else getattr(getattr(pl.source, "header", None), "dataset", "")
    same = (src is not None and path.exists()
            and os.path.realpath(path) == os.path.realpath(src.path))  # fmt: skip
    entry = None
    if same:
        try:
            entry = _entry_from_text(path.read_text(errors="replace"), path.stem)
        except (ValueError, pynmrstar.exceptions.ParsingError) as exc:
            log.warning("%s: not read again (%s); written with this list alone", path, exc)
    if entry is not None:
        frame = src.frame
        new = _spectrum_frame(pl, frame, dataset)
        frames = list(entry.frame_list)
        names = [f.name for f in frames]
        at = names.index(new.name) if new.name in names else len(frames)
        for f in frames:
            entry.remove_saveframe(f)
        frames[at:at + 1] = [new]
        for f in frames:
            entry.add_saveframe(f)
    else:
        frame = _framecode(pl.name)
        entry = pynmrstar.Entry.from_scratch(_framecode(path.stem))
        entry.add_saveframe(_meta_frame())
        entry.add_saveframe(_spectrum_frame(pl, frame, dataset))
    path.write_text(str(entry))
    pl.source = NefSource(str(path), frame, dataset)
    log.info("%s: %d peaks written (NEF)", path, len(pl.peaks))


def _float(value) -> float:
    return float(value) if str(value) not in _MISSING else float("nan")


def _label_from_assignment(r: dict, i: int) -> str:
    code = str(r.get(f"sequence_code_{i}", "."))
    if code in _MISSING or code.startswith(("@", "#")):
        return ""
    res = THREE_TO_ONE.get(str(r.get(f"residue_name_{i}", ".")).upper(), "")
    atom = str(r.get(f"atom_name_{i}", "."))
    if atom in _MISSING:
        return f"{res}{code}"
    if len(atom) > 1 and atom[-1] in "xy":  # NEF non-stereospecific names
        atom = atom[:-1] + ("1" if atom[-1] == "x" else "2")
    return f"{res}{code}.{atom}"


def read_nef_peaklists(path: str | Path, peaklist: str | None = None) -> list[PeakList]:
    """The peak lists of a NEF file, each with every dimension (`PeakList`). Named ``peaklist``
    (default: the file name without its suffix) when the file holds one list, else that name
    and the saveframe's (``<name>_<frame>``). The ``nmrtools_`` tags are read where present;
    a list from another program reads from the standard tags (labels from the assignment)."""
    path = Path(path)
    prefix = peaklist or path.stem
    entry = _entry_from_text(path.read_text(errors="replace"), prefix)
    frames = entry.get_saveframes_by_category("nef_nmr_spectrum")
    out = []
    for sf in frames:
        frame = sf.name.removeprefix("nef_nmr_spectrum_")
        name = prefix if len(frames) == 1 else f"{prefix}_{frame}"
        dloop = sf.get_loop("_nef_spectrum_dimension")
        drows = [dict(zip(dloop.tags, row, strict=True)) for row in dloop.data]
        drows.sort(key=lambda d: int(d["dimension_id"]))
        dims = []
        for d in drows:
            nucleus = d.get("axis_code", ".")
            nucleus = None if nucleus in _MISSING else nucleus
            sf_mhz = _float(d.get("spectrometer_frequency", "."))
            sw_ppm = _float(d.get("spectral_width", "."))
            dname = d.get("nmrtools_name", ".")
            dims.append(ListDim(nucleus or f"dim{d['dimension_id']}" if dname in _MISSING
                                else dname, nucleus, sf_mhz, sw_ppm * sf_mhz))  # fmt: skip
        n = len(dims)
        try:
            ploop = sf.get_loop("_nef_peak")
            rows = [dict(zip(ploop.tags, row, strict=True)) for row in ploop.data]
        except KeyError:
            rows = []
        records = []
        for r in rows:
            rec = {"peak": r.get("peak_id", "."), "intensity": _float(r.get("height", ".")),
                   "volume": _float(r.get("volume", "."))}  # fmt: skip
            for i in range(1, n + 1):
                written = r.get(f"nmrtools_label_{i}")
                if written is not None:
                    label = "" if written in _MISSING and written != "?" else written
                else:
                    label = _label_from_assignment(r, i)
                rec[f"label_{i - 1}"] = label
                rec[f"ppm_{i - 1}"] = _float(r.get(f"position_{i}", "."))
                rec[f"width_{i - 1}"] = _float(r.get(f"nmrtools_width_{i}", "."))
                rec[f"bounds_{i - 1}"] = _float(r.get(f"nmrtools_bounds_{i}", "."))
            comment = r.get("nmrtools_comment", ".")
            rec["comment"] = "" if comment == "." else comment
            rec["status"] = r.get("nmrtools_status", ".")
            rec["fixed"] = str(r.get("nmrtools_fixed", "false")).lower() == "true"
            records.append(rec)
        peaks = pd.DataFrame(records)
        if len(peaks):
            peaks["peak"] = pd.to_numeric(peaks["peak"].where(~peaks["peak"].isin(_MISSING)),
                                          errors="coerce")  # fmt: skip
            peaks["status"] = pd.to_numeric(peaks["status"].where(
                ~peaks["status"].isin(_MISSING)), errors="coerce")  # fmt: skip
        dataset = sf.get_tag("nmrtools_dataset")
        dataset = dataset[0] if dataset and dataset[0] not in _MISSING else ""
        pl = PeakList(name, tuple(dims), peaks, str(path),
                      source=NefSource(str(path), frame, dataset))  # fmt: skip
        pl.refresh_table()
        out.append(pl)
    return out
