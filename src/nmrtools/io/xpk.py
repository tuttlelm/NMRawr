# SPDX-License-Identifier: GPL-3.0-or-later
"""NMRViewJ ``.xpk`` peak lists.

An ``.xpk`` file starts with a header::

    label dataset sw sf [condition]
    HN 15N                      <- one name per dimension
    283K.nv                     <- dataset
    3863.50463867 2311.60400391 <- sweep widths (Hz)
    600.132995605 60.8180007935 <- spectrometer frequencies (MHz)
    [condition line, present when "condition" is in the first line]
    HN.L HN.P HN.W HN.B HN.E HN.J HN.U 15N.L ... vol int stat comment flag0 ...

and then one line per peak: the peak number followed by one field per column. Fields in curly
braces (labels, ``.J``, ``.U``, comment) may be empty or contain spaces.

The reader finds the column line by its first field (``<first dimension>.L``) instead of
assuming a fixed number of header lines.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nmrtools import peaks as pk
from nmrtools._deprecation import renamed_kwargs
from nmrtools.peaklists import ListDim, PeakList
from nmrtools.spectrum import infer_nuclei

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"\{[^}]*\}|\S+")
_DIM_FIELDS = ("L", "P", "W", "B", "E", "J", "U")


@dataclass
class XpkHeader:
    """The header of an ``.xpk`` file."""

    dims: list[str]
    dataset: str = ""
    sw: list[float] = field(default_factory=list)
    sf: list[float] = field(default_factory=list)
    condition: str | None = None
    columns: list[str] = field(default_factory=list)


@dataclass
class XpkFile:
    """A parsed ``.xpk`` file: its header, the raw fields (strings, braces removed) and the
    peak table."""

    header: XpkHeader
    raw: pd.DataFrame
    table: pd.DataFrame


def _is_proton(dim: str) -> bool:
    return dim.upper().lstrip("0123456789").startswith("H")


def choose_dims(
    dims: list[str], h_dim: str | None = None, x_dim: str | None = None
) -> tuple[str, str]:
    """The proton and heteronucleus dimension names to use from a list's dimensions.

    By default the proton dimension is the first whose name starts with H after any isotope
    number (``HN``, ``1H``, ``H``), and the heteronucleus is the first N dimension (``15N``,
    ``N``), else the first other dimension.
    """
    if h_dim is None:
        protons = [d for d in dims if _is_proton(d)]
        if not protons:
            raise ValueError(f"no proton dimension among {dims}; pass h_dim")
        h_dim = protons[0]
    if x_dim is None:
        others = [d for d in dims if d != h_dim and not _is_proton(d)]
        nitrogen = [d for d in others if d.upper().lstrip("0123456789").startswith("N")]
        if not (nitrogen or others):
            raise ValueError(f"no heteronucleus dimension among {dims}; pass x_dim")
        x_dim = (nitrogen or others)[0]
    for d in (h_dim, x_dim):
        if d not in dims:
            raise ValueError(f"dimension {d!r} not in {dims}")
    return h_dim, x_dim


def _split(line: str) -> list[str]:
    return [t[1:-1] if t.startswith("{") else t for t in _TOKEN.findall(line)]


def parse_xpk(path: str | Path) -> tuple[XpkHeader, pd.DataFrame]:
    """The header and raw fields (strings, braces removed; peak number in ``pk``) of an
    ``.xpk`` file, every dimension kept."""
    path = Path(path)
    lines = path.read_text().splitlines()
    if len(lines) < 2:
        raise ValueError(f"{path}: too short to be an .xpk file")
    keys = lines[0].split()
    dims = lines[1].split()
    first_col = f"{dims[0]}.L"
    try:
        col_line = next(i for i, ln in enumerate(lines) if ln.split()[:1] == [first_col])
    except StopIteration:
        raise ValueError(f"{path}: no column line starting with {first_col!r}") from None
    meta = lines[2:col_line]

    def _floats(i: int) -> list[float]:
        try:
            return [float(v) for v in meta[i].split()]
        except (IndexError, ValueError):
            return []

    header = XpkHeader(
        dims=dims,
        dataset=meta[0].strip() if meta else "",
        sw=_floats(1),
        sf=_floats(2),
        condition=(meta[3].strip() if len(meta) > 3 else "") if "condition" in keys else None,
        columns=lines[col_line].split(),
    )
    ncol = len(header.columns)
    rows = []
    for n, line in enumerate(lines[col_line + 1 :], start=col_line + 2):
        if not line.strip():
            continue
        fields = _split(line)
        if len(fields) != ncol + 1:
            raise ValueError(f"{path}, line {n}: {len(fields)} fields, expected {ncol + 1}")
        rows.append(fields)
    raw = pd.DataFrame(rows, columns=["pk", *header.columns], dtype=object)
    return header, raw


@renamed_kwargs(sample="peaklist")
def read_xpk_file(
    path: str | Path,
    peaklist: str | None = None,
    h_dim: str | None = None,
    x_dim: str | None = None,
) -> XpkFile:
    """Read an ``.xpk`` file into its header, raw fields and peak table.

    ``peaklist`` (the list's name) defaults to the file name without its suffix. ``h_dim`` and
    ``x_dim`` choose the dimensions for a list with more than two (see `choose_dims`).
    """
    path = Path(path)
    header, raw = parse_xpk(path)
    return XpkFile(header=header, raw=raw,
                   table=xpk_table(header, raw, peaklist if peaklist is not None else path.stem,
                                   h_dim, x_dim))  # fmt: skip


def xpk_table(
    header: XpkHeader,
    raw: pd.DataFrame,
    peaklist: str,
    h_dim: str | None = None,
    x_dim: str | None = None,
) -> pd.DataFrame:
    """The peak table of an ``.xpk`` file's fields (`parse_xpk`), with the proton and
    heteronucleus dimensions chosen by `choose_dims`."""
    dims = header.dims
    h, x = choose_dims(dims, h_dim, x_dim)

    def _num(col: str) -> pd.Series:
        if col not in raw.columns:
            return pd.Series(np.nan, index=raw.index)
        return pd.to_numeric(raw[col], errors="coerce")

    def _text(col: str) -> pd.Series:
        return raw[col] if col in raw.columns else pd.Series("", index=raw.index)

    # the heteronucleus spectral width in ppm (the folding period), from the header. The header
    # describes the dataset it names, which is often not the list's spectrum (lists are copied
    # and their peaks moved by hand without updating it); within a series the width is usually
    # the same. The dataset name itself is never used to find the spectrum.
    xi = dims.index(x)
    sw_x = (header.sw[xi] / header.sf[xi]
            if len(header.sw) == len(dims) and len(header.sf) == len(dims) and header.sf[xi]
            else np.nan)  # fmt: skip

    return pk.make_table(
        pd.DataFrame(
            {
                "peaklist": peaklist,
                "peak": pd.to_numeric(raw["pk"], errors="coerce"),
                "ppm_h": _num(f"{h}.P"),
                "ppm_x": _num(f"{x}.P"),
                "nucleus_x": pk.normalize_nucleus(x),
                "sw_x": sw_x,
                "label_h_raw": _text(f"{h}.L"),
                "label_x_raw": _text(f"{x}.L"),
                "width_h": _num(f"{h}.W"),
                "width_x": _num(f"{x}.W"),
                "volume": _num("vol"),
                "intensity": _num("int"),
                "status": _num("stat"),
                "comment": _text("comment"),
            }
        )
    )


@renamed_kwargs(sample="peaklist")
def read_xpk(
    path: str | Path,
    peaklist: str | None = None,
    h_dim: str | None = None,
    x_dim: str | None = None,
) -> pd.DataFrame:
    """Read an ``.xpk`` file into a peak table (see `read_xpk_file`)."""
    return read_xpk_file(path, peaklist, h_dim, x_dim).table


def read_xpk_peaklist(path: str | Path, peaklist: str | None = None) -> PeakList:
    """Read an ``.xpk`` file with every dimension (`nmrtools.peaklists.PeakList`). Nuclei come
    from the dimension names, else from the spectrometer frequencies in the header. The peak
    table is made as `read_xpk_file` makes it (None for a list without a proton and a
    heteronucleus dimension)."""
    path = Path(path)
    name = peaklist if peaklist is not None else path.stem
    header, raw = parse_xpk(path)
    dims = header.dims
    whole = len(header.sw) == len(dims) and len(header.sf) == len(dims)
    sfs = header.sf if whole else [float("nan")] * len(dims)
    sws = header.sw if whole else [float("nan")] * len(dims)
    nuclei = infer_nuclei(dims, sfs)
    list_dims = tuple(ListDim(d, n, float(sf), float(sw))
                      for d, n, sf, sw in zip(dims, nuclei, sfs, sws, strict=True))  # fmt: skip

    def col(name_: str, text: bool = False) -> pd.Series:
        if name_ not in raw.columns:
            return pd.Series("" if text else np.nan, index=raw.index)
        return raw[name_] if text else pd.to_numeric(raw[name_], errors="coerce")

    peaks = {"peak": col("pk")}
    for i, d in enumerate(dims):
        peaks[f"label_{i}"] = col(f"{d}.L", text=True)
        peaks[f"ppm_{i}"] = col(f"{d}.P")
        peaks[f"width_{i}"] = col(f"{d}.W")
        peaks[f"bounds_{i}"] = col(f"{d}.B")
    peaks.update(intensity=col("int"), volume=col("vol"), status=col("stat"),
                 comment=col("comment", text=True))  # fmt: skip
    try:
        table = xpk_table(header, raw, name)
    except ValueError as exc:
        log.info("%s: no peak table (%s)", path.name, exc)
        table = None
    return PeakList(name, list_dims, pd.DataFrame(peaks), str(path), table,
                    XpkFile(header, raw, table))  # fmt: skip


def _same(raw: object, value: object) -> bool:
    """Whether a raw field (a string as read) holds ``value`` (a number, or text)."""
    if raw is None:
        return False
    if isinstance(value, str):
        return str(raw) == value
    try:
        a = float(str(raw))
    except ValueError:
        return False
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return np.isnan(a)
    return a == float(value)


def write_xpk_peaklist(pl: PeakList, path: str | Path) -> None:
    """Write a peak list with all its dimensions as an ``.xpk`` file (library item 10 of
    docs/GUI.md: the round trip).

    A list read from ``.xpk`` keeps its header, columns and every field of each peak as read
    where its value is unchanged: couplings, bounds, user fields and flags, and the shifts,
    widths, labels, heights and comments not edited, in their original text. Edited values are
    written new; new peaks get NMRViewJ's defaults for the fields the list does not hold. A
    list from another format gets a header from its dimensions."""
    src = pl.source if isinstance(pl.source, XpkFile) else None
    if src is not None and len(src.header.dims) == pl.ndim:
        header = src.header
        raw = {int(r["pk"]): r for _, r in src.raw.iterrows() if str(r["pk"]).lstrip("-").isdigit()}
    else:
        names = [d.name for d in pl.dims]
        if len(set(names)) != len(names):
            names = [f"{d.nucleus or 'X'}{i + 1}" for i, d in enumerate(pl.dims)]
        sw = [d.sw if np.isfinite(d.sw) else 0.0 for d in pl.dims]
        sf = [d.sf if np.isfinite(d.sf) else 0.0 for d in pl.dims]
        header = XpkHeader(dims=names, dataset="", sw=sw, sf=sf)
        raw = {}
    columns = header.columns or [
        *(f"{d}.{f}" for d in header.dims for f in _DIM_FIELDS), "vol", "int", "stat",
        "comment", "flag0",
    ]  # fmt: skip
    braced = {c for c in columns if c.endswith((".L", ".J", ".U")) or c == "comment"}
    defaults = {"B": "0.0", "E": "++", "J": "0.0", "U": "", "W": "0.0", "P": "0.0", "L": ""}

    out = [
        "label dataset sw sf" + (" condition" if header.condition is not None else ""),
        " ".join(header.dims),
        header.dataset,
        " ".join(f"{v}" for v in header.sw),
        " ".join(f"{v}" for v in header.sf),
    ]
    if header.condition is not None:
        out.append(header.condition)
    out.append(" ".join(columns))

    def number(value, fmt: str, missing: str) -> str:
        if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
            return missing
        return format(float(value), fmt)

    for row in pl.peaks.itertuples(index=False):
        rec = row._asdict()
        old = raw.get(int(rec["peak"]))
        values: dict[str, object] = {}
        for i, d in enumerate(header.dims):
            values[f"{d}.L"] = rec[f"label_{i}"]
            values[f"{d}.P"] = rec[f"ppm_{i}"]
            values[f"{d}.W"] = rec[f"width_{i}"]
            values[f"{d}.B"] = rec[f"bounds_{i}"]
        values.update({"vol": rec["volume"], "int": rec["intensity"], "stat": rec["status"],
                       "comment": rec["comment"]})  # fmt: skip
        fields = []
        for c in columns:
            if old is not None and c in old.index and (c not in values or _same(old[c], values[c])):
                v = old[c]  # as read
            elif c in values:
                suffix = c.rsplit(".", 1)[-1]
                if c.endswith((".L",)) or c == "comment":
                    v = values[c] or ""
                elif suffix in ("P", "W", "B"):
                    v = number(values[c], ".5f", "0.0")
                elif c == "stat":
                    v = number(values[c], ".0f", "0")
                else:
                    v = number(values[c], "g", "0.0")
            else:
                suffix = c.rsplit(".", 1)[-1] if "." in c else ""
                v = defaults.get(suffix, "0")
            fields.append(_fmt_field(v, c in braced))
        out.append(f"{rec['peak']} " + " ".join(fields))
    Path(path).write_text("\n".join(out) + "\n")
    log.info("%s: %d peaks written", path, len(pl.peaks))


def _fmt_field(value: object, braced: bool) -> str:
    text = "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    return "{" + text + "}" if braced else text


def write_xpk(
    table: pd.DataFrame,
    path: str | Path,
    header: XpkHeader,
    h_dim: str | None = None,
    x_dim: str | None = None,
    use_normalised_labels: bool = False,
) -> None:
    """Write one peak list's table as an ``.xpk`` file with the given header.

    Labels, shifts, widths, volume, intensity, status and comment come from the table. The
    other fields (``.B``, ``.E``, ``.J``, ``.U``, flags) are written with NMRViewJ's defaults.
    For a heteronucleus label the raw label is used when present, else one made from the
    residue number. With ``use_normalised_labels`` the proton label is the normalised label
    instead of the raw one.
    """
    table = pk.peaklist_column(table)
    if table["peaklist"].nunique() > 1:
        raise ValueError("write_xpk writes one peak list; select its rows first")
    h, x = choose_dims(header.dims, h_dim, x_dim)
    columns = header.columns or [
        *(f"{d}.{f}" for d in header.dims for f in _DIM_FIELDS),
        "vol",
        "int",
        "stat",
        "comment",
        "flag0",
    ]
    braced = {c for c in columns if c.endswith((".L", ".J", ".U")) or c == "comment"}
    defaults = {"B": "0.0", "E": "++", "J": "0.0", "U": "", "W": "0.0", "P": "0.0", "L": ""}

    out = [
        "label dataset sw sf" + (" condition" if header.condition is not None else ""),
        " ".join(header.dims),
        header.dataset,
        " ".join(f"{v}" for v in header.sw),
        " ".join(f"{v}" for v in header.sf),
    ]
    if header.condition is not None:
        out.append(header.condition)
    out.append(" ".join(columns))

    for n, row in enumerate(table.itertuples(index=False)):
        rec = row._asdict()
        peak_no = rec["peak"] if pd.notna(rec["peak"]) else n
        values: dict[str, object] = {}
        if use_normalised_labels or not rec["label_h_raw"]:
            h_label = rec["label"] or ""
        else:
            h_label = rec["label_h_raw"]
        x_label = rec["label_x_raw"] or (
            pk.format_label(rec["resid"], pk.bonded_x_atom(rec["atom"]), rec["state"])
            if rec["label"]
            else ""
        )
        values[f"{h}.L"], values[f"{x}.L"] = h_label, x_label
        values[f"{h}.P"], values[f"{x}.P"] = f"{rec['ppm_h']:.5f}", f"{rec['ppm_x']:.5f}"
        for d, w in ((h, "width_h"), (x, "width_x")):
            if pd.notna(rec[w]):
                values[f"{d}.W"] = f"{rec[w]:.5f}"
        values["vol"] = f"{rec['volume']}" if pd.notna(rec["volume"]) else "0.0"
        values["int"] = f"{rec['intensity']}" if pd.notna(rec["intensity"]) else "0.0"
        values["stat"] = str(int(rec["status"])) if pd.notna(rec["status"]) else "0"
        values["comment"] = rec["comment"] or ""
        fields = []
        for c in columns:
            if c in values:
                v = values[c]
            else:
                suffix = c.rsplit(".", 1)[-1] if "." in c else ""
                v = defaults.get(suffix, "0")
            fields.append(_fmt_field(v, c in braced))
        out.append(f"{peak_no} " + " ".join(fields))
    Path(path).write_text("\n".join(out) + "\n")
