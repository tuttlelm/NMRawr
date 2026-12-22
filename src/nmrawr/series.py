# SPDX-License-Identifier: GPL-3.0-or-later
"""Series: the points of a titration, temperature or pH series in order, each with its dataset,
the peak list the tracker links, a hand list if there is one, and its value (docs/GUI.md,
"Series: the part track review needs first").

A series is its own small TOML file beside the data (``<name>.series.toml``), read with
`read_series` and written with `write_series`; the tracker's project refers to it. Paths are
stored relative to the file when they lie in its folder or below, and the folder it was saved in
is stored too, so a series moved on its own still finds its data.

Values are never guessed silently: `suggest` proposes a value for a file with its source (the
Bruker ``acqus`` temperature, a number in the file name, NMRViewJ ``.par`` concentrations, and
for a time series the Bruker acquisition time from a start time ``t0`` or a table of times,
`TimeTable`), and the caller (the user, in the window) accepts it or not (`Series.accept`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from pathlib import Path, PurePath

log = logging.getLogger(__name__)

__all__ = [
    "FACTORS",
    "SUFFIX",
    "Point",
    "Series",
    "Suggestion",
    "TIME_UNITS",
    "TimeTable",
    "bruker_expno",
    "bruker_zone",
    "from_files",
    "guess_factor",
    "parse_t0",
    "read_time_table",
    "read_series",
    "sample_indices",
    "suggest",
    "value_name",
    "write_series",
]

SUFFIX = ".series.toml"
FORMAT = "nmrawr series"
VERSION = 1
# factor: its unit. "none": the order alone (the tracker's progress in equal steps)
FACTORS: dict[str, str] = {"temperature": "K", "ratio": "", "concentration": "µM", "pH": "",
                           "time": "min", "none": ""}  # fmt: skip
TIME_UNITS: dict[str, float] = {"s": 1.0, "min": 60.0, "h": 3600.0}  # seconds per unit
T0_FORMAT = "%Y-%m-%d %H:%M:%S %z"  # how a series writes its t0
# the tracker's progress by default (docs/GUI.md, "Tracker options")
_PROGRESS = {"temperature": "values", "pH": "values", "ratio": "shared",
             "concentration": "shared", "time": "values", "none": "index"}  # fmt: skip
_FILES = ("dataset", "peaklist", "hand")


@dataclass
class Point:
    """One point of a series. ``name`` is the tracker's key for the point (its ``peaklist``);
    ``dataset``, ``peaklist`` (the list the tracker links) and ``hand`` (a hand list kept with
    the point) are file paths, absolute once read; ``track`` False keeps the point in the
    series (overlays) but out of the track (a repeat, a check, a bad run). ``source`` says where
    the value came from."""

    name: str
    dataset: str | None = None
    peaklist: str | None = None
    hand: str | None = None
    value: float | None = None
    track: bool = True
    source: str = ""
    note: str = ""

    @property
    def file(self) -> str | None:
        """The point's first file (dataset, else peak list, else hand list)."""
        return self.dataset or self.peaklist or self.hand


@dataclass
class Suggestion:
    """A value proposed for a point, with where it came from. ``extra``: what follows the
    number in the file name (``b``, ``fullSW``, ``sum2``), which marks repeats; ``conflict``:
    other sources that say otherwise."""

    value: float
    source: str
    extra: str = ""
    conflict: str = ""

    def describe(self) -> str:
        text = self.source + (f"; then {self.extra!r} in the name" if self.extra else "")
        return text + (f"; but {self.conflict}" if self.conflict else "")


@dataclass
class Series:
    """The points in order (the order is the list's). ``factor`` is one of `FACTORS`."""

    name: str
    points: list[Point] = field(default_factory=list)
    sample: str = ""
    factor: str = "none"
    unit: str | None = None  # None: the factor's own (`FACTORS`); time: s, min or h
    path: Path | None = None  # the file read or last written
    # time: when the exchange (or reaction) started, with its zone ("2026-10-19 09:19:42
    # -0700"; `parse_t0`); the Bruker acquisition times are measured from it
    t0: str = ""

    def __post_init__(self) -> None:
        if self.factor not in FACTORS:
            raise ValueError(f"factor {self.factor!r}: one of {', '.join(FACTORS)}")
        if self.unit is None:
            self.unit = FACTORS[self.factor]
        if self.factor == "time" and self.unit not in TIME_UNITS:
            raise ValueError(f"time unit {self.unit!r}: one of {', '.join(TIME_UNITS)}")
        if self.t0:
            parse_t0(self.t0)  # checked: with a zone

    def set_time_unit(self, unit: str) -> None:
        """Change the unit of a time series, converting the values (the same times)."""
        if self.factor != "time" or unit not in TIME_UNITS:
            raise ValueError(f"time unit {unit!r} for a {self.factor} series")
        scale = TIME_UNITS[self.unit] / TIME_UNITS[unit]
        for p in self.points:
            if p.value is not None:
                p.value = p.value * scale
        self.unit = unit

    def point(self, name: str) -> Point:
        for p in self.points:
            if p.name == name:
                return p
        raise KeyError(name)

    def tracked(self) -> list[Point]:
        """The points in the track, in order."""
        return [p for p in self.points if p.track]

    def default_progress(self) -> str:
        """The tracker's progress for this factor: ``"values"`` (temperature, pH),
        ``"shared"`` (ratio, concentration: estimated) or ``"index"`` (equal steps)."""
        return _PROGRESS[self.factor]

    def progress(self, kind: str | None = None) -> str | list[float]:
        """``track_series``'s ``progress``: ``kind`` (default `default_progress`) as it is, or
        for ``"values"`` the tracked points' values, which must all be finite."""
        kind = kind or self.default_progress()
        if kind != "values":
            return kind
        bad = [p.name for p in self.tracked() if p.value is None or not math.isfinite(p.value)]
        if bad:
            raise ValueError(f"no finite value for {', '.join(bad)}: the progress cannot follow "
                             "the values")  # fmt: skip
        return [float(p.value) for p in self.tracked()]

    def problems(self) -> list[str]:
        """What stops the series being tracked as it is, or should be looked at."""
        out = []
        seen: dict[str, int] = {}
        for p in self.points:
            seen[p.name] = seen.get(p.name, 0) + 1
        dup = [n for n, k in seen.items() if k > 1]
        if dup:
            out.append(f"point names used twice: {', '.join(dup)}")
        tracked = self.tracked()
        if len(tracked) < 2:
            out.append("fewer than two points in the track")
        empty = [p.name for p in tracked if not p.peaklist and not p.dataset]
        if empty:
            out.append(f"no dataset or peak list: {', '.join(empty)}")
        if self.factor == "none":
            return out
        missing = [p.name for p in tracked if p.value is None]
        if missing:
            out.append(f"no value: {', '.join(missing)}")
        by_value: dict[float, list[str]] = {}
        for p in tracked:
            if p.value is not None:
                by_value.setdefault(p.value, []).append(p.name)
        for v, names in by_value.items():
            if len(names) > 1:
                out.append(f"{' and '.join(names)} have the same value ({_number(v)}); only one "
                           "can be in the track")  # fmt: skip
        if self.factor == "time":
            early = [p.name for p in tracked if p.value is not None and p.value <= 0]
            if early:
                out.append(f"at or before t0 (time not positive): {', '.join(early)}")
        values = [p.value for p in tracked if p.value is not None]
        steps = [b - a for a, b in zip(values, values[1:], strict=False)]
        if any(s > 0 for s in steps) and any(s < 0 for s in steps):
            out.append("the points in the track are not in order of value")
        return out

    def missing(self) -> list[tuple[str, str, str]]:
        """Files not found: (point, ``dataset``/``peaklist``/``hand``, path)."""
        return [(p.name, f, getattr(p, f)) for p in self.points for f in _FILES
                if getattr(p, f) and not Path(getattr(p, f)).exists()]  # fmt: skip

    def sort(self) -> None:
        """Order the points by value (no value last; equal values keep their order)."""
        self.points.sort(key=lambda p: (p.value is None, p.value if p.value is not None else 0))

    def sample_points(self, n: int, spacing: str = "log") -> list[int]:
        """Indices of about ``n`` points in the track spaced ``spacing`` (``"log"`` or
        ``"linear"``) along their values, or along their order when the factor is none or a
        value is missing or infinite (`sample_indices`); the first and last always."""
        idx = [i for i, p in enumerate(self.points) if p.track]
        values = [self.points[i].value for i in idx]
        usable = self.factor != "none" and all(v is not None and math.isfinite(v)
                                               for v in values)  # fmt: skip
        x = values if usable else list(range(len(idx)))
        return [idx[i] for i in sample_indices(x, n, spacing)]

    def accept(self, index: int, suggestion: Suggestion) -> None:
        """Take ``suggestion`` as the value of point ``index``."""
        p = self.points[index]
        p.value = suggestion.value
        p.source = suggestion.source

    def suggestions(self, table: TimeTable | None = None) -> list[Suggestion | None]:
        """A suggested value per point (`suggest`, from the point's first file); for a time
        series, from ``table`` and, when ``t0`` is set, the Bruker acquisition times."""
        t0 = parse_t0(self.t0) if self.t0 else None
        return [suggest(p.file, self.factor, unit=self.unit, t0=t0, table=table, name=p.name)
                if p.file or table is not None else None for p in self.points]  # fmt: skip

    def name_points(self) -> None:
        """Name each point with a value after it (`value_name`); a name used twice gets
        `` (2)``, `` (3)`` after it."""
        used: set[str] = set()
        for p in self.points:
            if p.value is None:
                used.add(p.name)
                continue
            base = value_name(p.value, self.factor, self.unit)
            name, n = base, 2
            while name in used:
                name, n = f"{base} ({n})", n + 1
            p.name = name
            used.add(name)


def _number(v: float) -> str:
    return "Inf" if v == math.inf else f"{v:g}"


def sample_indices(x: Sequence[float], n: int, spacing: str = "log") -> list[int]:
    """Indices of ``n`` of the points ``x`` (in order, not decreasing) closest to ``n`` targets
    spaced ``spacing`` from the first value to the last: ``"linear"`` evenly, ``"log"`` evenly
    in the logarithm of the values when all are positive (times), else of the distance from the
    first point plus the smallest step between points (an order counted from 0). Each index is
    used once and they increase, so exactly ``min(n, len(x))`` come back, the first and the
    last among them."""
    if spacing not in ("log", "linear"):
        raise ValueError(f"spacing {spacing!r}: log or linear")
    m = len(x)
    if n >= m:
        return list(range(m))
    if n <= 0:
        return []
    if n == 1:
        return [0]
    xs = [float(v) for v in x]
    if spacing == "linear":
        targets = [xs[0] + (xs[-1] - xs[0]) * k / (n - 1) for k in range(n)]
    else:
        # log of the value itself when all are positive (times after mixing); else of the
        # distance from the first point, plus the smallest step (an order from 0)
        steps = [b - a for a, b in zip(xs, xs[1:], strict=False) if b > a]
        shift = 0.0 if xs[0] > 0 else (min(steps) if steps else 1.0) - xs[0]
        lo, hi = math.log(xs[0] + shift), math.log(xs[-1] + shift)
        targets = [math.exp(lo + (hi - lo) * k / (n - 1)) - shift for k in range(n)]
    out: list[int] = []
    for k, t in enumerate(targets):
        first = out[-1] + 1 if out else 0
        last = m - (n - k)  # leave room for the targets still to come
        if k == n - 1:
            first = last = m - 1
        best = min(range(first, last + 1), key=lambda i: (abs(xs[i] - t), i))
        out.append(best)
    return out


def value_name(value: float, factor: str, unit: str | None = None) -> str:
    """A short point name from its value: ``283K``, ``2``, ``Inf``, ``50 µM``, ``pH 6.5``."""
    unit = FACTORS.get(factor, "") if unit is None else unit
    text = _number(value)
    if factor == "pH":
        return f"pH {text}"
    if factor == "temperature" and unit == "K":
        return f"{text}K"
    return f"{text} {unit}" if unit else text


def from_files(files: Sequence[str | Path], factor: str = "none", name: str = "",
               sample: str = "") -> Series:  # fmt: skip
    """A series of the datasets ``files``, in the order given, each point named by its file
    name (made unique). Values are left empty: see `Series.suggestions`."""
    points, used = [], set()
    for f in files:
        base = Path(f).stem
        n, nm = 2, base
        while nm in used:
            nm, n = f"{base} ({n})", n + 1
        used.add(nm)
        points.append(Point(nm, dataset=os.path.abspath(f)))
    return Series(name or "series", points, sample, factor)


# ---------------------------------------------------------------------- suggestions

_SEP = r"(?<![A-Za-z0-9.])"  # a number in a name starts after a separator, not inside a word
_NUM = r"(\d+(?:[p.]\d+)?)"
_TRAIL = r"([A-Za-z0-9]*)"


def _num(text: str) -> float:
    return math.inf if text.lower() == "inf" else float(text.replace("p", "."))


def bruker_expno(path: str | Path) -> tuple[Path, int] | None:
    """The Bruker experiment a dataset ``..._N`` was made from, when the folder ``N`` sits
    beside it: (the dataset folder holding the expnos, N)."""
    path = Path(path)
    m = re.search(r"_(\d+)$", path.stem)
    if not m or not (path.parent / m.group(1)).is_dir():
        return None
    return path.parent, int(m.group(1))


def _acqus_te(path: Path) -> tuple[float, str] | None:
    """The set temperature of the Bruker experiment a dataset ``..._N`` was made from: folder
    ``N`` beside it with an ``acqus``."""
    m = re.search(r"_(\d+)$", path.stem)
    if not m:
        return None
    acqus = path.parent / m.group(1) / "acqus"
    try:
        text = acqus.read_text(errors="replace")
    except OSError:
        return None
    te = re.search(r"^##\$TE=\s*([-+0-9.eE]+)", text, re.M)
    if not te:
        return None
    return float(te.group(1)), f"acqus TE {te.group(1)} (expno {m.group(1)})"


def _from_name(stem: str, factor: str) -> tuple[float, str, str] | None:
    """(value, source, extra) from a number in a file name, or None."""
    if factor == "temperature":
        m = re.search(_SEP + _NUM + r"K" + _TRAIL, stem)
        if m:
            return _num(m.group(1)), f"file name {m.group(1)}K", m.group(2)
    elif factor == "ratio":
        m = re.search(r"[Rr]atio[_-]?(\d+(?:[p.]\d+)?|[Ii]nf)" + _TRAIL, stem)
        if m:
            return _num(m.group(1)), f"file name Ratio{m.group(1)}", m.group(2)
    elif factor == "concentration":
        m = re.search(_SEP + _NUM + r"_?(uM|µM|mM)" + _TRAIL, stem)
        if m:
            scale = 1000.0 if m.group(2) == "mM" else 1.0
            return (_num(m.group(1)) * scale, f"file name {m.group(1)}{m.group(2)}",
                    m.group(3))  # fmt: skip
    elif factor == "pH":
        m = re.search(r"pH[_-]?" + _NUM + _TRAIL, stem)
        if m:
            return _num(m.group(1)), f"file name pH{m.group(1)}", m.group(2)
    return None


def _from_par(path: Path, factor: str) -> tuple[float, str] | None:
    """A ratio (ligcon / protcon) or concentration (ligcon) from NMRViewJ ``.par``
    properties."""
    if factor not in ("ratio", "concentration"):
        return None
    par = path.with_suffix(".par")
    if not par.exists():
        return None
    from nmrawr.io.nmrview import read_par  # the io package is heavier than this module

    try:
        props = read_par(par)["properties"]
    except (OSError, ValueError):
        return None
    try:
        lig = float(props["ligcon"])
        if factor == "concentration":
            return lig, f".par ligcon {props['ligcon']}"
        prot = float(props["protcon"])
    except (KeyError, ValueError):
        return None
    if prot <= 0:
        return None
    return lig / prot, f".par ligcon {props['ligcon']} / protcon {props['protcon']}"


def _same(a: float, b: float, factor: str) -> bool:
    if math.isinf(a) or math.isinf(b):
        return a == b
    if factor == "time":  # seconds: within a second, or 0.1 %
        return abs(a - b) <= max(1.0, 1e-3 * max(abs(a), abs(b)))
    tol = 0.5 if factor == "temperature" else 1e-3 * max(abs(a), abs(b), 1e-12)
    return abs(a - b) <= tol


# ---------------------------------------------------------------------- times


def parse_t0(text: str, zone: tzinfo | None = None) -> datetime:
    """A start time: ``2026-10-19 09:19:42 -0700`` (seconds and zone optional; ISO 8601 such
    as ``2026-10-19T09:19:42-07:00`` too). Without a zone in the text, ``zone`` is taken;
    without either, ValueError (the Bruker audit trail's times carry a zone, and an HDX series
    may run across a change of summer time)."""
    s = " ".join(text.split())
    when = None
    try:
        when = datetime.fromisoformat(s)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S %z", "%Y-%m-%d %H:%M %z", "%Y-%m-%d %H:%M:%S.%f %z"):
            try:
                when = datetime.strptime(s, fmt)
                break
            except ValueError:
                continue
    if when is None:
        raise ValueError(f"t0 {text!r}: not a time such as 2026-10-19 09:19:42 -0700")
    if when.tzinfo is None:
        if zone is None:
            raise ValueError(f"t0 {text!r}: no time zone (such as -0700)")
        when = when.replace(tzinfo=zone)
    return when


def format_t0(when: datetime) -> str:
    """``when`` as a series writes its t0 (`T0_FORMAT`)."""
    return when.strftime(T0_FORMAT)


def bruker_zone(paths: Sequence[str | Path]) -> tzinfo | None:
    """The time zone of the first Bruker experiment among ``paths`` (datasets ``..._N``) whose
    audit trail says when its acquisition ended: for a start time typed without a zone, the
    zone the spectrometer kept then."""
    from nmrawr import hdx  # pandas and scipy: heavier than this module

    found = sorted((e for e in map(bruker_expno, paths) if e is not None), key=lambda e: e[1])
    for folder, expno in found:
        try:
            audit = (folder / str(expno) / "audita.txt").read_text(errors="replace")
        except OSError:
            continue
        entries = hdx._AUDIT_ENTRY.findall(audit)
        if entries:
            return hdx._parse_time(entries[-1][0]).tzinfo
    return None


def _bruker_time(path: Path, t0: datetime) -> tuple[float, str, str] | None:
    """(seconds from ``t0``, source, extra) of the Bruker experiment of dataset ``path``: the
    middle of its recorded scans (`nmrawr.hdx.read_bruker_times`)."""
    found = bruker_expno(path)
    if found is None:
        return None
    folder, expno = found
    from nmrawr import hdx  # pandas and scipy: heavier than this module

    try:
        row = hdx.read_bruker_times(folder, t0, expnos=[expno]).iloc[0]
    except (OSError, ValueError) as exc:
        log.debug("%s: no acquisition time (%s)", path.name, exc)
        return None
    source = (f"acqus and audit trail, middle of the scans {row['mid']:%Y-%m-%d %H:%M:%S} "
              f"(expno {expno}), from t0 {format_t0(t0)}")  # fmt: skip
    return float(row["t"]), source, "aborted" if row["aborted"] else ""


@dataclass
class TimeTable:
    """Times read from a table (`read_time_table`): ``times`` in seconds by key, the key an
    expno (``key == "expno"``, matched with the dataset's ``..._N``) or a name (matched with
    the dataset's file name, with or without its suffix, or the point's name). ``source``
    names the table and column."""

    times: dict[str, float]
    key: str
    source: str

    def lookup(self, path: str | Path | None, name: str = "") -> tuple[float, str] | None:
        """(seconds, source) for a point (its first file ``path`` and its ``name``)."""
        if self.key == "expno":
            found = bruker_expno(path) if path else None
            if found is None:
                m = re.search(r"_(\d+)$", Path(path).stem) if path else None
                keys = [m.group(1)] if m else []
            else:
                keys = [str(found[1])]
        else:
            keys = [Path(path).name, Path(path).stem] if path else []
            keys.append(name)
        for k in keys:
            if k in self.times:
                return self.times[k], f"{self.source} ({self.key} {k})"
        return None


def table_columns(path: str | Path) -> list[str]:
    """The column names of a table of times (CSV, or tab separated)."""
    import pandas as pd  # heavier than this module

    return [str(c) for c in pd.read_csv(path, sep=None, engine="python", nrows=0).columns]


def guess_time_columns(columns: Sequence[str]) -> tuple[str | None, str | None, str]:
    """(key column, time column, unit) a table's column names suggest: the key ``expno``,
    else ``dataset``, ``file``, ``name`` or ``point``; the time ``t`` (seconds, as
    `nmrawr.hdx.read_bruker_times` writes it), else a column named for time, its unit from the
    name (``time_min``, ``t (h)``; seconds otherwise)."""
    low = {c.lower().strip(): c for c in columns}
    key = next((low[k] for k in ("expno", "dataset", "file", "name", "point") if k in low), None)
    col = low.get("t")
    unit = "s"
    if col is None:
        col = next((c for c in columns if re.match(r"(?i)\s*(t|time)(?![a-z])", c)), None)
    if col is not None:
        m = re.search(r"(?i)(?:[_ (\[])(s|sec|min|h|hr|hours?)\)?\]?\s*$", col)
        if m:
            unit = {"sec": "s", "hr": "h", "hour": "h", "hours": "h"}.get(m.group(1).lower(),
                                                                         m.group(1).lower())
    return key, col, unit


def read_time_table(path: str | Path, key: str, column: str, unit: str = "s") -> TimeTable:
    """Times from a table (CSV, or tab separated): column ``key`` names the point (an expno
    when it is called ``expno``; else a dataset's file name or a point name) and column
    ``column`` its time in ``unit`` (`TIME_UNITS`). A key given twice with different times is
    left out (ambiguous) and logged; rows without a time are skipped."""
    import pandas as pd  # heavier than this module

    if unit not in TIME_UNITS:
        raise ValueError(f"time unit {unit!r}: one of {', '.join(TIME_UNITS)}")
    path = Path(path)
    df = pd.read_csv(path, sep=None, engine="python")
    for c in (key, column):
        if c not in df.columns:
            names = ", ".join(map(str, df.columns))
            raise ValueError(f"{path.name}: no column {c!r} (columns: {names})")
    times: dict[str, float] = {}
    twice: set[str] = set()
    for k, v in zip(df[key], pd.to_numeric(df[column], errors="coerce"), strict=True):
        if pd.isna(k) or pd.isna(v):
            continue
        k = str(int(k)) if isinstance(k, float) and float(k).is_integer() else str(k).strip()
        seconds = float(v) * TIME_UNITS[unit]
        if k in times and not _same(times[k], seconds, "time"):
            twice.add(k)
        times.setdefault(k, seconds)
    for k in twice:
        del times[k]
    if twice:
        log.warning("%s: %s given different times; left out: %s", path.name, key,
                    ", ".join(sorted(twice)))  # fmt: skip
    kind = "expno" if key.lower().strip() == "expno" else key
    return TimeTable(times, kind, f"table {path.name}, {column}")


def guess_factor(series: Series) -> str:
    """The factor most of the points' files suggest a value for, among those whose suggested
    values differ (a temperature the same at every point is not what the series changes); a
    run of Bruker experiments that differ in no factor is taken for a time series (its values
    need a start time or a table). ``"none"`` when nothing fits."""
    files = [p.file for p in series.points if p.file]
    best, count = "none", 0
    for f in ("temperature", "ratio", "concentration", "pH"):
        found = [g for g in (suggest(x, f) for x in files) if g is not None]
        if len({g.value for g in found}) > 1 and len(found) > count:
            best, count = f, len(found)
    if best == "none" and sum(bruker_expno(x) is not None for x in files) >= 3:
        best = "time"
    return best


def suggest(path: str | Path | None, factor: str, *, unit: str | None = None,
            t0: datetime | None = None, table: TimeTable | None = None,
            name: str = "") -> Suggestion | None:  # fmt: skip
    """A value for the file ``path`` in a series of ``factor``, or None. Sources, first found
    first: the Bruker ``acqus`` set temperature (``TE``, rounded to 0.1 K) when the file is
    ``..._N`` with a folder ``N`` beside it; a number in the file name (``283K``,
    ``Ratio0p567``, ``RatioInf``, ``50uM``, ``pH6p5``); NMRViewJ ``.par`` properties
    (``ligcon``, ``protcon``). Other sources that say otherwise are named in ``conflict``.

    Time (in ``unit``, default `FACTORS`): ``table`` (`TimeTable`, chosen by the user, so
    first), then with ``t0`` the Bruker acquisition time (`nmrawr.hdx.read_bruker_times`: the
    middle of the recorded scans, after ``t0``); ``extra`` says "aborted" when the audit trail
    does."""
    if factor == "time":
        return _suggest_time(path, unit or FACTORS["time"], t0, table, name)
    if path is None:
        return None
    path = Path(path)
    found: list[Suggestion] = []
    if factor == "temperature":
        te = _acqus_te(path)
        if te:
            found.append(Suggestion(round(te[0], 1), te[1]))
    named = _from_name(path.stem, factor)
    if named:
        found.append(Suggestion(named[0], named[1], named[2]))
    par = _from_par(path, factor)
    if par:
        found.append(Suggestion(par[0], par[1]))
    if not found:
        return None
    first = found[0]
    if named and first.source != named[1]:
        first.extra = named[2]
    others = [s.source for s in found[1:] if not _same(s.value, first.value, factor)]
    first.conflict = "; ".join(others)
    return first


def _suggest_time(path, unit: str, t0: datetime | None, table: TimeTable | None,
                  name: str) -> Suggestion | None:  # fmt: skip
    if unit not in TIME_UNITS:
        raise ValueError(f"time unit {unit!r}: one of {', '.join(TIME_UNITS)}")
    found: list[tuple[float, str, str]] = []  # seconds, source, extra
    if table is not None:
        got = table.lookup(path, name)
        if got:
            found.append((got[0], got[1], ""))
    if t0 is not None and path is not None:
        got = _bruker_time(Path(path), t0)
        if got:
            found.append(got)
    if not found:
        return None
    seconds, source, extra = found[0]
    extra = extra or next((x for _, _, x in found[1:] if x), "")
    others = [f"{s} says {_number(v / TIME_UNITS[unit])} {unit}" for v, s, _ in found[1:]
              if not _same(v, seconds, "time")]  # fmt: skip
    return Suggestion(seconds / TIME_UNITS[unit], source, extra, "; ".join(others))


# ---------------------------------------------------------------------- files


def _stored(path: str, folder: Path) -> str:
    p = Path(os.path.abspath(path))
    try:
        return p.relative_to(folder).as_posix()
    except ValueError:
        return p.as_posix()


def _string(s: str) -> str:
    # JSON's escapes are all valid in a TOML basic string
    return json.dumps(s, ensure_ascii=False)


def _float(v: float) -> str:
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return repr(float(v))


def write_series(series: Series, path: str | Path) -> Path:
    """Write ``series`` to ``path`` (`SUFFIX` added when it has no suffix) as TOML."""
    path = Path(path)
    if not path.suffix:
        path = path.with_name(path.name + SUFFIX)
    folder = Path(os.path.abspath(path)).parent
    lines = ["# NMRawr series (docs/GUI.md, \"Series\")",
             f"format = {_string(FORMAT)}", f"version = {VERSION}",
             f"name = {_string(series.name)}", f"sample = {_string(series.sample)}",
             f"factor = {_string(series.factor)}", f"unit = {_string(series.unit or '')}",
             f"folder = {_string(folder.as_posix())}"]  # fmt: skip
    if series.t0:
        lines.append(f"t0 = {_string(series.t0)}")
    for p in series.points:
        lines += ["", "[[point]]", f"name = {_string(p.name)}"]
        for f in _FILES:
            if getattr(p, f):
                lines.append(f"{f} = {_string(_stored(getattr(p, f), folder))}")
        if p.value is not None:
            lines.append(f"value = {_float(p.value)}")
        if not p.track:
            lines.append("track = false")
        for key in ("source", "note"):
            if getattr(p, key):
                lines.append(f"{key} = {_string(getattr(p, key))}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    series.path = path
    log.info("series saved: %s (%d points)", path, len(series.points))
    return path


def _found(stored: str, folder: Path, saved_in: Path | None) -> str:
    """The absolute path of ``stored``: as it is when absolute; else against the file's folder
    now, or the folder it was saved in if only there; else against the folder now (missing)."""
    p = PurePath(stored)
    if p.is_absolute():
        return str(Path(p))
    here = folder / p
    if not here.exists() and saved_in is not None and (saved_in / p).exists():
        return os.path.abspath(saved_in / p)
    return os.path.abspath(here)


def read_series(path: str | Path) -> Series:
    """Read a series file (`write_series`). Unknown keys are logged and skipped; files not
    found are kept, and listed by `Series.missing`."""
    path = Path(path)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path}: not an NMRawr series (format {data.get('format')!r})")
    folder = Path(os.path.abspath(path)).parent
    saved_in = Path(data["folder"]) if isinstance(data.get("folder"), str) else None
    known = {"name", "value", "track", "source", "note", *_FILES}
    points = []
    for i, d in enumerate(data.get("point", []), 1):
        unknown = sorted(set(d) - known)
        if unknown:
            log.info("series %s, point %d: skipped %s", path.name, i, ", ".join(unknown))
        if "name" not in d:
            raise ValueError(f"{path}: point {i} has no name")
        files = {f: _found(d[f], folder, saved_in) for f in _FILES if d.get(f)}
        value = d.get("value")
        points.append(Point(str(d["name"]), value=None if value is None else float(value),
                            track=bool(d.get("track", True)), source=str(d.get("source", "")),
                            note=str(d.get("note", "")), **files))  # fmt: skip
    series = Series(str(data.get("name", path.name.removesuffix(SUFFIX))), points,
                    str(data.get("sample", "")), str(data.get("factor", "none")),
                    data.get("unit"), path, str(data.get("t0", "")))  # fmt: skip
    for name, f, p in series.missing():
        log.warning("series %s: %s's %s not found (%s)", path.name, name, f, p)
    return series
