# SPDX-License-Identifier: GPL-3.0-or-later
"""Series: the points of a titration, temperature or pH series in order, each with its dataset,
the peak list the tracker links, a hand list if there is one, and its value (docs/GUI.md,
"Series: the part track review needs first").

A series is its own small TOML file beside the data (``<name>.series.toml``), read with
`read_series` and written with `write_series`; the tracker's project refers to it. Paths are
stored relative to the file when they lie in its folder or below, and the folder it was saved in
is stored too, so a series moved on its own still finds its data.

Values are never guessed silently: `suggest` proposes a value for a file with its source (the
Bruker ``acqus`` temperature, a number in the file name, NMRViewJ ``.par`` concentrations), and
the caller (the user, in the window) accepts it or not (`Series.accept`).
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
from pathlib import Path, PurePath

log = logging.getLogger(__name__)

__all__ = [
    "FACTORS",
    "SUFFIX",
    "Point",
    "Series",
    "Suggestion",
    "from_files",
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
    unit: str | None = None  # None: the factor's own (`FACTORS`)
    path: Path | None = None  # the file read or last written

    def __post_init__(self) -> None:
        if self.factor not in FACTORS:
            raise ValueError(f"factor {self.factor!r}: one of {', '.join(FACTORS)}")
        if self.unit is None:
            self.unit = FACTORS[self.factor]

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

    def suggestions(self) -> list[Suggestion | None]:
        """A suggested value per point (`suggest`, from the point's first file)."""
        return [suggest(p.file, self.factor) if p.file else None for p in self.points]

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
    tol = 0.5 if factor == "temperature" else 1e-3 * max(abs(a), abs(b), 1e-12)
    return abs(a - b) <= tol


def suggest(path: str | Path, factor: str) -> Suggestion | None:
    """A value for the file ``path`` in a series of ``factor``, or None. Sources, first found
    first: the Bruker ``acqus`` set temperature (``TE``, rounded to 0.1 K) when the file is
    ``..._N`` with a folder ``N`` beside it; a number in the file name (``283K``,
    ``Ratio0p567``, ``RatioInf``, ``50uM``, ``pH6p5``); NMRViewJ ``.par`` properties
    (``ligcon``, ``protcon``). Other sources that say otherwise are named in ``conflict``."""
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
                    data.get("unit"), path)  # fmt: skip
    for name, f, p in series.missing():
        log.warning("series %s: %s's %s not found (%s)", path.name, name, f, p)
    return series
