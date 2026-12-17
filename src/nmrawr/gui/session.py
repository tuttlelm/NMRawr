# SPDX-License-Identifier: GPL-3.0-or-later
"""Sessions: what is open in the viewer and how it is shown, saved to a file and opened again
(docs/GUI.md, "Sessions"). Without Qt, so it is tested without a display.

A session holds only the view (docs/GUI.md, "Principles" 3): the datasets and peak lists by
file, and per Spectra window its place on the screen, axes, ranges, planes, each dataset's
dimensions and contour settings, each peak list's display settings, the palette, the
crosshairs and whether the settings panel is open. It holds
no data, no settings of the viewer (the key layout) and no decisions; edited peak lists are
saved as files of their own.

The file is JSON with a version number. Reading is tolerant, so a session keeps opening as the
viewer grows: keys it does not know are logged and skipped, and missing ones take their
defaults. File paths are stored relative to the session file when the dataset lies in the
session file's folder or below it (a folder copied to another machine still opens), and always
also as absolute paths (a session file moved on its own still finds its data).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from nmrawr.gui.model import ContourSettings, WindowAxes
from nmrawr.gui.peakview import PeakListView

log = logging.getLogger(__name__)

__all__ = [
    "SESSION_VERSION",
    "SUFFIX",
    "DatasetRef",
    "EntryState",
    "PeakListState",
    "Session",
    "WindowState",
    "build",
    "load",
    "relocate",
    "save",
]

SESSION_VERSION = 1
SUFFIX = ".nmrsession"


def build(cls, data: object, where: str = ""):
    """An instance of the dataclass ``cls`` from ``data`` (a dict): unknown keys logged and
    skipped, missing ones left at their defaults. None when ``data`` is not a dict."""
    if not isinstance(data, dict):
        return None
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        log.info("session%s: skipped %s (not known to this version)",
                 f" ({where})" if where else "", ", ".join(unknown))  # fmt: skip
    return cls(**{k: v for k, v in data.items() if k in names})


@dataclass
class DatasetRef:
    """A dataset by its file. ``path`` is as found when the session is read (absolute, or None
    when the file is missing); see `load`."""

    name: str
    path: str | None
    stored: str = ""  # the path as written in the file (relative or absolute)
    absolute: str = ""  # the absolute path written in the file


@dataclass
class EntryState:
    """One dataset in one window: its index in `Session.datasets`, the dimensions chosen for
    x, y and z (None: by nucleus) and its contour settings."""

    dataset: int
    dims: tuple[int, int, int | None] | None = None
    contours: ContourSettings = field(default_factory=ContourSettings)


@dataclass
class PeakListState:
    """One peak list in one window: its index in `Session.peaklists`, how it is shown, and
    whether it is the list the window edits."""

    peaklist: int
    view: PeakListView = field(default_factory=PeakListView)
    edit: bool = False


@dataclass
class WindowState:
    """One Spectra window. ``title``: its name ("Spectra N" unless renamed); ``geometry``: x,
    y, width and height on the screen; ``view``: the x and y ranges in ppm;
    ``local_crosshairs``: positions of the axes not linked to the other windows."""

    title: str = ""
    geometry: tuple[int, int, int, int] | None = None
    axes: WindowAxes | None = None
    view: tuple[tuple[float, float], tuple[float, float]] | None = None
    level_exponent: int | None = None
    palette: str = "temperature"
    mode: str = "cursor"
    local_crosshairs: dict[str, dict[str, float]] = field(default_factory=dict)
    settings_shown: bool = True
    settings_tab: str = "Contours"
    analysis_shown: bool = False
    analysis_tab: str = "Series"
    series: str = ""  # the window's series file (as found when read; "" for none or missing)
    series_absolute: str = ""  # as written
    entries: list[EntryState] = field(default_factory=list)
    peaklists: list[PeakListState] = field(default_factory=list)


@dataclass
class Session:
    """``peaklists``: the peak lists shown, by file and name (a file may hold several)."""

    datasets: list[DatasetRef] = field(default_factory=list)
    windows: list[WindowState] = field(default_factory=list)
    crosshairs: dict[str, dict[str, float]] = field(default_factory=dict)
    version: int = SESSION_VERSION
    peaklists: list[DatasetRef] = field(default_factory=list)

    @property
    def files(self) -> list[DatasetRef]:
        """Every file the session refers to: the datasets, then the peak lists."""
        return self.datasets + self.peaklists

    @property
    def missing(self) -> list[int]:
        """Indices in `files` of those not found."""
        return [i for i, d in enumerate(self.files) if d.path is None]


# ---------------------------------------------------------------------- writing


def _stored_path(path: str, folder: Path) -> str:
    """``path`` relative to ``folder`` when it lies there or below, else absolute; with ``/``
    on every system, so the file opens on another one."""
    p = Path(os.path.abspath(path))
    try:
        return p.relative_to(folder).as_posix()
    except ValueError:
        return p.as_posix()


def _refs(refs: list[DatasetRef], what: str, folder: Path) -> list[dict]:
    out = []
    for d in refs:
        if not d.path:
            raise ValueError(f"{what} {d.name!r} has no file; a session can only refer to files")
        out.append({"name": d.name, "path": _stored_path(d.path, folder),
                    "absolute": Path(os.path.abspath(d.path)).as_posix()})  # fmt: skip
    return out


def to_dict(session: Session, folder: Path) -> dict:
    out = {"format": "nmrawr session", "version": SESSION_VERSION,
           "datasets": _refs(session.datasets, "dataset", folder),
           "peaklists": _refs(session.peaklists, "peak list", folder)}  # fmt: skip
    out["crosshairs"] = session.crosshairs
    out["windows"] = [dataclasses.asdict(w) for w in session.windows]
    for w in out["windows"]:  # a series file: relative where it can be, and absolute
        if w.get("series"):
            w["series_absolute"] = Path(os.path.abspath(w["series"])).as_posix()
            w["series"] = _stored_path(w["series"], folder)
    return out


def save(session: Session, path: str | Path) -> Path:
    """Write ``session`` to ``path`` (the suffix `SUFFIX` is added when it has none)."""
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(SUFFIX)
    folder = Path(os.path.abspath(path)).parent
    text = json.dumps(to_dict(session, folder), indent=1)
    path.write_text(text + "\n")
    log.info("session saved: %s (%d datasets, %d windows)", path, len(session.datasets),
             len(session.windows))  # fmt: skip
    return path


# ---------------------------------------------------------------------- reading


def _find(stored: str, absolute: str, folder: Path) -> str | None:
    """The dataset's file: ``stored`` against the session's folder (or as it is, when
    absolute), else ``absolute``; None when neither exists."""
    for candidate in (folder / PurePath(stored) if stored else None,
                      Path(absolute) if absolute else None):  # fmt: skip
        if candidate is not None and candidate.exists():
            return os.path.abspath(candidate)
    return None


def _pair(value, n: int):
    """A list from JSON as a tuple of ``n`` (nested lists as tuples); None if it is not."""
    if not isinstance(value, (list, tuple)) or len(value) != n:
        return None
    return tuple(tuple(v) if isinstance(v, list) else v for v in value)


def _window(data: dict, n_datasets: int, n_peaklists: int = 0,
            folder: Path | None = None) -> WindowState | None:  # fmt: skip
    w = build(WindowState, data, "window")
    if w is None:
        return None
    if not isinstance(w.series, str) or not isinstance(w.series_absolute, str):
        w.series, w.series_absolute = "", ""
    if w.series or w.series_absolute:
        found = _find(w.series, w.series_absolute, folder or Path())
        if found is None:
            log.warning("session: the series of window %r was not found (%s)", w.title,
                        w.series_absolute or w.series)  # fmt: skip
        w.series = found or ""
    w.geometry = _pair(w.geometry, 4)
    w.view = _pair(w.view, 2)
    if w.axes is not None:
        w.axes = build(WindowAxes, w.axes, "window axes")
        if w.axes is not None and w.axes.z_range is not None:
            w.axes.z_range = _pair(w.axes.z_range, 2)
    if not isinstance(w.local_crosshairs, dict):
        w.local_crosshairs = {}
    entries = []
    for e in w.entries if isinstance(w.entries, list) else []:
        entry = build(EntryState, e, "window dataset")
        if entry is None or not isinstance(entry.dataset, int) \
                or not 0 <= entry.dataset < n_datasets:  # fmt: skip
            log.warning("session: a dataset entry of window %r refers to no dataset; skipped",
                        w.title)  # fmt: skip
            continue
        entry.dims = _pair(entry.dims, 3)
        contours = build(ContourSettings, entry.contours, "contour settings")
        entry.contours = contours if contours is not None else ContourSettings()
        entries.append(entry)
    w.entries = entries
    lists = []
    for e in w.peaklists if isinstance(w.peaklists, list) else []:
        entry = build(PeakListState, e, "window peak list")
        if entry is None or not isinstance(entry.peaklist, int) \
                or not 0 <= entry.peaklist < n_peaklists:  # fmt: skip
            log.warning("session: a peak list entry of window %r refers to no list; skipped",
                        w.title)  # fmt: skip
            continue
        view = build(PeakListView, entry.view, "peak list display")
        entry.view = view if view is not None else PeakListView()
        entry.view.dims = _pair(entry.view.dims, 3)
        if not isinstance(entry.view.group_colors, dict):
            entry.view.group_colors = {}
        if not isinstance(entry.view.hidden, list):
            entry.view.hidden = []
        lists.append(entry)
    w.peaklists = lists
    return w


def from_dict(data: dict, folder: Path) -> Session:
    if not isinstance(data, dict) or data.get("format") != "nmrawr session":
        raise ValueError("not an NMRawr session file")
    version = data.get("version", 0)
    if not isinstance(version, int) or version > SESSION_VERSION:
        log.warning("session written by a newer NMRawr (version %s, this reads %d): what "
                    "this version knows is opened", version, SESSION_VERSION)  # fmt: skip
    def refs(key: str) -> list[DatasetRef]:
        out = []
        for d in data.get(key, []):
            if not isinstance(d, dict):
                continue
            stored, absolute = str(d.get("path", "")), str(d.get("absolute", ""))
            name = str(d.get("name", "") or PurePath(stored or absolute).stem)
            out.append(DatasetRef(name, _find(stored, absolute, folder), stored, absolute))
        return out

    datasets, peaklists = refs("datasets"), refs("peaklists")
    windows = [w for w in (_window(x, len(datasets), len(peaklists), folder)
                           for x in data.get("windows", [])) if w is not None]  # fmt: skip
    crosshairs = data.get("crosshairs", {})
    return Session(datasets, windows, crosshairs if isinstance(crosshairs, dict) else {},
                   version if isinstance(version, int) else 0, peaklists)  # fmt: skip


def load(path: str | Path) -> Session:
    """Read a session file. Files (datasets, peak lists) not found have ``path`` None
    (`Session.missing`); `relocate` helps find them."""
    path = Path(path)
    data = json.loads(path.read_text())
    session = from_dict(data, Path(os.path.abspath(path)).parent)
    for i in session.missing:
        ref = session.files[i]
        log.warning("session %s: %s not found (%s)", path.name, ref.name, ref.absolute)
    return session


def relocate(session: Session, index: int, new_path: str | Path) -> list[int]:
    """Set file ``index`` (of `Session.files`) to ``new_path`` (found by the user) and look for
    the other missing files where the same move puts them: the folders of the old absolute path
    that differ from the new one are replaced the same way. Returns the indices found so."""
    files = session.files
    new = Path(os.path.abspath(new_path))
    old = PurePath(files[index].absolute or files[index].stored)
    files[index].path = str(new)
    # the parts the two paths share at their ends (the file name and folders above it)
    k = 0
    while (k < min(len(old.parts), len(new.parts))
           and old.parts[-1 - k] == new.parts[-1 - k]):  # fmt: skip
        k += 1
    old_root, new_root = old.parts[: len(old.parts) - k], new.parts[: len(new.parts) - k]
    found = []
    for i in session.missing:
        ref = files[i]
        parts = PurePath(ref.absolute or ref.stored).parts
        if tuple(parts[: len(old_root)]) != tuple(old_root):
            continue
        candidate = Path(*new_root, *parts[len(old_root):])
        if candidate.exists():
            ref.path = str(candidate)
            found.append(i)
    return found
