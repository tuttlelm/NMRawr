# SPDX-License-Identifier: GPL-3.0-or-later
"""The files of the open peak lists, as they were when read or saved here (docs/GUI.md, "Peak
lists", "Files changed by another program"): another program (a second nmrtools, NMRViewJ, a
script) may write the same file. Saving over a file changed that way asks first, and a change
seen on disk is offered for reloading, as a text editor does."""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from PySide6 import QtCore

log = logging.getLogger(__name__)

__all__ = ["ChangedOnDisk", "ListFiles", "Stamp", "file_stamp"]

WAIT_MS = 300  # a file is looked at this long after its last change (writes come in parts)


@dataclass(frozen=True)
class Stamp:
    """A file's modification time and size, and a digest of its contents."""

    mtime_ns: int
    size: int
    digest: str


def file_stamp(path: str | Path) -> Stamp | None:
    """The `Stamp` of ``path`` now; None when there is no such file."""
    try:
        st = os.stat(path)
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return None
    return Stamp(st.st_mtime_ns, st.st_size, hashlib.sha1(data).hexdigest())


class ChangedOnDisk(Exception):
    """Saving would overwrite a file another program changed since it was read or saved here."""

    def __init__(self, path: str | Path) -> None:
        super().__init__(f"{path} was changed by another program since it was read or saved")
        self.path = str(path)


class ListFiles(QtCore.QObject):
    """Each tracked file's `Stamp` as read or last saved here, and a watch on it. A change in
    the contents (not just the time: a file touched or written again unchanged does not count)
    is signalled once per version on disk, after `WAIT_MS` without further change."""

    changed = QtCore.Signal(str, str)  # the file (real path); "changed" or "removed"

    def __init__(self, wait_ms: int = WAIT_MS) -> None:
        super().__init__()
        self.stamps: dict[str, Stamp] = {}
        self._kept: dict[str, str] = {}  # file: digest of the version on disk not reloaded
        self._seen: dict[str, Stamp] = {}  # file: as last looked at (saves hashing again)
        self._signalled: dict[str, str] = {}  # file: the version (digest) last signalled
        self._due: set[str] = set()
        self._watcher = QtCore.QFileSystemWatcher(self)
        self._watcher.fileChanged.connect(self._fired)
        self._timer = QtCore.QTimer(self, singleShot=True, interval=wait_ms)
        self._timer.timeout.connect(self.check)

    @staticmethod
    def key(path: str | Path) -> str:
        return os.path.realpath(path)

    def tracked(self, path: str | Path) -> bool:
        return self.key(path) in self.stamps

    def track(self, path: str | Path, stamp: Stamp | None = None) -> None:
        """Take ``path`` as it is now (or as ``stamp``, taken before it was read) as the version
        read or saved here, and watch it."""
        key = self.key(path)
        stamp = stamp or file_stamp(key)
        if stamp is None:
            return
        self.stamps[key] = stamp
        self._seen[key] = stamp
        self._kept.pop(key, None)
        self._signalled.pop(key, None)
        if key not in self._watcher.files():
            self._watcher.addPath(key)

    def forget(self, path: str | Path) -> None:
        key = self.key(path)
        for d in (self.stamps, self._seen, self._kept, self._signalled):
            d.pop(key, None)
        self._due.discard(key)
        if key in self._watcher.files():
            self._watcher.removePath(key)

    def keep(self, path: str | Path) -> None:
        """The version on disk now is not to be reloaded: no question again until it changes
        again; saving over it still asks (`state` stays "changed")."""
        key = self.key(path)
        now = self._current(key)
        if now is not None:
            self._kept[key] = now.digest

    def _current(self, key: str) -> Stamp | None:
        """The file's stamp now, hashing only when its time or size differ from the last
        look."""
        try:
            st = os.stat(key)
        except FileNotFoundError:
            return None
        seen = self._seen.get(key)
        if seen is not None and (seen.mtime_ns, seen.size) == (st.st_mtime_ns, st.st_size):
            return seen
        now = file_stamp(key)
        if now is not None:
            self._seen[key] = now
        return now

    def state(self, path: str | Path) -> str:
        """"changed" (the contents differ from those read or saved here), "removed" (no
        file now), or "" (the same, or not tracked)."""
        key = self.key(path)
        stamp = self.stamps.get(key)
        if stamp is None:
            return ""
        now = self._current(key)
        if now is None:
            return "removed"
        return "" if now.digest == stamp.digest else "changed"

    def kept(self, path: str | Path) -> bool:
        """Whether the version on disk now was offered for reloading and kept out."""
        key = self.key(path)
        now = self._current(key)
        return now is not None and self._kept.get(key) == now.digest

    def _fired(self, path: str) -> None:
        # a file replaced (written to another and renamed, as many programs save) is no longer
        # watched: watch the new one
        if path not in self._watcher.files() and os.path.exists(path):
            self._watcher.addPath(path)
        self._due.add(path)
        self._timer.start()

    def check(self, paths=None) -> None:
        """Look at ``paths`` (default: those changed since the last look) and signal each whose
        contents differ from those read or saved here, once per version on disk; a version
        kept out (`keep`) is not signalled."""
        due = self._due if paths is None else {self.key(p) for p in paths}
        if paths is None:
            self._due = set()
        for key in sorted(due):
            if key not in self.stamps:
                continue
            if key not in self._watcher.files() and os.path.exists(key):
                self._watcher.addPath(key)
            what = self.state(key)
            if not what:
                self._signalled.pop(key, None)
                continue
            now = self._seen.get(key) if what == "changed" else None
            version = now.digest if now else "removed"
            if self._signalled.get(key) == version or self._kept.get(key) == version:
                continue
            self._signalled[key] = version
            log.info("%s: %s on disk by another program", key, what)
            self.changed.emit(key, what)
