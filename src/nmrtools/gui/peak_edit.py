# SPDX-License-Identifier: GPL-3.0-or-later
"""Picking and editing peaks in a Spectra window (docs/GUI.md, "Peak lists", step B).

One list per window is the edit target, chosen in the Peaks tab: picked and added peaks go
there; with none chosen, a list "<dataset> picked" is made for the dataset picked in (owner,
15 Dec 2026). Two ways to pick (owner): one peak at the mouse or the black crosshair (the
nearest maximum, added even where the list has a peak already: a well-shaped peak picked to be
moved onto one too weak or overlapped to pick), and every maximum above a threshold in the view
or the crosshair box (a maximum within a linewidth of a peak of the list is skipped and
counted, so picking a region again does not double it). Picking is in 2D 1H-X spectra; 3D
picking comes later.

In selection mode a click selects the nearest peak (Ctrl: adds or removes it), a drag selects
the peaks in a box (Ctrl: adds them), and Shift + drag moves the selected peaks (owner: only
with a key held). A moved peak keeps its widths (the shape it was picked with) and takes the
spectrum's height at its new place (owner, 15 Dec 2026). Re-centring moves selected peaks to
the nearest maximum but never two onto one (`nmrtools.picking.recentre`).

Every change goes through `Hub.edit`, so it can be undone.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from nmrtools.picking import peak_at, pick_peaks, recentre

if TYPE_CHECKING:
    from nmrtools.gui.peaks import PeakEntry
    from nmrtools.gui.spectra_window import Entry, SpectraWindow
    from nmrtools.peaklists import PeakList

log = logging.getLogger(__name__)

SELECT_PIXELS = 8  # a click selects the nearest peak within this distance on the screen
SIGNS = ("positive", "negative", "both")


@dataclass
class PickSettings:
    """Picking a region: the threshold in multiples of the noise, the sign of the peaks, and a
    1H range to leave out (the water line), or None."""

    threshold: float = 10.0
    sign: str = "positive"
    exclude_h: tuple[float, float] | None = None


class PeakEditor:
    """Picking, adding, moving, deleting and re-centring peaks, and selecting them with the
    mouse, in one Spectra window."""

    def __init__(self, window: SpectraWindow) -> None:
        self.w = window
        self.target: PeakList | None = None
        self.pick = PickSettings()

    @property
    def hub(self):
        return self.w.hub

    def _say(self, text: str, level: int = logging.INFO) -> None:
        log.log(level, "%s: %s", self.w.title, text)
        self.w.statusBar().showMessage(text, 6000)

    # ---------------------------------------------------------------- what is edited

    def target_entry(self) -> PeakEntry | None:
        return next((e for e in self.w.peak_entries if e.peaklist is self.target), None)

    def set_target(self, pl: PeakList | None) -> None:
        self.target = pl
        self.w.peaks_tab.show_target()

    def dataset_entry(self, quiet: bool = False) -> Entry | None:
        """The dataset picked in and whose heights are read: the only one shown, else the one
        named as the target list, else the only one selected (Contours tab)."""
        shown = [e for e in self.w.entries if e.view is not None and e.settings.shown]
        if len(shown) == 1:
            return shown[0]
        if self.target is not None:
            named = [e for e in shown if e.dataset.name == self.target.name]
            if len(named) == 1:
                return named[0]
        chosen = [e for e in shown if e.settings.selected]
        if len(chosen) == 1:
            return chosen[0]
        if not quiet:
            self._say("tick one dataset \"selected\" (Contours tab) to pick in", logging.WARNING)
        return None

    def _pickable(self, de: Entry) -> bool:
        sp = de.dataset.spectrum
        try:
            ok = sp.ndim == 2 and sp.hsqc_axes() is not None
        except ValueError:
            ok = False
        if not ok:
            self._say(f"{de.dataset.name}: picking is in 2D 1H-X spectra for now (3D later)",
                      logging.WARNING)  # fmt: skip
        return ok

    def _receiver(self, de: Entry) -> PeakEntry | None:
        """The target list's entry in this window, made (a list "<dataset> picked") when no
        list is the target; None (and why) when the target cannot take 2D picks here."""
        te = self.target_entry()
        if te is None:
            pl = self.hub.new_peaklist(de.dataset)
            te = self.w.add_peaklist(pl)
            self.set_target(pl)
        if te.dims is None:
            self._say(f"{te.peaklist.name}: its dimensions do not match the window's axes",
                      logging.WARNING)  # fmt: skip
            return None
        if te.dims[2] is not None:
            self._say(f"{te.peaklist.name} has a third dimension: picking into it comes with "
                      "3D picking; add peaks by hand (A)", logging.WARNING)  # fmt: skip
            return None
        return te

    def _window_xy(self, de: Entry, ppm_h, ppm_x):
        """(window x, window y) from 1H and heteronucleus shifts of a 2D dataset."""
        h_ax, _ = de.dataset.spectrum.hsqc_axes()
        return (ppm_h, ppm_x) if de.view.x == h_ax else (ppm_x, ppm_h)

    def _plane_z(self) -> float | None:
        """The middle of the planes shown (for a peak added to a 3D list)."""
        z_range, _ = self.w._planes_shown()
        return None if z_range is None else float(np.mean(z_range))

    def _height(self, de: Entry | None, x: float, y: float, z: float | None) -> float:
        if de is None or de.view is None:
            return float("nan")
        return de.view.value_at_point(de.dataset, x, y, z)

    # ---------------------------------------------------------------- picking and adding

    def pick_region(self, box: bool = False) -> int:
        """Pick every maximum above the threshold in the view, or (``box``) in the box between
        the crosshairs, into the target list; returns how many were added."""
        de = self.dataset_entry()
        if de is None or not self._pickable(de):
            return 0
        if box:
            pts = [self.w.crosshair(c) for c in ("black", "red")]
            if any(v is None for p in pts for v in p):
                self._say("place both crosshairs first", logging.WARNING)
                return 0
            (x0, y0), (x1, y1) = pts
        else:
            (x0, x1), (y0, y1) = self.w.vb.viewRange()
        te = self._receiver(de)
        if te is None:
            return 0
        a = self.w.axes
        exclude = {"1H": [self.pick.exclude_h]} if self.pick.exclude_h else None
        picked = pick_peaks(de.dataset.spectrum, threshold=self.pick.threshold,
                            noise=de.dataset.noise, sign=self.pick.sign,
                            limits={a.x: (x0, x1), a.y: (y0, y1)}, exclude=exclude)  # fmt: skip
        if picked.empty:
            self._say("no peaks above the threshold here")
            return 0
        wx, wy = self._window_xy(de, picked["ppm_h"].to_numpy(), picked["ppm_x"].to_numpy())
        width_x, width_y = self._window_xy(de, picked["width_h"].to_numpy(),
                                           picked["width_x"].to_numpy())  # fmt: skip
        pl, (dx_, dy_, _) = te.peaklist, te.dims
        # skip maxima within a linewidth of a peak the list has (where it is drawn)
        ex, ey = self.w.drawn_positions(te)[0][:2]
        sx = np.where(np.isfinite(width_x) & (width_x > 0), width_x,
                      2 * abs(de.view.x_axis(de.dataset).ppm_per_point))  # fmt: skip
        sy = np.where(np.isfinite(width_y) & (width_y > 0), width_y,
                      2 * abs(de.view.y_axis(de.dataset).ppm_per_point))  # fmt: skip
        near = np.array([np.any(((ex - x) / w1) ** 2 + ((ey - y) / w2) ** 2 < 1)
                         for x, y, w1, w2 in zip(wx, wy, sx, sy, strict=True)], bool) \
            if len(ex) else np.zeros(len(wx), bool)  # fmt: skip
        keep = ~near
        rows = pd.DataFrame({f"ppm_{dx_}": wx[keep], f"ppm_{dy_}": wy[keep],
                             f"width_{dx_}": width_x[keep], f"width_{dy_}": width_y[keep],
                             "intensity": picked["intensity"].to_numpy()[keep],
                             "comment": picked["comment"].to_numpy()[keep]})  # fmt: skip
        numbers = self.hub.edit(pl, f"picked {len(rows)} peaks in {de.dataset.name}"
                                    f" ({self.pick.threshold:g} x noise)",
                                lambda: pl.add(rows))  # fmt: skip
        skipped = int(near.sum())
        self._say(f"{len(numbers)} peaks picked into {pl.name}"
                  + (f"; {skipped} skipped (within a linewidth of a peak there)" if skipped
                     else ""))  # fmt: skip
        return len(numbers)

    def pick_one(self, x: float, y: float) -> int | None:
        """Pick the peak nearest (``x``, ``y``) (the nearest maximum: its position, height and
        widths) into the target list, even where the list has a peak; its number, or None."""
        de = self.dataset_entry()
        if de is None or not self._pickable(de):
            return None
        h_ax, _ = de.dataset.spectrum.hsqc_axes()
        ph, px = (x, y) if de.view.x == h_ax else (y, x)
        p = peak_at(de.dataset.spectrum, ph, px, de.dataset.noise)
        if p is None:
            self._say("no peak above 4 x noise here (add one by hand: A, at the black "
                      "crosshair)")  # fmt: skip
            return None
        te = self._receiver(de)
        if te is None:
            return None
        pl, (dx_, dy_, _) = te.peaklist, te.dims
        wx, wy = self._window_xy(de, p["ppm_h"], p["ppm_x"])
        sx, sy = self._window_xy(de, p["width_h"], p["width_x"])
        row = {f"ppm_{dx_}": wx, f"ppm_{dy_}": wy, f"width_{dx_}": sx, f"width_{dy_}": sy,
               "intensity": p["intensity"]}  # fmt: skip
        (n,) = self.hub.edit(pl, f"picked peak at {wx:.3f}, {wy:.3f}", lambda: pl.add([row]))
        self._say(f"peak {n} picked into {pl.name} ({p['snr']:.0f} x noise)")
        self.hub.select_peaks(pl, [n])
        return n

    def add_at(self, x: float, y: float) -> int | None:
        """Add a peak at (``x``, ``y``) (and the planes shown, for a 3D list) to the target
        list, with the spectrum's height there and no widths; its number, or None."""
        te = self.target_entry()
        if te is None:
            de = self.dataset_entry()
            if de is None:
                return None
            pl = self.hub.new_peaklist(de.dataset)
            te = self.w.add_peaklist(pl)
            self.set_target(pl)
        if te.dims is None:
            self._say(f"{te.peaklist.name}: its dimensions do not match the window's axes",
                      logging.WARNING)  # fmt: skip
            return None
        pl, (dx_, dy_, dz_) = te.peaklist, te.dims
        z = self._plane_z() if dz_ is not None else None
        row = {f"ppm_{dx_}": x, f"ppm_{dy_}": y,
               "intensity": self._height(self.dataset_entry(quiet=True), x, y, z)}  # fmt: skip
        if dz_ is not None:
            if z is None:
                self._say(f"{pl.name} has a third dimension: show planes to add to it",
                          logging.WARNING)  # fmt: skip
                return None
            row[f"ppm_{dz_}"] = z
        (n,) = self.hub.edit(pl, f"added peak at {x:.3f}, {y:.3f}", lambda: pl.add([row]))
        self._say(f"peak {n} added to {pl.name}")
        self.hub.select_peaks(pl, [n])
        return n

    # ---------------------------------------------------------------- the selected peaks

    def _selected_entries(self) -> list[tuple[PeakEntry, list[int]]]:
        out = []
        for e in self.w.peak_entries:
            numbers = sorted(self.hub.selection.get(e.peaklist.name, ()))
            if numbers and e.dims is not None:
                out.append((e, numbers))
        return out

    def delete_selected(self) -> int:
        done = 0
        for e, numbers in self._selected_entries():
            pl = e.peaklist
            done += self.hub.edit(pl, f"deleted peaks {_numbers(numbers)}",
                                  lambda pl=pl, numbers=numbers: pl.delete(numbers))  # fmt: skip
        self._say(f"{done} peaks deleted" if done else "no peaks selected")
        return done

    def fix_selected(self) -> int:
        """Fix the selected peaks (re-centring leaves them where they are), or free them when
        all of them are fixed already; returns how many changed."""
        done, freed = 0, False
        for e, numbers in self._selected_entries():
            pl = e.peaklist
            rows = pl.rows(numbers)
            fixed = pl.peaks["fixed"].to_numpy(bool)[rows]
            on = not fixed.all()
            freed = freed or not on
            change = [int(n) for n, f in zip(pl.peaks["peak"].to_numpy()[rows], fixed,
                                              strict=True) if f != on]  # fmt: skip

            def apply(pl=pl, change=change, on=on):
                for n in change:
                    pl.update(n, fixed=on)

            what = "fixed" if on else "freed"
            self.hub.edit(pl, f"{what} peaks {_numbers(change)}", apply)
            done += len(change)
        if not done:
            self._say("no peaks selected")
        else:
            self._say(f"{done} peaks " + ("freed" if freed else "fixed (re-centring leaves them)"))
        return done

    def move_selected(self, dx: float, dy: float) -> int:
        """Move the selected peaks by (``dx``, ``dy``) ppm along the window's axes: widths kept,
        heights read from the spectrum at the new places (where they are drawn, for peaks
        aliased into it)."""
        de = self.dataset_entry(quiet=True)
        moved = 0
        for e, numbers in self._selected_entries():
            pl, (x_, y_, z_) = e.peaklist, e.dims
            rows = pl.rows(numbers)
            pos, _ = self.w.drawn_positions(e)

            def change(pl=pl, rows=rows, x_=x_, y_=y_, z_=z_, pos=pos):
                for r in rows:
                    n = int(pl.peaks["peak"].iat[r])
                    x = float(pl.peaks[f"ppm_{x_}"].iat[r]) + dx
                    y = float(pl.peaks[f"ppm_{y_}"].iat[r]) + dy
                    z = float(pos[2][r]) if z_ is not None else None
                    height = self._height(de, float(pos[0][r]) + dx, float(pos[1][r]) + dy, z)
                    pl.update(n, **{f"ppm_{x_}": x, f"ppm_{y_}": y, "intensity": height})

            self.hub.edit(pl, f"moved peaks {_numbers(numbers)} by {dx:+.3f}, {dy:+.3f}", change)
            moved += len(rows)
        return moved

    def recentre_selected(self) -> int:
        """Move the selected peaks to the nearest maximum, never two onto one; returns how many
        moved. What was not moved, and why, goes to the log."""
        de = self.dataset_entry()
        if de is None or not self._pickable(de):
            return 0
        sel = self._selected_entries()
        if not sel:
            self._say("no peaks selected")
            return 0
        h_ax, _ = de.dataset.spectrum.hsqc_axes()
        moved = left = kept = 0
        for e, numbers in sel:
            pl, (x_, y_, z_) = e.peaklist, e.dims
            if z_ is not None:
                self._say(f"{pl.name}: re-centring 3D peaks comes with 3D picking",
                          logging.WARNING)  # fmt: skip
                continue
            rows = pl.rows(numbers)
            fixed = pl.peaks["fixed"].to_numpy(bool)[rows]
            if fixed.any():  # fixed peaks stay where they are (docs/GUI.md, "Fixed peaks")
                kept += int(fixed.sum())
                log.info("%s peaks %s fixed: not re-centred", pl.name,
                         _numbers(pl.peaks["peak"].to_numpy()[rows[fixed]]))  # fmt: skip
                rows = rows[~fixed]
            if not len(rows):
                continue
            # where they are drawn (aliased into the spectrum, or as written); the folds are
            # put back on the new places
            pos, _ = self.w.drawn_positions(e)
            xs, ys = pos[0][rows], pos[1][rows]
            back_x, back_y = pl.ppm(x_)[rows] - xs, pl.ppm(y_)[rows] - ys
            ph, px = (xs, ys) if de.view.x == h_ax else (ys, xs)
            ids = pl.peaks["peak"].to_numpy()[rows]
            out = recentre(de.dataset.spectrum, ph, px, de.dataset.noise, ids=ids)
            nx, ny = self._window_xy(de, out["ppm_h"].to_numpy(), out["ppm_x"].to_numpy())
            nx, ny = nx + back_x, ny + back_y

            def change(pl=pl, out=out, ids=ids, nx=nx, ny=ny, x_=x_, y_=y_):
                for k, n in enumerate(ids):
                    if out["moved"].iat[k]:
                        pl.update(int(n), **{f"ppm_{x_}": float(nx[k]), f"ppm_{y_}": float(ny[k]),
                                             "intensity": float(out["intensity"].iat[k])})

            self.hub.edit(pl, f"re-centred peaks {_numbers(ids[out['moved'].to_numpy()])}", change)
            moved += int(out["moved"].sum())
            for k, note in enumerate(out["note"]):
                if note:
                    left += 1
                    log.info("%s peak %d not moved: %s", pl.name, int(ids[k]), note)
        self._say(f"{moved} peaks re-centred"
                  + (f"; {kept} fixed left in place" if kept else "")
                  + (f"; {left} left in place (see the log)" if left else ""))  # fmt: skip
        return moved

    # ---------------------------------------------------------------- selecting

    def _scale(self) -> tuple[float, float]:
        """ppm per pixel along x and y."""
        px = self.w.vb.viewPixelSize()
        return abs(px[0]) or 1.0, abs(px[1]) or 1.0

    def peak_near(self, x: float, y: float) -> tuple[PeakEntry, int] | None:
        """The drawn peak nearest (``x``, ``y``) within `SELECT_PIXELS` on the screen."""
        sx, sy = self._scale()
        best, best_d = None, float(SELECT_PIXELS)
        for e in self.w.peak_entries:
            if not e.item.isVisible() or not len(e.item.x):
                continue
            d = np.hypot((e.item.x - x) / sx, (e.item.y - y) / sy)
            i = int(np.argmin(d))
            if d[i] <= best_d:
                best, best_d = (e, int(e.numbers[i])), float(d[i])
        return best

    def select_at(self, x: float, y: float, toggle: bool = False) -> None:
        """Select the peak nearest the click (none: clear); ``toggle`` adds or removes it."""
        hit = self.peak_near(x, y)
        sel = {} if not toggle else {k: set(v) for k, v in self.hub.selection.items()}
        if hit is not None:
            e, n = hit
            numbers = sel.setdefault(e.peaklist.name, set())
            numbers.symmetric_difference_update({n}) if toggle else numbers.add(n)
        self.hub.set_selection(sel)

    def select_box(self, x0: float, x1: float, y0: float, y1: float, add: bool = False) -> None:
        """Select the drawn peaks inside the box (``add``: to those selected)."""
        sel = {k: set(v) for k, v in self.hub.selection.items()} if add else {}
        lo_x, hi_x, lo_y, hi_y = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        for e in self.w.peak_entries:
            if not e.item.isVisible() or not len(e.item.x):
                continue
            inside = (e.item.x >= lo_x) & (e.item.x <= hi_x) & (e.item.y >= lo_y) \
                & (e.item.y <= hi_y)  # fmt: skip
            if inside.any():
                sel.setdefault(e.peaklist.name, set()).update(int(n) for n in e.numbers[inside])
        self.hub.set_selection(sel)


def _numbers(numbers) -> str:
    """Peak numbers for a message, shortened when many."""
    numbers = [int(n) for n in numbers]
    if len(numbers) > 8:
        return ", ".join(map(str, numbers[:6])) + f" and {len(numbers) - 6} more"
    return ", ".join(map(str, numbers))
