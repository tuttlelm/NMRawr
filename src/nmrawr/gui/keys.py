# SPDX-License-Identifier: GPL-3.0-or-later
"""Keys of the Spectra windows, without Qt (docs/GUI.md, "Mouse and keys").

A key map binds each action to keys, written as Qt writes key sequences (``"Ctrl+Up"``,
``"Shift+PgDown"``, ``"Num+8"`` for the numeric keypad). Two layouts come with it: "Set 1"
(the default), where up and down step through the planes of a 3D plane view and pan
otherwise, and "Set 2", where the arrow keys always pan and Page Up / Page Down step planes.
Every binding can be changed. On macOS, Qt reports the Command key as Ctrl, so ``Ctrl+Up`` is
Command + up there.

The comma and full stop step through the window's datasets one at a time (``<`` and ``>``,
Shift on most keyboards, ten at a time), showing each alone, with the datasets pinned as references.

Where one key has several actions (``Up``: next plane, else pan up), the first in `ACTIONS`
order that applies is taken; plane actions apply only when the window shows a 3D plane.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

__all__ = ["ACTIONS", "KEY_SETS", "PLANE_ACTIONS", "action_for", "describe", "normalize_key"]

# in priority order for keys bound to more than one action
ACTIONS: dict[str, str] = {
    "plane_next": "next plane",
    "plane_prev": "previous plane",
    "plane_next_10": "10 planes on",
    "plane_prev_10": "10 planes back",
    "dataset_next": "show the next dataset alone, with those pinned (a series: the next point)",
    "dataset_prev": "show the previous dataset alone, with those pinned",
    "dataset_next_10": "10 datasets on",
    "dataset_prev_10": "10 datasets back",
    "zoom_in": "zoom in",
    "zoom_out": "zoom out",
    "full": "full spectrum",
    "expand": "expand to the box between the crosshairs",
    "pan_left": "pan left",
    "pan_right": "pan right",
    "pan_up": "pan up",
    "pan_down": "pan down",
    "levels_up": "contour levels up (towards the peak tops)",
    "levels_down": "contour levels down (into the noise)",
    "mode": "switch between cursor and selection mode",
    "pick_peak": "pick the peak nearest the mouse (else the black crosshair)",
    "add_peak": "add a peak at the black crosshair",
    "delete_peaks": "delete the selected peaks",
    "recentre_peaks": "re-centre the selected peaks on their maxima",
    "fix_peaks": "fix the selected peaks (re-centring leaves them), or free them",
    "undo": "undo the last peak edit",
}

PLANE_ACTIONS = frozenset({"plane_next", "plane_prev", "plane_next_10", "plane_prev_10"})

_COMMON: dict[str, tuple[str, ...]] = {
    "zoom_in": ("+", "="),
    "zoom_out": ("-",),
    "full": ("F",),
    "expand": ("E",),
    "pan_left": ("Left", "Shift+Left", "Num+4", "Num+Left"),
    "pan_right": ("Right", "Shift+Right", "Num+6", "Num+Right"),
    "levels_up": ("Ctrl+Up",),
    "levels_down": ("Ctrl+Down",),
    "mode": ("M",),
    "pick_peak": ("P",),
    "add_peak": ("A",),
    "delete_peaks": ("Del", "Backspace"),
    "recentre_peaks": ("R",),
    "fix_peaks": ("L",),
    "undo": ("Ctrl+Z",),
    "plane_next_10": ("Shift+PgUp",),
    "plane_prev_10": ("Shift+PgDown",),
    "dataset_next": (".",),
    "dataset_prev": (",",),
    "dataset_next_10": (">",),
    "dataset_prev_10": ("<",),
}

KEY_SETS: dict[str, dict[str, tuple[str, ...]]] = {
    "Set 1": {
        **_COMMON,
        "plane_next": ("Up", "PgUp"),
        "plane_prev": ("Down", "PgDown"),
        "pan_up": ("Up", "Shift+Up", "Num+8", "Num+Up"),
        "pan_down": ("Down", "Shift+Down", "Num+2", "Num+Down"),
    },
    "Set 2": {
        **_COMMON,
        "plane_next": ("PgUp",),
        "plane_prev": ("PgDown",),
        "pan_up": ("Up", "Shift+Up", "Num+8", "Num+Up"),
        "pan_down": ("Down", "Shift+Down", "Num+2", "Num+Down"),
    },
}

_MODIFIERS = ("Ctrl", "Alt", "Meta", "Shift", "Num")


def normalize_key(text: str) -> str:
    """A key sequence in the key map's form: modifiers in a fixed order, and Shift dropped
    before a symbol that needs it on some keyboards (``Shift++`` is ``+``)."""
    if text in ("+", "Shift++"):
        return "+"
    parts = text.split("+")
    key = parts[-1] if parts[-1] else "+"
    mods = {p for p in parts[:-1] if p}
    if len(key) == 1 and not key.isalnum():
        mods.discard("Shift")
    if len(key) == 1:
        key = key.upper()
    return "+".join([m for m in _MODIFIERS if m in mods] + [key])


def action_for(
    keymap: Mapping[str, tuple[str, ...]],
    key: str,
    applies: Callable[[str], bool] = lambda action: True,
) -> str | None:
    """The action a key does: the first in `ACTIONS` order bound to it that ``applies``
    (plane actions only in a 3D plane view). A keypad key without a binding of its own acts as
    the same key off the keypad."""
    key = normalize_key(key)
    for k in (key, key.replace("Num+", "")) if "Num+" in key else (key,):
        for action in ACTIONS:
            if k in {normalize_key(b) for b in keymap.get(action, ())} and applies(action):
                return action
    return None


def describe(keymap: Mapping[str, tuple[str, ...]]) -> list[tuple[str, str]]:
    """(keys, what they do) for a help list."""
    return [(", ".join(keymap.get(a, ())), text) for a, text in ACTIONS.items()]
