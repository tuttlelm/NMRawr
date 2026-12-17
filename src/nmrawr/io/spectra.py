# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading processed spectra: NMRViewJ ``.nv`` (`nmrawr.io.nmrview`), and NMRPipe and Sparky
``.ucsf`` through nmrglue.

Each reader returns a `nmrawr.spectrum.Spectrum` with real data, the direct dimension last.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import nmrglue as ng
import numpy as np

from nmrawr.io.nmrview import read_nv, read_nv_axes
from nmrawr.spectrum import Axis, Spectrum

log = logging.getLogger(__name__)

PIPE_SUFFIXES = (".ft", ".ft1", ".ft2", ".ft3", ".ft4", ".pipe", ".dat")


def _axes_from_nmrglue(module, dic: dict, data: np.ndarray) -> tuple[Axis, ...]:
    udic = module.guess_udic(dic, data)
    axes = []
    for i in range(data.ndim):
        u = udic[i]
        if not u["freq"]:
            raise ValueError(f"dimension {i} ({u['label']}) is not frequency domain")
        uc = module.make_uc(dic, data, dim=i)
        axes.append(Axis(label=str(u["label"]).strip(), size=int(data.shape[i]),
                         sf=float(u["obs"]), sw=float(u["sw"]), ref_ppm=float(uc.ppm(0)),
                         ref_point=0.0))  # fmt: skip
    return tuple(axes)


def _real(data: np.ndarray, path: Path) -> np.ndarray:
    if np.iscomplexobj(data):
        log.warning("%s: complex data; the real part is used", path)
        data = data.real
    return np.ascontiguousarray(data, dtype=np.float32)


def read_pipe(path: str | Path) -> Spectrum:
    """Read an NMRPipe spectrum: one file (2D, or a 3D/4D stream), or a series of planes named
    by a template such as ``ft/test%03d.ft3``."""
    path_s = str(path)
    p = Path(path_s)
    dic, data = ng.pipe.read(path_s)
    data = _real(data, p)
    axes = _axes_from_nmrglue(ng.pipe, dic, data)
    # a plane template such as test%03d.ft3 is named without its number field
    name = re.sub(r"%0?\d*d", "", p.stem).strip("_-.") or p.parent.name
    return Spectrum(data=data, axes=axes, name=name, source=path_s)


def read_ucsf(path: str | Path) -> Spectrum:
    """Read a Sparky ``.ucsf`` spectrum."""
    path = Path(path)
    dic, data = ng.sparky.read(str(path))
    data = _real(data, path)
    axes = _axes_from_nmrglue(ng.sparky, dic, data)
    return Spectrum(data=data, axes=axes, name=path.stem, source=str(path))


def read_spectrum_axes(path: str | Path, par: bool | str | Path = True
                       ) -> tuple[Axis, ...] | None:  # fmt: skip
    """The axes `read_spectrum` would give ``path``, without reading its data, for the formats
    that allow it (``.nv``); None for the others, which are read whole."""
    if Path(path).suffix.lower() == ".nv":
        return read_nv_axes(path, par=par)
    return None


def read_spectrum(path: str | Path, par: bool | str | Path = True) -> Spectrum:
    """Read a processed spectrum, choosing the reader by suffix: ``.nv`` (NMRViewJ; ``par`` as
    in `read_nv`), ``.ucsf`` (Sparky), or NMRPipe (``.ft``, ``.ft2``, ``.ft3``... or a plane
    template containing ``%``)."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".nv":
        return read_nv(p, par=par)
    if suffix == ".ucsf":
        return read_ucsf(p)
    if suffix in PIPE_SUFFIXES or "%" in p.name:
        return read_pipe(path)
    raise ValueError(
        f"{p}: unknown spectrum type {suffix!r} (expected .nv, .ucsf or an NMRPipe file)"
    )
