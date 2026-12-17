# SPDX-License-Identifier: GPL-3.0-or-later
"""NMRViewJ datasets (``.nv``) and their parameter files (``.par``).

Layout of a ``.nv`` file, worked out from files written by NMRPipe's ``pipe2xyz -nv`` and by
NMRViewJ, and checked point for point against the NMRPipe copies of the same spectra:

- a header of ``header_size`` bytes (2048), as 4-byte words in the byte order given by the
  magic number ``0x3418ABCD`` in word 0. Word 3 is the header size, word 4 the size of a
  per-block header (0), word 5 the points per block, word 6 the number of dimensions;
- from byte 1024, 128 bytes per dimension (dimension 1 is the direct one): words 0 size,
  1 block size, 6 spectrometer frequency (float, MHz), 7 spectral width (float, Hz),
  8 reference point (float, 0-based), 9 reference shift (float), 10 reference units (3 = ppm),
  13-16 label (16 bytes, NUL-padded);
- then float32 data in blocks (tiles): ``ceil(size / block size)`` blocks along each dimension,
  dimension 1's block number varying fastest, and within a block dimension 1's point varying
  fastest. Points beyond ``size`` in the last block of a dimension are padding.

The block counts and block strides in the header (words 2 and 3 of a dimension) do not always
match the data (about a third of the files checked had larger counts), so they are not used.

NMRViewJ saves the parameters a user changes (referencing, labels, contour levels, dataset
properties) in a ``.par`` file beside the dataset and applies it on opening; its ``ref`` lines
give a 1-based reference point. `read_nv` applies it too, so the shifts match peak lists picked
in NMRViewJ.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

from nmrawr.spectrum import Axis, Spectrum, axis_nucleus, fill_nuclei

log = logging.getLogger(__name__)

MAGIC = 0x3418ABCD
_DIM_OFFSET = 1024  # bytes
_DIM_WORDS = 32


def _byte_order(head: bytes, path: Path) -> str:
    for order in ("<", ">"):
        if int(np.frombuffer(head[:4], dtype=order + "u4")[0]) == MAGIC:
            return order
    raise ValueError(f"{path}: not an NMRView dataset (no magic number)")


def read_nv_header(path: str | Path) -> dict:
    """The header of a ``.nv`` file: ``byte_order``, ``header_size``, ``block_header_size``,
    ``ndim`` and ``dims`` (per dimension, direct first: size, block_size, sf, sw, ref_point,
    ref_ppm, ref_units, label)."""
    path = Path(path)
    with open(path, "rb") as fh:
        head = fh.read(2048)
    if len(head) < 2048:
        raise ValueError(f"{path}: too short for an NMRView dataset")
    order = _byte_order(head, path)
    words = np.frombuffer(head, dtype=order + "i4")
    floats = np.frombuffer(head, dtype=order + "f4")
    ndim = int(words[6])
    if not 1 <= ndim <= 4:
        raise ValueError(f"{path}: {ndim} dimensions in the header")
    dims = []
    for d in range(ndim):
        o = (_DIM_OFFSET // 4) + _DIM_WORDS * d
        label = head[4 * (o + 13) : 4 * (o + 17)].split(b"\0")[0].decode("latin-1").strip()
        dims.append(
            {
                "size": int(words[o]),
                "block_size": int(words[o + 1]),
                "sf": float(floats[o + 6]),
                "sw": float(floats[o + 7]),
                "ref_point": float(floats[o + 8]),
                "ref_ppm": float(floats[o + 9]),
                "ref_units": int(words[o + 10]),
                "label": label,
            }
        )
    return {
        "byte_order": order,
        "header_size": int(words[3]),
        "block_header_size": int(words[4]),
        "block_points": int(words[5]),
        "ndim": ndim,
        "dims": dims,
    }


def read_par(path: str | Path) -> dict:
    """An NMRViewJ ``.par`` file: ``dims`` (sizes and block sizes from the ``dim`` line), per-
    dimension values keyed by 1-based dimension (``sw``, ``sf``, ``label``, ``nucleus``,
    ``ref`` as (ppm, 1-based point)), ``properties`` and the remaining lines as ``other``."""
    out: dict = {"dims": None, "per_dim": {}, "properties": {}, "other": {}}
    for line in Path(path).read_text(errors="replace").splitlines():
        t = line.split()
        if not t:
            continue
        key, rest = t[0], t[1:]
        try:
            if key == "dim":
                n = int(rest[0])
                out["dims"] = ([int(x) for x in rest[1 : 1 + n]],
                               [int(x) for x in rest[1 + n : 1 + 2 * n]])  # fmt: skip
            elif key in ("sw", "sf"):
                out["per_dim"].setdefault(int(rest[0]), {})[key] = float(rest[1])
            elif key in ("label", "nucleus", "dlabel", "complex"):
                out["per_dim"].setdefault(int(rest[0]), {})[key] = " ".join(rest[1:])
            elif key == "ref":
                out["per_dim"].setdefault(int(rest[0]), {})["ref"] = (float(rest[1]),
                                                                      float(rest[2]))  # fmt: skip
            elif key == "property":
                out["properties"][rest[0]] = " ".join(rest[1:])
            else:
                out["other"][key] = " ".join(rest)
        except (IndexError, ValueError):
            log.warning("%s: line not understood: %s", path, line.strip())
    return out


def _check_blocks(path: Path, header: dict, warn: bool = True) -> int:
    """The number of stored points (padding included), after checking that the file holds
    them."""
    dims = header["dims"]
    sizes = [d["size"] for d in dims]
    blocks = [d["block_size"] for d in dims]
    nblocks = [-(-s // b) for s, b in zip(sizes, blocks, strict=True)]
    if warn and int(np.prod(blocks)) != header["block_points"]:
        log.warning("%s: block sizes %s do not give the %d points per block in the header",
                    path, blocks, header["block_points"])  # fmt: skip
    if header["block_header_size"]:
        raise ValueError(f"{path}: blocks with headers ({header['block_header_size']} bytes) "
                         "are not supported")  # fmt: skip
    n = int(np.prod(nblocks) * np.prod(blocks))
    expected = header["header_size"] + 4 * n
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"{path}: {actual} bytes, the header implies {expected}")
    return n


def _read_blocks(path: Path, header: dict) -> np.ndarray:
    dims = header["dims"]
    sizes = [d["size"] for d in dims]
    blocks = [d["block_size"] for d in dims]
    nblocks = [-(-s // b) for s, b in zip(sizes, blocks, strict=True)]
    n = _check_blocks(path, header)
    raw = np.fromfile(path, dtype=header["byte_order"] + "f4", count=n,
                      offset=header["header_size"])  # fmt: skip
    nd = len(dims)
    # array axes: (blocks of dim n, ..., blocks of dim 1, points of dim n, ..., points of dim 1)
    raw = raw.reshape(*nblocks[::-1], *blocks[::-1])
    raw = raw.transpose(*[a for k in range(nd) for a in (k, k + nd)])
    raw = raw.reshape(*[nb * b for nb, b in zip(nblocks[::-1], blocks[::-1], strict=True)])
    data = raw[tuple(slice(0, s) for s in sizes[::-1])]
    return np.ascontiguousarray(data, dtype=np.float32)


def read_nv(path: str | Path, par: bool | str | Path = True) -> Spectrum:
    """Read an NMRViewJ ``.nv`` dataset.

    ``par``: True applies the ``.par`` file beside the dataset when there is one (as NMRViewJ
    does), False ignores it, or a path names the file to apply. A ``.par`` whose sizes differ
    from the dataset's is ignored with a warning.
    """
    path = Path(path)
    header = read_nv_header(path)
    data = _read_blocks(path, header)
    axes, properties, metadata = _nv_axes(path, header, par)
    # dimension 1 (direct) is the last array axis
    return Spectrum(data=data, axes=tuple(axes[::-1]), name=path.stem, source=str(path),
                    properties=properties, metadata=metadata)  # fmt: skip


def read_nv_axes(path: str | Path, par: bool | str | Path = True) -> tuple[Axis, ...]:
    """The axes `read_nv` gives ``path`` (``.par`` applied the same way, nuclei filled in, the
    direct dimension last), without reading the data: for opening many datasets and reading
    each when it is needed. The file's size is checked against its header, as `read_nv`
    does."""
    path = Path(path)
    header = read_nv_header(path)
    _check_blocks(path, header, warn=False)
    axes, _, _ = _nv_axes(path, header, par)
    return fill_nuclei(tuple(axes[::-1]))


def _nv_axes(path: Path, header: dict, par: bool | str | Path
             ) -> tuple[list[Axis], dict[str, str], dict[str, str]]:  # fmt: skip
    """Axes (dimension 1 first), properties and other ``.par`` values of a ``.nv`` file."""
    axes = []
    for d in header["dims"]:
        if d["ref_units"] not in (0, 3):
            log.warning("%s: reference units %d (not ppm) for %s", path, d["ref_units"], d["label"])
        axes.append(Axis(label=d["label"], size=d["size"], sf=d["sf"], sw=d["sw"],
                         ref_ppm=d["ref_ppm"], ref_point=d["ref_point"]))  # fmt: skip
    properties: dict[str, str] = {}
    metadata: dict[str, str] = {}
    par_path = path.with_suffix(".par") if par is True else Path(par) if par else None
    if par_path is not None and (par is not True or par_path.exists()):
        params = read_par(par_path)
        sizes = [d["size"] for d in header["dims"]]
        if params["dims"] is not None and params["dims"][0] != sizes:
            log.warning("%s: sizes %s differ from the dataset's %s; not applied",
                        par_path, params["dims"][0], sizes)  # fmt: skip
        else:
            for k, values in params["per_dim"].items():
                if not 1 <= k <= len(axes):
                    continue
                ax = axes[k - 1]
                changes = {}
                if "sw" in values:
                    changes["sw"] = values["sw"]
                if "sf" in values:
                    changes["sf"] = values["sf"]
                if "label" in values:
                    changes["label"] = values["label"]
                if "ref" in values:
                    changes["ref_ppm"], point = values["ref"]
                    changes["ref_point"] = point - 1.0
                if "nucleus" in values:
                    changes["nucleus"] = axis_nucleus(values["nucleus"])
                axes[k - 1] = replace(ax, **changes)
            properties = params["properties"]
            metadata = params["other"]
            log.debug("%s: parameters from %s", path, par_path)
    return axes, properties, metadata
