# SPDX-License-Identifier: GPL-3.0-or-later
#
# Ported from hxex.kint (the owner's hxex package, GPL-3.0-or-later), whose rate model is in turn
# ported from pacilab/hdx-rates-mixtures (python/utils_kint.py, utils_pL.py and their tables),
# which is under the MIT License:
#
#   Copyright (c) 2025 pacilab
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software
#   and associated documentation files (the "Software"), to deal in the Software without
#   restriction, including without limitation the rights to use, copy, modify, merge, publish,
#   distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
#   Software is furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all copies or
#   substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
#   BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
#   NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
#   DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""Intrinsic (unprotected) amide hydrogen exchange rates in H2O/D2O mixtures.

The model is that of Grimaldi, Stofella and Paci, J. Phys. Chem. B 130, 2493 (2026): the
reference rates and neighbour factors of Bai et al. (Proteins 17, 75, 1993) and Connelly et al.
(Proteins 17, 87, 1993) for the four isotope pairs (the amide's hydrogen and the catalyst's), the
mixture's ionic product (Sweeton et al. 1974; Gold and Lowe 1967) and the D fractions of L+ and
OL- (Gold 1969). Each amide has a forward rate (H to D, ``kforw``) and a back rate (D to H,
``kback``). In a mixture an unprotected amide relaxes at ``kforw + kback`` towards the D fraction
``kforw / (kforw + kback)``; ``kback / kforw`` is the back-exchange equilibrium constant
``K_back`` of the generalised Linderstrom-Lang model (doi 10.1021/acsphyschemau.5c00127).

Ported from ``hxex.kint`` with the same rate model and no rounding of intermediate values (the
pacilab code rounds rates to 1e-6 /s and factors to 0.01; ``tests/golden/kint_reference.json``
holds its output with the rounding removed). Differences from ``hxex.kint``: standard residues
only (no modified residues), terminal groups set by ``n_acetyl`` and ``c_amide`` instead of
``Ac-``/``-NH2`` in the sequence, and no HDX-MS helpers. Residues without an amide hydrogen (the
first, with a free amine, and prolines) have NaN rates. An acetylated N-terminus gives residue 1
an amide with the acetyl group's factors and no N-terminal factor on residue 2; a C-terminal
amide has no C-terminal factor (Bai's is for the carboxyl group) and its last residue is marked
``approximate``.
"""

from __future__ import annotations

from collections.abc import Sequence as SequenceOf
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nmrtools.sequence import Sequence

REFERENCES = ("PDLA", "3Ala")

_R = 1.987  # cal / (mol K)
_T_REF = 293.0  # K, of the reference rates
_T_REF_PKC = 278.0  # K, of the side-chain pKc values
_EA = {"A": 14000.0, "B": 17000.0, "W": 19000.0}  # cal/mol: acid, base, water catalysis

# log10 of the reference rates (1/min) of poly-DL-alanine, per isotope pair: the amide's
# hydrogen, then the solvent's (HD: an amide H exchanging in D2O)
_LOG_KREF = {
    "HH": (1.39, 10.08, -1.6),
    "DH": (1.40, 10.00, -1.6),
    "HD": (1.62, 10.18, -1.5),
    "DD": (1.63, 10.10, -1.5),
}
_3ALA = (2.34, 1.35, 1.585)  # factors on (kA, kB, kW) for the 3-Ala reference

# Bai et al. (1993) factors, log10: (AL, AR, BL, BR). L: the residue's own side chain on its
# amide; R: the preceding residue's side chain. D, E and H are pH dependent (charged and neutral
# forms below), as is the acid factor of the C-terminal carboxyl.
_FACTORS = {
    "A": (0.00, 0.00, 0.00, 0.00),
    "C": (-0.54, -0.46, 0.62, 0.55),
    "F": (-0.52, -0.43, -0.24, 0.06),
    "G": (-0.22, 0.22, -0.03, 0.17),
    "I": (-0.91, -0.59, -0.73, -0.23),
    "K": (-0.56, -0.29, -0.04, 0.12),
    "L": (-0.57, -0.13, -0.58, -0.21),
    "M": (-0.64, -0.28, -0.01, 0.11),
    "N": (-0.58, -0.13, 0.49, 0.32),
    "P": (np.nan, -0.19, np.nan, -0.24),
    "Q": (-0.47, -0.27, 0.06, 0.20),
    "R": (-0.59, -0.32, 0.08, 0.22),
    "S": (-0.44, -0.39, 0.37, 0.30),
    "T": (-0.79, -0.47, -0.07, 0.20),
    "V": (-0.74, -0.30, -0.70, -0.14),
    "W": (-0.40, -0.44, -0.41, -0.11),
    "Y": (-0.41, -0.37, -0.27, 0.05),
}
_CHARGED = {  # (protonated, neutral) factors and pKc reference: (c in H2O, c in D2O, Ea)
    "D": ((-0.90, -0.12, 0.69, 0.60), (0.90, 0.58, 0.10, -0.18), (-3.87, -4.48, 960.0, 1000.0)),
    "E": ((-0.60, -0.27, 0.24, 0.39), (-0.90, 0.31, -0.11, -0.15), (-4.33, -4.93, 1083.0, 1083.0)),
    "H": ((-0.80, -0.51, 0.80, 0.83), (0.00, 0.00, -0.10, 0.14), (-7.00, -7.42, 7500.0, 7500.0)),
}
_NT = (-1.32, 1.62)  # (AR, BR) of a free N-terminal amine, on residue 2's amide (Bai Table II)
# (AR, BR) of an N-terminal acetyl group, on residue 1's amide: the Englander lab's HXrates
# spreadsheet (row "H3CCO-", 0.293 and -0.197); in no paper
_AC = (0.29, -0.20)
_CT_ACID = (0.05, 0.96)  # AL of the C-terminal carboxyl, protonated and not (pKc of Glu)
_CT_BASE = -1.80  # BL of the C-terminal carboxyl

KNOWN_RESIDUES = frozenset(_FACTORS) | frozenset(_CHARGED)


@dataclass(frozen=True)
class ExchangeConditions:
    """The solvent an exchange happens in.

    ``ph_read``: the glass-electrode reading in the solvent itself, uncorrected (for example
    5.6 for a D2O buffer equivalent to pH 6; the model converts it with the mixture's ionic
    product, not by adding 0.4). ``temperature``: degrees Celsius. ``d2o_fraction``: the
    deuterium atom fraction of the solvent, 0 to 1. ``reference``: ``'PDLA'`` (poly-DL-alanine,
    the default) or ``'3Ala'``.
    """

    ph_read: float
    temperature: float
    d2o_fraction: float
    reference: str = "PDLA"

    def __post_init__(self) -> None:
        for name in ("ph_read", "temperature", "d2o_fraction"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if not 0 < self.ph_read < 14:
            raise ValueError(f"ph_read must be between 0 and 14, got {self.ph_read}")
        if not -30 <= self.temperature <= 100:
            raise ValueError(
                f"temperature is in degrees Celsius (-30 to 100), got {self.temperature}"
            )
        if not 0 <= self.d2o_fraction <= 1:
            raise ValueError(f"d2o_fraction must be between 0 and 1, got {self.d2o_fraction}")
        if self.reference not in REFERENCES:
            raise ValueError(f"reference must be one of {', '.join(REFERENCES)}")

    @property
    def pl(self) -> float:
        """pL (-log10 [L+]) of the solvent, from the reading and the mixture's ionic product."""
        return float(-np.log10(_solvent(self.temperature + 273.15, self.d2o_fraction,
                                        self.ph_read)[0]))


@dataclass(frozen=True)
class IntrinsicRates:
    """Per residue: ``residue`` (number), ``aa`` (one-letter code), ``kforw`` (H to D) and
    ``kback`` (D to H) in 1/s (NaN: no amide hydrogen) and ``approximate`` (the last residue
    before a C-terminal amide, which has no published factor)."""

    residue: np.ndarray
    aa: np.ndarray
    kforw: np.ndarray
    kback: np.ndarray
    approximate: np.ndarray
    conditions: ExchangeConditions

    def __len__(self) -> int:
        return len(self.residue)

    @property
    def rate(self) -> np.ndarray:
        """``kforw + kback`` (1/s): the rate at which an unprotected amide relaxes in this
        solvent (``k_int,mix``; in pure D2O, ``kforw``)."""
        return self.kforw + self.kback

    @property
    def equilibrium(self) -> np.ndarray:
        """``kforw / (kforw + kback)``: the D fraction an unprotected amide relaxes towards."""
        return self.kforw / self.rate

    @property
    def k_back(self) -> np.ndarray:
        """``kback / kforw``: the back-exchange equilibrium constant ``K_back`` (0 in D2O)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.kback / self.kforw

    def at(self, residues: SequenceOf[int]) -> np.ndarray:
        """Row positions of residue numbers ``residues``."""
        residues = np.asarray(residues, dtype=np.int64)
        pos = residues - int(self.residue[0])
        if np.any((pos < 0) | (pos >= len(self))):
            raise ValueError(
                f"residues {residues.tolist()} are not all in "
                f"{int(self.residue[0])}-{int(self.residue[-1])}"
            )
        return pos

    def table(self) -> pd.DataFrame:
        """One row per residue: residue, aa, kforw, kback, rate, equilibrium, k_back,
        approximate (rates in 1/s)."""
        return pd.DataFrame({
            "residue": self.residue, "aa": self.aa, "kforw": self.kforw, "kback": self.kback,
            "rate": self.rate, "equilibrium": self.equilibrium, "k_back": self.k_back,
            "approximate": self.approximate,
        })


def _arrhenius(t: float, t_ref: float, ea: float) -> float:
    return float(np.exp(-ea * (1 / t - 1 / t_ref) / _R))


def _solvent(t: float, x: float, ph_read: float) -> tuple[float, float, float, float]:
    """``[L+]``, ``[OL-]`` and the D fractions of L+ and OL- in the mixture."""
    pkw = 670.86 - 34691.6 / t - 105.15 * np.log(t) + 0.10757 * t + 2358000 / t**2
    pkx = pkw + 0.7282 * x + 0.05122 * x**2 + 0.0826 * x**3
    pl = ph_read * pkx / pkw
    f_l = x * 0.69 / (1 - x + x * 0.69)
    f_ol = x * 0.47 / (1 - x + x * 0.47)
    return 10.0**-pl, 10.0 ** (pl - pkx), f_l, f_ol


def _ionised(protonated, neutral, pkc: float, pl: float) -> tuple[float, ...]:
    """A pH-dependent factor: log10 of the forms' factors weighted by their populations."""
    p, n = np.asarray(protonated), np.asarray(neutral)
    return tuple(np.log10((10.0 ** (p - pl) + 10.0 ** (n - pkc)) / (10.0**-pkc + 10.0**-pl)))


def _tables(t: float, pl: float) -> dict[str, dict]:
    """The factor table for amides in H2O-like (``'H'``) and D2O-like (``'D'``) solvent: the
    side-chain pKc values of D, E and H (and so of the C-terminal carboxyl) differ."""
    out = {}
    for solvent, k in (("H", 0), ("D", 1)):
        table = dict(_FACTORS)
        pkc = {}
        for aa, (protonated, neutral, ref) in _CHARGED.items():
            pkc[aa] = -np.log10(10.0 ** ref[k] * _arrhenius(t, _T_REF_PKC, ref[2 + k]))
            table[aa] = _ionised(protonated, neutral, pkc[aa], pl)
        ct_acid = np.log10((10.0 ** (_CT_ACID[0] - pl) + 10.0 ** (_CT_ACID[1] - pkc["E"]))
                           / (10.0 ** -pkc["E"] + 10.0**-pl))
        out[solvent] = {"table": table, "ct": (float(ct_acid), _CT_BASE)}
    return out


def intrinsic_rates(
    sequence: Sequence | str,
    conditions: ExchangeConditions,
    *,
    start: int | None = None,
    n_acetyl: bool = False,
    c_amide: bool = False,
) -> IntrinsicRates:
    """Intrinsic forward and back exchange rates of every backbone amide of ``sequence`` in the
    solvent of ``conditions``.

    ``sequence``: a `Sequence` (numbered from its ``start``) or a one-letter string (numbered
    from ``start``, default 1), standard residues only. ``n_acetyl``: the N-terminus is
    acetylated (residue 1 then has an amide); ``c_amide``: the C-terminus is an amide. By
    default both termini are free, as in an expressed protein.
    """
    if isinstance(sequence, Sequence):
        residues = sequence.residues
        first = sequence.start if start is None else start
    else:
        residues = str(sequence).strip().upper()
        first = 1 if start is None else start
    if not residues:
        raise ValueError("empty sequence")
    unknown = sorted(set(residues) - KNOWN_RESIDUES)
    if unknown:
        raise ValueError(f"no intrinsic-rate factors for residue code(s) {', '.join(unknown)}")
    n = len(residues)

    t = conditions.temperature + 273.15
    x = conditions.d2o_fraction
    conc_l, conc_ol, f_l, f_ol = _solvent(t, x, conditions.ph_read)
    pl = -np.log10(conc_l)
    tables = _tables(t, pl)

    kref = {}
    for pair, logs in _LOG_KREF.items():
        k = np.array([10.0**v / 60 for v in logs])
        k *= [_arrhenius(t, _T_REF, _EA[c]) for c in "ABW"]
        if conditions.reference == "3Ala":
            k *= _3ALA
        kref[pair] = k

    def factors(solvent: str) -> tuple[np.ndarray, np.ndarray]:
        tab = tables[solvent]["table"]
        ct_a, ct_b = tables[solvent]["ct"]
        log_a = np.full(n, np.nan)
        log_b = np.full(n, np.nan)
        for i in range(n):
            if i == 0 and not n_acetyl:
                continue
            al, _, bl, _ = tab[residues[i]]
            if i == 0:
                ar, br = _AC
            else:
                _, ar, _, br = tab[residues[i - 1]]
            a, b = al + ar, bl + br
            if i == 1 and not n_acetyl:
                a, b = a + _NT[0], b + _NT[1]
            if i == n - 1 and not c_amide:
                a, b = a + ct_a, b + ct_b
            log_a[i], log_b[i] = a, b
        return 10.0**log_a, 10.0**log_b

    a_h, b_h = factors("H")  # pairs HH and DH (solvent hydrogen H)
    a_d, b_d = factors("D")  # pairs HD and DD
    hh, dh, hd, dd = (kref[p] for p in ("HH", "DH", "HD", "DD"))  # each (kA, kB, kW)
    kforw = (x * hh[1] * b_h * conc_ol * (1 - f_ol)  # H removed by OH-
             + hd[0] * a_d * conc_l * f_l  # acid catalysis by D+
             + x * hd[1] * b_d * conc_ol * f_ol  # H removed by OD-
             + x * hd[2] * b_d)  # water
    kback = (dh[0] * a_h * conc_l * (1 - f_l)  # acid catalysis by H+
             + (1 - x) * dh[1] * b_h * conc_ol * (1 - f_ol)  # D removed by OH-
             + (1 - x) * dh[2] * b_h  # water
             + (1 - x) * dd[1] * b_d * conc_ol * f_ol)  # D removed by OD-

    approximate = np.zeros(n, dtype=bool)
    if c_amide:
        approximate[-1] = bool(np.isfinite(kforw[-1]))
    return IntrinsicRates(
        residue=np.arange(first, first + n, dtype=np.int64),
        aa=np.array(list(residues), dtype=str),
        kforw=kforw,
        kback=kback,
        approximate=approximate,
        conditions=conditions,
    )
