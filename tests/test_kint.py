# SPDX-License-Identifier: GPL-3.0-or-later
import json
from pathlib import Path

import numpy as np
import pytest

from nmrtools.kint import ExchangeConditions, intrinsic_rates
from nmrtools.sequence import Sequence

GOLDEN = Path(__file__).parent / "golden" / "kint_reference.json"


def test_rates_match_the_reference_code():
    """pacilab/hdx-rates-mixtures with its rounding removed (tests/golden/make_kint_golden.py),
    the code the HDX-NMR notebooks call with rounding: nmrtools does not round (docs/PLAN.md,
    deliberate differences)."""
    data = json.loads(GOLDEN.read_text())
    assert not data["rounded"] and len(data["cases"]) > 100
    for case in data["cases"]:
        cond = ExchangeConditions(case["ph_read"], case["temperature_k"] - 273.15,
                                  case["d2o_fraction"], case["reference"])
        rates = intrinsic_rates(case["sequence"], cond)
        for name in ("kforw", "kback"):
            ref = np.array(case[name])
            mine = getattr(rates, name)
            amide = np.isfinite(mine)
            # the reference gives 0 where there is no amide hydrogen (residue 1, prolines)
            assert np.all(ref[~amide] == 0)
            assert np.allclose(mine[amide], ref[amide], rtol=1e-9, atol=0), case
        assert not np.isfinite(rates.kforw[0])
        assert not np.any(np.isfinite(rates.kforw[rates.aa == "P"]))


def test_pure_solvents_and_the_mixture_equilibrium():
    seq = "GAVLEDHKS"
    d2o = intrinsic_rates(seq, ExchangeConditions(7, 20, 1.0))
    assert np.all(d2o.kback[1:] == 0) and np.all(d2o.k_back[1:] == 0)
    assert np.allclose(d2o.rate, d2o.kforw, equal_nan=True)
    assert np.all(intrinsic_rates(seq, ExchangeConditions(7, 20, 0.0)).kforw[1:] == 0)
    r = intrinsic_rates(seq, ExchangeConditions(2.5, 0, 0.1))
    # an unprotected amide favours D slightly: its equilibrium D fraction is a little above x
    assert np.all((r.equilibrium[1:] > 0.1) & (r.equilibrium[1:] < 0.13))
    # K_back = kback / kforw, and the equilibrium D/H ratio is 1 / K_back
    assert np.allclose(r.k_back, r.kback / r.kforw, equal_nan=True)
    assert np.allclose(r.equilibrium / (1 - r.equilibrium), 1 / r.k_back, equal_nan=True)
    # slowest near pH 2.5 to 3, faster when warm
    alanine = [intrinsic_rates("AAAAA", ExchangeConditions(ph, 0, 0.1)).rate[2]
               for ph in (1.5, 2.8, 5.0)]
    assert alanine[1] < alanine[0] and alanine[1] < alanine[2]
    cold, warm = (intrinsic_rates("AAAAA", ExchangeConditions(2.5, t, 0.1)).rate[2]
                  for t in (0, 25))
    assert warm > 5 * cold
    oligo = intrinsic_rates(seq, ExchangeConditions(7, 20, 0.9, "3Ala"))
    assert np.all(oligo.rate[1:] > intrinsic_rates(seq, ExchangeConditions(7, 20, 0.9)).rate[1:])


def test_fimh_hdx_conditions():
    """The FimH Oct 2026 HDX-NMR conditions: 25 C, reading 5.6 in D2O buffer (x 0.99) and
    about 5.8 in the 50 % mixture (x 0.495). The reading converts by the ionic product, so
    the D2O buffer's pL is close to 6.0 (not 5.6 + 0.4), and the mixture's too."""
    d2o = ExchangeConditions(5.6, 25, 0.99)
    mix = ExchangeConditions(5.8, 25, 0.495)
    assert d2o.pl == pytest.approx(5.94, abs=0.005)
    assert mix.pl == pytest.approx(5.96, abs=0.005)
    # unprotected amides in the 50 % mixture: K_back near 0.8-0.9 (the GLL paper's 0.83 was for
    # its own conditions), equilibrium D fraction just above x
    r = intrinsic_rates("MKVLEDSGTAAHW", mix)
    kb = r.k_back[1:]
    assert np.all((kb > 0.7) & (kb < 1.0))
    assert np.all((r.equilibrium[1:] > 0.5) & (r.equilibrium[1:] < 0.6))


def test_sequence_numbering_and_input():
    cond = ExchangeConditions(7, 20, 0.9)
    seq = Sequence("PEPTIDEKAL", start=-3)
    from_seq = intrinsic_rates(seq, cond)
    assert from_seq.residue.tolist() == list(range(-3, 7)) and from_seq.aa[0] == "P"
    from_text = intrinsic_rates("peptidekal", cond, start=-3)
    assert np.allclose(from_seq.rate, from_text.rate, equal_nan=True)
    assert intrinsic_rates(seq, cond, start=11).residue[0] == 11
    assert from_seq.at([-1, 0]).tolist() == [2, 3]
    with pytest.raises(ValueError, match="not all in"):
        from_seq.at([7])
    table = from_seq.table()
    assert table.columns.tolist() == ["residue", "aa", "kforw", "kback", "rate", "equilibrium",
                                      "k_back", "approximate"]
    assert len(table) == 10 and np.isnan(table.loc[0, "rate"])
    for bad in ("PEPXIDE", "PEPUIDE", ""):
        with pytest.raises(ValueError):
            intrinsic_rates(bad, cond)


def test_termini():
    cond = ExchangeConditions(7, 20, 0.9)
    free = intrinsic_rates("AAAAA", cond)
    acetyl = intrinsic_rates("AAAAA", cond, n_acetyl=True)
    # an acetylated N-terminus gives residue 1 an amide and takes residue 2's N-terminal factor
    assert np.isnan(free.rate[0]) and np.isfinite(acetyl.rate[0])
    assert acetyl.rate[1] < free.rate[1] / 10  # the free amine speeds up residue 2 (base)
    # a C-terminal amide has no carboxyl factor; its last residue is approximate
    amide = intrinsic_rates("AAAAA", cond, c_amide=True)
    assert amide.rate[-1] > free.rate[-1] and amide.approximate.tolist()[-1]
    assert not free.approximate.any()
    assert np.allclose(amide.rate[1:-1], free.rate[1:-1])
    # both terminal factors on a dipeptide's one amide (the reference applies only the first)
    dipeptide = intrinsic_rates("AA", cond).rate[1]
    assert dipeptide != pytest.approx(free.rate[1])
    assert dipeptide == pytest.approx(intrinsic_rates("AA", cond, c_amide=True).rate[1]
                                      * free.rate[-1] / amide.rate[-1], rel=0.5)


def test_terminal_groups_take_the_published_factors():
    """Bai et al. 1993 Table II for the free N-terminus (AR -1.32, BR 1.62 on residue 2); the
    Englander lab's HXrates spreadsheet (row "H3CCO-") for the acetyl group (AR 0.29, BR -0.20
    on residue 1); no factor for a C-terminal amide and no N-terminal factor after an acetyl
    group. For residues without a charged side chain each rate is alpha 10^a + beta 10^b, a and
    b the summed acid and base factors, alpha and beta set by the conditions alone: solved here
    from a free peptide's residues 2 and 3, then used to predict the others (from hxex)."""
    cond = ExchangeConditions(5.0, 20, 0.9)
    free = intrinsic_rates("AAAA", cond)
    acetyl = intrinsic_rates("AAAA", cond, n_acetyl=True, c_amide=True)
    gly = intrinsic_rates("GG", cond, n_acetyl=True, c_amide=True)
    for rate in ("kforw", "kback"):
        k = getattr(free, rate)
        alpha, beta = np.linalg.solve([[10**-1.32, 10**1.62], [1.0, 1.0]], [k[1], k[2]])

        def predict(a, b, alpha=alpha, beta=beta):
            return alpha * 10**a + beta * 10**b

        got = getattr(acetyl, rate)
        assert got[0] == pytest.approx(predict(0.29, -0.20), rel=1e-9)
        assert got[1] == pytest.approx(predict(0.0, 0.0), rel=1e-9)
        assert got[3] == pytest.approx(predict(0.0, 0.0), rel=1e-9)
        got = getattr(gly, rate)
        assert got[0] == pytest.approx(predict(-0.22 + 0.29, -0.03 - 0.20), rel=1e-9)
        assert got[1] == pytest.approx(predict(-0.22 + 0.22, -0.03 + 0.17), rel=1e-9)
    assert acetyl.approximate.tolist() == [False, False, False, True]


def test_conditions():
    for bad in ({"ph_read": 15}, {"temperature": 293.0}, {"d2o_fraction": 90},
                {"reference": "poly"}):
        with pytest.raises(ValueError):
            ExchangeConditions(**{"ph_read": 7, "temperature": 20, "d2o_fraction": 0.9, **bad})
    cond = ExchangeConditions("5.6", 25, 1)
    assert isinstance(cond.ph_read, float) and cond.reference == "PDLA"
