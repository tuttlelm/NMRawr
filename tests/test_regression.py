# SPDX-License-Identifier: GPL-3.0-or-later
"""nmrtools against the notebook code (tests/reference/csd_analysis_ref.py) on real peak lists.

The peak lists are research data and are not in the repository. They are read from
``$NMRTOOLS_TESTDATA`` (default ``/data/tuttle/nmrdata``); the tests are skipped when a dataset
is not there.

Deliberate differences are applied to the reference's input before it runs: a proton label
written with an N atom (``98.n``, a typo for ``98.hn`` in three FimH lists) is read as the amide,
as nmrtools does. Peaks entered twice at one position (overlapped residues) make the optimal
pairing ambiguous, so pairings and paired distances are compared by peak position.

The reference names each list in its column ``sample``; nmrtools calls that column ``peaklist``.

The reference was checked once to give the same pairings (by peak number) and scores under the
notebooks' pandas 1.5.3 as under the pandas used here (docs/PLAN.md, "Phase 0").
"""

import importlib
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import linregress

from nmrtools import compare, io, tcoeff

DATA = Path(os.environ.get("NMRTOOLS_TESTDATA", "/data/tuttle/nmrdata"))
DATASETS = {
    "fimh_temperature": "FimH/10-24-20_15NLDK12_TempStudy/15NK12LD",
    "ube2w": "Nicole/peaklists_Ube2W",
}


def _reference_module():
    sys.path.insert(0, str(Path(__file__).parent / "reference"))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return importlib.import_module("csd_analysis_ref")
    finally:
        sys.path.pop(0)


@pytest.fixture(scope="module", params=sorted(DATASETS))
def case(request):
    folder = DATA / DATASETS[request.param]
    paths = sorted(folder.glob("*.xpk"))
    if not paths:
        pytest.skip(f"test data not found: {folder}")
    R = _reference_module()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xpks = R.get_allxpks([str(p) for p in paths])
        xpks["HN.L"] = xpks["HN.L"].str.replace(r"^(\d+)\.n$", r"\1.HN", regex=True)
        samples = list(xpks["sample"].unique())
        _, xs = R.get_coords(xpks)
        ref = {
            "xpks": xpks,
            "samples": samples,
            "csd": R.get_csd(xs, samples, penalty=0),
            "csd_pen": R.get_csd(xs, samples, penalty=0.5),
            "csp": R.get_csp(xpks, samples, penalty=0),
            "csp_pen": R.get_csp(xpks, samples, penalty=0.5),
        }
        ref["overlap"] = R.map_csd_to_assignment(xpks, ref["csd"], samples, samples)
    table = io.load_peaklists(paths)
    return request.param, ref, table


def _peak_ids(xpks, sample):
    return xpks[xpks["sample"] == sample]["pk"].astype(int).to_numpy()


def _positions(table, sample):
    """Peak number -> (ppm_h, ppm_x) for one peak list of an nmrtools table."""
    rows = table[table["peaklist"] == sample]
    return dict(zip(rows["peak"], zip(rows["ppm_h"], rows["ppm_x"], strict=True), strict=True))


def test_same_samples_and_peaks(case):
    _, ref, table = case
    assert list(dict.fromkeys(table["peaklist"])) == ref["samples"]
    for s in ref["samples"]:
        r = ref["xpks"][ref["xpks"]["sample"] == s].copy()
        r["pk"] = r["pk"].astype(int)
        r = r.set_index("pk").sort_index()
        m = table[table["peaklist"] == s].set_index("peak").sort_index()
        assert m.index.tolist() == r.index.tolist()
        np.testing.assert_allclose(m["ppm_h"], r["HN.P"].astype(float))
        np.testing.assert_allclose(m["ppm_x"], r["15N.P"].astype(float))
        ref_labels = r["HN.L"].replace({"": None, "?.unk": None})
        assert m["label"].tolist() == ref_labels.tolist()


@pytest.mark.parametrize("penalty, key", [(0.0, "csd"), (0.5, "csd_pen")])
def test_csd_scores(case, penalty, key):
    _, ref, table = case
    r = compare.csd_matrix(table, ref["samples"], penalty=penalty)
    np.testing.assert_allclose(r.score.to_numpy(), ref[key]["score2d"], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(r.missing.to_numpy(), ref[key]["missing2d"])


def test_csd_pairings_by_position(case):
    _, ref, table = case
    r = compare.csd_matrix(table, ref["samples"])
    for k, rows in ref["csd"]["row_idx"].items():
        sample, reference = k.split("_vs_")
        cols = ref["csd"]["col_idx"][k]
        pos_r, pos_s = _positions(table, reference), _positions(table, sample)
        ids_r = _peak_ids(ref["xpks"], reference)[rows]
        ids_s = _peak_ids(ref["xpks"], sample)[cols]
        expected = sorted((pos_r[a], pos_s[b]) for a, b in zip(ids_r, ids_s, strict=True))
        pairs = r.pairings[(reference, sample)].pairs
        got = sorted(
            (pos_r[a], pos_s[b]) for a, b in zip(pairs["peak_ref"], pairs["peak"], strict=True)
        )
        assert got == expected, k


def test_csp_scores(case):
    _, ref, table = case
    m = compare.csp_matrix(table, ref["samples"])
    np.testing.assert_allclose(
        m.to_numpy(), ref["csp"]["score2d"], rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_csp_penalty_counts_unshared_labels(case):
    """Deliberate difference: the penalty counts labels found in only one list (the notebooks
    used the difference in label counts). Expected values use the notebook's per-label CSPs."""
    _, ref, table = case
    m = compare.csp_matrix(table, ref["samples"], penalty=0.5)
    xp = ref["xpks"]
    sets = {s: set(xp[(xp["sample"] == s)]["HN.L"]) - {"", "?.unk"} for s in ref["samples"]}
    for r in ref["samples"]:
        rc = ref["csp"]["all_csps"][r]
        for i, s in enumerate(ref["csp"]["samp"][r]):
            if i == 0 or rc.empty:
                continue
            vals = rc[f"ddHNavg_{i}"].astype(float).dropna()
            if vals.empty:
                assert np.isnan(m.loc[r, s])
                continue
            unshared = len(sets[r] ^ sets[s])
            expected = (vals.sum() + 0.5 * unshared) / (len(vals) + unshared)
            assert m.loc[r, s] == pytest.approx(expected, rel=1e-12), (r, s)


def test_per_label_csp(case):
    _, ref, table = case
    for r in ref["samples"]:
        rc = ref["csp"]["all_csps"][r]
        if rc.empty:
            continue
        mine = compare.assigned_csp(table, r, ref["samples"])
        for i, s in enumerate(ref["csp"]["samp"][r]):
            if i == 0:
                continue
            exp = dict(zip(rc["residue"], rc[f"ddHNavg_{i}"].astype(float), strict=True))
            got = mine[mine["peaklist"] == s].set_index("label")["csp"]
            assert sorted(got.index) == sorted(exp)
            np.testing.assert_allclose(
                got.to_numpy(), [exp[k] for k in got.index], rtol=1e-12, equal_nan=True
            )


def test_nearest_and_paired_distances(case):
    _, ref, table = case
    r = compare.csd_matrix(table, ref["samples"])
    for reference, ov in ref["overlap"].items():
        ov = ov.assign(pk=ov["pk"].astype(int)).set_index("pk")
        for sample in ref["samples"]:
            if sample == reference:
                continue
            k = f"{sample}_vs_{reference}"
            d = compare.peak_distances(
                table, reference, sample, pairing=r.pairings[(reference, sample)]
            ).set_index("peak")
            np.testing.assert_allclose(
                d["nearest"], ov.loc[d.index, f"{k}_CSD"].astype(float), rtol=1e-12
            )
            # paired distances, compared per peak position (duplicates at one position may swap)
            pos = _positions(table, reference)
            key = [pos[p] for p in d.index]
            got = d.assign(pos=key).groupby("pos")["paired"].apply(lambda v: sorted(v.fillna(-1)))
            exp = (
                ov.loc[d.index, f"{k}_pairedCSD"]
                .astype(float)
                .to_frame("paired")
                .assign(pos=key)
                .groupby("pos")["paired"]
                .apply(lambda v: sorted(v.fillna(-1)))
            )
            for p in got.index:
                np.testing.assert_allclose(got[p], exp[p], rtol=1e-12)


def test_temperature_coefficients_match_notebook_fit(case):
    name, ref, table = case
    if name != "fimh_temperature":
        pytest.skip("temperature series only")
    temps = {s: float(s.rsplit("_", 1)[1].rstrip("K")) for s in ref["samples"]}
    reference = "FimHLD_298K"
    xp = ref["xpks"]
    ref_labels = [x for x in xp[xp["sample"] == reference]["HN.L"].unique() if x and x != "?.unk"]
    got = tcoeff.temperature_coefficients(table, temps, labels=ref_labels).set_index("label")
    for lab in ref_labels:
        pts = xp[xp["HN.L"] == lab]
        t = [temps[s] for s in pts["sample"]]
        if len(set(t)) < 2:
            assert lab not in got.index
            continue
        fit = linregress(t, pts["HN.P"].astype(float))
        assert got.loc[lab, "tcoeff"] == pytest.approx(fit.slope * 1000, rel=1e-9), lab
