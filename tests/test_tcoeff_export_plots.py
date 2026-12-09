# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from matplotlib.figure import Figure

from nmrtools import compare, export, plots, tcoeff
from nmrtools import peaks as pk
from tests.conftest import make_peaks


@pytest.fixture
def series():
    # residue 1 moves -6 ppb/K, residue 2 moves -2 ppb/K; residue 3 only at two temperatures
    temps = {"t283": 283, "t293": 293, "t303": 303}
    tabs = []
    for s, t in temps.items():
        rows = [("1.hn", 8.0 - 0.006 * (t - 293), 120.0), ("2.hn", 8.5 - 0.002 * (t - 293), 115.0)]
        if t != 303:
            rows.append(("3.hn", 9.0, 125.0))
        tabs.append(make_peaks(s, rows))
    return pk.concat(tabs), temps


def test_temperature_coefficients(series):
    table, temps = series
    tc = tcoeff.temperature_coefficients(table, temps, min_points=3)
    assert tc["label"].tolist() == ["1.HN", "2.HN"]
    np.testing.assert_allclose(tc["tcoeff"], [-6.0, -2.0])
    np.testing.assert_allclose(tc["r2"], 1.0)
    tc2 = tcoeff.temperature_coefficients(table, temps, labels=["2.HN", "3.HN"])
    assert tc2["label"].tolist() == ["2.HN", "3.HN"]


def test_write_pymol_values(tmp_path):
    p = tmp_path / "v.txt"
    export.write_pymol_values({2: 0.1, 4: 0.3}, p)
    assert p.read_text().split() == ["0.1", "-10.0", "0.3"]
    export.write_pymol_values({2: 0.1}, p, residues=range(1, 4))
    assert p.read_text().split() == ["-10.0", "0.1", "-10.0"]


def test_write_pymol_script(tmp_path):
    p = tmp_path / "v.pml"
    export.write_pymol_script({2: 0.1, 4: 0.3}, p, "prot")
    text = p.read_text()
    assert "alter ((prot) and name CA) and resi 4, b=0.3" in text
    assert (
        "spectrum b, white_red, ((prot) and name CA) and b > -9.5, minimum=0.1, maximum=0.3" in text
    )


def test_plots_return_figures(series):
    table, temps = series
    csd = compare.csd_matrix(table)
    csp = compare.csp_matrix(table)
    pairing = csd.pairings[("t283", "t303")]
    per_res = compare.assigned_csp(table, "t283")
    dist = compare.peak_distances(table, "t283", "t303", pairing=pairing)
    figs = [
        plots.plot_score_matrix(csd.score, csd.missing),
        plots.plot_score_matrix(csd.score, csp, other_is_count=False, other_label="CSP"),
        plots.plot_overlay(table, labels=True),
        plots.plot_pair(table, "t283", "t303", pairing),
        plots.plot_residue_bars(per_res, dist, "t303", pairing),
        plots.plot_csp_vs_nearest(per_res, dist, "t303"),
        plots.plot_tcoeff(tcoeff.temperature_coefficients(table, temps)),
    ]
    assert all(isinstance(f, Figure) for f in figs)
