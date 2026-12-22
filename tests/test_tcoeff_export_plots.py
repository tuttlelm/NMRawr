# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from nmrawr import compare, export, plots, tcoeff
from nmrawr import peaks as pk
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


def test_residue_values_selects_atoms_and_states():
    tab = pd.DataFrame(
        {
            "label": ["5.HN", "5.HE1", "5b.HN", "6.HN", "7.HD21", "7.HD22", "8.HN"],
            "csp": [0.1, 0.2, 0.3, np.nan, 0.4, 0.5, 0.6],
        }
    )
    bb = export.residue_values(tab, "csp")
    assert bb[["resid", "atom", "value"]].values.tolist() == [[5, "HN", 0.1], [8, "HN", 0.6]]
    allv = export.residue_values(tab, "csp", atoms=None)
    assert allv["atom"].tolist() == ["HE1", "HN", "HD21", "HD22", "HN"]
    minor = export.residue_values(tab, "csp", state="b")
    assert minor[["resid", "atom", "value"]].values.tolist() == [[5, "HN", 0.3]]
    with pytest.raises(ValueError, match="select one peak list first"):
        export.residue_values(pd.concat([tab, tab]), "csp")


def test_write_pymol_script(tmp_path):
    tab = pd.DataFrame({"label": ["2.HN", "4.HN", "4.HE1", "-3.HN"], "v": [0.0, 0.3, 0.15, 0.3]})
    vals = export.residue_values(tab, "v", atoms=None)
    p = tmp_path / "v.pml"
    scale = export.write_pymol_script(vals, p, "prot and chain A", title="test")
    text = p.read_text()
    assert scale == export.ColorScale("Reds", 0.0, 0.3)
    assert "color grey70, (prot and chain A)" in text
    assert "alter (prot and chain A) and resi 4 and name CA, b=0.3" in text
    assert "alter (prot and chain A) and resi 4 and name NE1, b=0.15" in text
    assert "show spheres, (prot and chain A) and resi 4 and name NE1" in text
    assert "color nmrawr_prot_and_chain_A_" in text and "and resi 2 and name N+CA+C+O" in text
    assert "resi \\-3 and name CA" in text  # negative number escaped
    assert "cmd.count_atoms(s) == 0" in text  # numbering check
    # the same value gets the same colour
    c4 = [ln for ln in text.splitlines() if ln.endswith("resi 4 and name N+CA+C+O")][0]
    cm3 = [ln for ln in text.splitlines() if ln.endswith("resi \\-3 and name N+CA+C+O")][0]
    assert c4.split()[1] == cm3.split()[1]


def _colour_names(text):
    return {ln.split()[1].rstrip(",") for ln in text.splitlines() if ln.startswith("set_color ")}


def test_pymol_colour_names_are_per_selection(tmp_path):
    """Two scripts must not share colour names: PyMOL's ``set_color`` redefines a colour
    everywhere it is used, so sharing them would repaint whichever object was coloured first
    with the other script's palette."""
    vals = pd.DataFrame({"label": ["2.HN", "4.HN"], "v": [0.1, 0.9]})
    tab = export.residue_values(vals, "v")
    scale = export.ColorScale("coolwarm", 0.0, 1.0)
    names = []
    for sample in ("WT and polymer", "L34K and polymer"):
        p = tmp_path / f"{sample.split()[0]}.pml"
        export.write_pymol_script(tab, p, sample, scale=scale)
        names.append(_colour_names(p.read_text()))
    assert names[0] and names[1]
    assert not (names[0] & names[1]), "colour names collide between selections"
    # the same selection is reproducible, and an explicit prefix is honoured
    q = tmp_path / "again.pml"
    export.write_pymol_script(tab, q, "WT and polymer", scale=scale)
    assert _colour_names(q.read_text()) == names[0]
    r = tmp_path / "pref.pml"
    export.write_pymol_script(tab, r, "WT and polymer", scale=scale, color_prefix="mine_c")
    assert _colour_names(r.read_text()) == {"mine_c0", "mine_c1"}


def test_write_pymol_script_numbering_and_clashes(tmp_path):
    p = tmp_path / "v.pml"
    export.write_pymol_script({2: 0.1, 4: 0.3}, p, "prot", offset=-1)
    assert "resi 1 and name CA" in p.read_text() and "resi 3 and name CA" in p.read_text()
    export.write_pymol_script({2: 0.1, 4: 0.3}, p, "prot", mapping={2: 102}, offset=0)
    assert "resi 102 and name CA" in p.read_text() and "resi 4 and name CA" in p.read_text()
    nh2 = pd.DataFrame({"resid": [7, 7], "atom": ["HD21", "HD22"], "value": [0.4, 0.5]})
    with pytest.raises(ValueError, match="7.HD21 -> ND2"):
        export.write_pymol_script(nh2, p, "prot")


def test_color_scale_bins():
    cont = export.ColorScale("Reds", 0.0, 1.0)
    binned = export.ColorScale("Reds", 0.0, 1.0, bins=2)
    assert not np.allclose(cont.rgb([0.1]), cont.rgb([0.4]))
    np.testing.assert_allclose(binned.rgb([0.1]), binned.rgb([0.4]))
    np.testing.assert_allclose(cont.rgb([2.0]), cont.rgb([1.0]))  # clipped


def test_plot_tcoeff_side_chains(series):
    table, temps = series
    tc = tcoeff.temperature_coefficients(table, temps)
    extra = tc.iloc[:1].assign(label="1.HE1", atom="HE1")
    tc = pd.concat([tc, extra], ignore_index=True)
    labels = lambda f: [t.get_text() for t in f.axes[0].get_xticklabels()]  # noqa: E731
    assert "1.HE1" not in labels(plots.plot_tcoeff(tc))
    assert "1.HE1" in labels(plots.plot_tcoeff(tc, side_chains=True))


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
        plots.plot_colorbar(export.ColorScale("Reds", 0, 0.3, bins=6), "CSP, ppm"),
    ]
    assert all(isinstance(f, Figure) for f in figs)


def test_pymol_comments_have_no_semicolons(tmp_path):
    """PyMOL splits lines at ";" even inside comments and runs the rest as a command."""
    p = tmp_path / "v.pml"
    export.write_pymol_script({2: 0.1}, p, "prot; and chain A", title="a; b")
    comments = [ln for ln in p.read_text().splitlines() if ln.startswith("#")]
    assert comments and not any(";" in ln for ln in comments)


def test_palettes_titration_in_order_temperature_spread(caplog):
    from nmrawr.plots import SERIES_COLORS, TITRATION_COLORS, palette_colors

    # the owner's titration colours, in order
    assert palette_colors("titration", 6) == ["#000000", "#ff0000", "#00cc33", "#0000ff",
                                              "#ffcc00", "#00cccc"]  # fmt: skip
    with caplog.at_level("WARNING", logger="nmrawr.plots"):
        long = palette_colors("titration", len(TITRATION_COLORS) + 2)
    assert long[-2:] == list(TITRATION_COLORS[:2]) and "colours repeat" in caplog.text
    # temperature: blue cold to red hot, ends kept; interpolated past its length
    temp = palette_colors("temperature", 3)
    assert temp[0] == SERIES_COLORS[0] and temp[-1] == SERIES_COLORS[-1]
    many = palette_colors("temperature", 12)
    assert len(set(many)) == 12 and all(c.startswith("#") and len(c) == 7 for c in many)
    with pytest.raises(ValueError):
        palette_colors("rainbow", 3)
