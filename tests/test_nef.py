# SPDX-License-Identifier: GPL-3.0-or-later
"""NEF peak lists with every dimension, nmrtools' own list format (docs/GUI.md, "Peak lists",
"Writing")."""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nmrtools import io
from nmrtools.io.nef import NefSource, nef_assignment
from nmrtools.peaklists import ListDim, PeakList
from tests.test_io import XPK
from tests.test_star import NEF

DATA = Path(os.environ.get("NMRTOOLS_TESTDATA", "/data/tuttle/nmrdata"))


def _same_peaks(a: PeakList, b: PeakList) -> None:
    assert [(d.name, d.nucleus) for d in a.dims] == [(d.name, d.nucleus) for d in b.dims]
    for da, db in zip(a.dims, b.dims, strict=True):
        assert da.sf == db.sf or (np.isnan(da.sf) and np.isnan(db.sf))
        assert da.sw == pytest.approx(db.sw, rel=1e-12, nan_ok=True)
    pd.testing.assert_frame_equal(a.peaks, b.peaks)


@pytest.mark.parametrize(
    "label, expected",
    [
        ("11.HN", (".", "11", ".", "H")),
        ("A11.H", (".", "11", "ALA", "H")),
        ("W146.HE1", (".", "146", "TRP", "HE1")),
        ("V12.HG1*", (".", "12", "VAL", "HG1%")),
        ("M-1.HN", (".", "-1", "MET", "H")),
        ("`140.hn", (".", "140", ".", "H")),
        ("?", (".", ".", ".", ".")),
        ("sc1", (".", ".", ".", ".")),
        ("280b.HN", (".", ".", ".", ".")),  # a minor state: no assignment
        ("", (".", ".", ".", ".")),
    ],
)
def test_assignment_from_label(label, expected):
    assert nef_assignment(label) == expected


def test_xpk_list_through_nef_whole(tmp_path):
    (tmp_path / "a.xpk").write_text(XPK)
    pl = io.read_xpk_peaklist(tmp_path / "a.xpk")
    first = int(pl.peaks["peak"].iloc[0])
    pl.update(first, fixed=True, comment='kept by hand, "shoulder"')
    out = tmp_path / "a.nef"
    io.write_nef_peaklist(pl, out)
    text = out.read_text()
    assert "nmrtools_fixed" in text and "nmrtools_dataset     283K.nv" in text
    (back,) = io.read_peaklists_nd(out)
    assert back.name == "a" and isinstance(back.source, NefSource)
    assert back.source.dataset == "283K.nv"
    _same_peaks(pl, back)
    assert back.peaks["fixed"].tolist() == [True, False, False]
    pd.testing.assert_frame_equal(pl.table, back.table)


def test_three_dimensions_and_unknown_values(tmp_path):
    dims = (ListDim("HN", "1H", 600.13, 7200.0), ListDim("15N", "15N", 60.8, 2000.0),
            ListDim("13C", "13C", 150.9, float("nan")))  # fmt: skip
    peaks = pd.DataFrame({
        "peak": [3, 7], "label_0": ["12.HN", "?"], "ppm_0": [8.1, 7.9],
        "label_1": ["12.N", ""], "ppm_1": [120.5, 118.0],
        "label_2": ["12.CA", ""], "ppm_2": [55.25, np.nan],
        "intensity": [1e6, np.nan], "comment": ["", "."],
    })  # fmt: skip
    pl = PeakList("hncacb", dims, peaks)
    io.write_nef_peaklist(pl, tmp_path / "h.nef")
    (back,) = io.read_nef_peaklists(tmp_path / "h.nef")
    assert back.ndim == 3 and back.labels(0).tolist() == ["12.HN", "?"]
    assert np.isnan(back.peaks.loc[1, "ppm_2"]) and np.isnan(back.dims[2].sw)
    assert back.peaks["fixed"].tolist() == [False, False]


def test_nef_from_another_program_reads_whole(tmp_path):
    p = tmp_path / "x.nef"
    p.write_text(NEF)
    shifts, pl = io.read_peaklists_nd(p)
    assert shifts.name == "x_shifts_default" and pl.name == "x" and pl.nuclei == ("1H", "15N")
    assert pl.labels(0).tolist() == ["S0.H", "W1.HE1", ""]
    assert pl.labels(1).tolist() == ["S0.N", "W1.NE1", ""]
    assert pl.peaks["intensity"].tolist() == [1000, 900, 500]
    assert not pl.peaks["fixed"].any()


def test_saved_back_into_a_file_of_several(tmp_path):
    p = tmp_path / "x.nef"
    second = NEF.split("save_nef_nmr_spectrum_hsqc")[1].replace("_hsqc", "_hsqc2")
    p.write_text(NEF + "\nsave_nef_nmr_spectrum_hsqc2" + second)
    a, b = io.read_nef_peaklists(p)
    assert (a.name, b.name) == ("x_hsqc", "x_hsqc2")
    a.update(1, fixed=True)
    io.write_nef_peaklist(a, p)
    # the other list, the shifts and the sequence kept; this list's frame replaced in place
    assert re.findall(r"^save_(\S+)", p.read_text(), re.M) == [
        "nef_nmr_meta_data", "nef_molecular_system", "nef_chemical_shift_list_default",
        "nef_nmr_spectrum_hsqc", "nef_nmr_spectrum_hsqc2"]  # fmt: skip
    a2, b2 = io.read_nef_peaklists(p)
    assert a2.peaks["fixed"].tolist() == [True, False, False]
    _same_peaks(b, b2)
    # elsewhere: a new file with this list alone
    io.write_nef_peaklist(a2, tmp_path / "alone.nef")
    (only,) = io.read_nef_peaklists(tmp_path / "alone.nef")
    assert only.name == "alone"
    assert "nef_molecular_system" not in (tmp_path / "alone.nef").read_text()
    _same_peaks(a2, only)


@pytest.mark.skipif(not DATA.is_dir(), reason="no test data")
def test_real_lists_through_nef(tmp_path):
    """Every readable .xpk among the first 150 under the test data comes back from NEF as read
    (every dimension, label, shift, width, bound, height, comment)."""
    n = 0
    for path in sorted(DATA.rglob("*.xpk"))[:150]:
        try:
            pl = io.read_xpk_peaklist(path)
        except Exception:  # noqa: BLE001 (unreadable lists are tested elsewhere)
            continue
        out = tmp_path / "l.nef"
        io.write_nef_peaklist(pl, out)
        (back,) = io.read_nef_peaklists(out)
        _same_peaks(pl, back)
        n += 1
    assert n > 50
