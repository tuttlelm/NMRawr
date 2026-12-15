# SPDX-License-Identifier: GPL-3.0-or-later
"""Spectrum reading (NMRViewJ .nv and .par, NMRPipe and Sparky through nmrglue), the shift
scale, noise estimation and peak picking.

Synthetic files test the formats; the research spectra (``$NMRTOOLS_TESTDATA``, skipped when
absent) check the readers against each other and the picker against hand-picked lists.
"""

import logging
import os
from pathlib import Path

import nmrglue as ng
import numpy as np
import pytest
from scipy.spatial import cKDTree

from nmrtools import io
from nmrtools.io.nmrview import MAGIC, read_nv, read_nv_header, read_par
from nmrtools.io.spectra import read_pipe, read_spectrum, read_ucsf
from nmrtools.picking import NoiseEstimate, estimate_noise, peak_at, pick_peaks, recentre, widths_at
from nmrtools.spectrum import Axis, Spectrum, axis_nucleus

DATA = Path(os.environ.get("NMRTOOLS_TESTDATA", "/data/tuttle/nmrdata"))
FIMH = DATA / "FimH/10-24-20_15NLDK12_TempStudy/15NK12LD"


# --- a synthetic .nv writer, following the layout in nmrtools.io.nmrview -------------------------


def write_nv(path, data, dims, order="<", header_blocks=None):
    """``data`` in array order (direct dimension last); ``dims`` per dimension, direct first:
    (label, block size, sf, sw, ref_point, ref_ppm). ``header_blocks`` overrides the block
    counts written to the header (they are not used by the reader)."""
    nd = data.ndim
    sizes = list(data.shape[::-1])
    blocks = [d[1] for d in dims]
    nblocks = [-(-s // b) for s, b in zip(sizes, blocks, strict=True)]
    words = np.zeros(512, dtype=order + "i4")
    floats = words.view(order + "f4")
    words[[0, 3, 4, 5, 6]] = [MAGIC, 2048, 0, int(np.prod(blocks)), nd]
    labels = {}
    for k, (label, bsz, sf, sw, refpt, ref) in enumerate(dims):
        o = 256 + 32 * k
        words[[o, o + 1, o + 2, o + 10]] = [sizes[k], bsz, (header_blocks or nblocks)[k], 3]
        floats[[o + 6, o + 7, o + 8, o + 9]] = [sf, sw, refpt, ref]
        labels[4 * (o + 13)] = label.encode()[:16].ljust(16, b"\0")
    raw = bytearray(words.tobytes())
    for at, lab in labels.items():
        raw[at : at + 16] = lab
    padded = np.zeros([nb * b for nb, b in zip(nblocks[::-1], blocks[::-1], strict=True)],
                      dtype=np.float32)  # fmt: skip
    padded[tuple(slice(0, s) for s in data.shape)] = data
    tiles = padded.reshape(*[x for nb, b in zip(nblocks[::-1], blocks[::-1], strict=True)
                             for x in (nb, b)])  # fmt: skip
    tiles = tiles.transpose(*range(0, 2 * nd, 2), *range(1, 2 * nd, 2))
    Path(path).write_bytes(bytes(raw) + tiles.astype(order + "f4").tobytes())


HSQC_DIMS = [("HN", 128, 600.0, 7200.0, 256.0, 4.7), ("15N", 32, 60.8, 2432.0, 64.0, 118.0)]


@pytest.fixture
def hsqc_array():
    rng = np.random.default_rng(0)
    return rng.normal(size=(100, 300)).astype(np.float32)  # 100 x 300: blocks do not divide


def test_nv_round_trip(tmp_path, hsqc_array):
    p = tmp_path / "a.nv"
    write_nv(p, hsqc_array, HSQC_DIMS)
    s = read_nv(p)
    assert s.data.shape == (100, 300)
    np.testing.assert_array_equal(s.data, hsqc_array)
    h, x = s.hsqc_axes()
    assert (h, x) == (1, 0)
    assert s.nucleus_x == "15N" and s.axes[h].nucleus == "1H"
    ah = s.axes[h]
    assert ah.ref_point == 256.0 and ah.ref_ppm == pytest.approx(4.7)
    assert ah.ppm(256) == pytest.approx(4.7)
    assert ah.ppm_per_point == pytest.approx(7200.0 / 600.0 / 300)


@pytest.mark.parametrize("order", ["<", ">"])
def test_nv_byte_order_and_header_block_counts(tmp_path, hsqc_array, order):
    p = tmp_path / "b.nv"
    # header block counts larger than the data, as in many real files
    write_nv(p, hsqc_array, HSQC_DIMS, order=order, header_blocks=[4, 8])
    assert read_nv_header(p)["byte_order"] == order
    np.testing.assert_array_equal(read_nv(p).data, hsqc_array)


def test_nv_3d(tmp_path):
    rng = np.random.default_rng(1)
    a = rng.normal(size=(10, 20, 70)).astype(np.float32)
    dims = [("HN", 32, 600.0, 7000.0, 0.0, 11.0), ("13C", 16, 150.9, 4000.0, 0.0, 70.0),
            ("15N", 8, 60.8, 2000.0, 0.0, 135.0)]  # fmt: skip
    p = tmp_path / "c.nv"
    write_nv(p, a, dims)
    s = read_nv(p)
    np.testing.assert_array_equal(s.data, a)
    assert [ax.nucleus for ax in s.axes] == ["15N", "13C", "1H"]


def test_nv_wrong_size_and_magic(tmp_path, hsqc_array):
    p = tmp_path / "d.nv"
    write_nv(p, hsqc_array, HSQC_DIMS)
    p.write_bytes(p.read_bytes()[:-4])
    with pytest.raises(ValueError, match="bytes"):
        read_nv(p)
    q = tmp_path / "e.nv"
    q.write_bytes(b"\0" * 4096)
    with pytest.raises(ValueError, match="magic"):
        read_nv(q)


PAR = """dim 2 300 100 128 32
sw 1 7300.0
sf 1 600.0
label 1 H1
nucleus 1 H1
sw 2 2432.0
sf 2 60.8
label 2 N15
nucleus 2 N15
complex 2 0
posneg 1
lvl 0.5
scale 1000000.0
ref 1 4.75 257.0
ref 2 118.5 65.0
property protcon 150
property ligcon 37.5
"""


def test_par_applied(tmp_path, hsqc_array):
    p = tmp_path / "f.nv"
    write_nv(p, hsqc_array, HSQC_DIMS)
    (tmp_path / "f.par").write_text(PAR)
    s = read_nv(p)
    ah, ax = s.axes[1], s.axes[0]
    # the .par reference point is 1-based
    assert ah.ref_ppm == 4.75 and ah.ref_point == 256.0
    assert ax.ref_ppm == 118.5 and ax.ref_point == 64.0
    assert ah.sw == 7300.0 and ah.label == "H1" and ax.label == "N15"
    assert s.nucleus_x == "15N"
    assert s.properties == {"protcon": "150", "ligcon": "37.5"}
    assert s.metadata["lvl"] == "0.5" and s.metadata["scale"] == "1000000.0"
    # ignored on request
    s0 = read_nv(p, par=False)
    assert s0.axes[1].ref_ppm == pytest.approx(4.7) and s0.properties == {}


def test_par_with_other_sizes_ignored(tmp_path, hsqc_array, caplog):
    p = tmp_path / "g.nv"
    write_nv(p, hsqc_array, HSQC_DIMS)
    (tmp_path / "g.par").write_text(PAR.replace("dim 2 300 100", "dim 2 512 100"))
    with caplog.at_level(logging.WARNING):
        s = read_nv(p)
    assert "not applied" in caplog.text
    assert s.axes[1].ref_ppm == pytest.approx(4.7)


def test_read_par_bad_line(tmp_path, caplog):
    p = tmp_path / "h.par"
    p.write_text("ref 1 x\nlvl 2\n")
    with caplog.at_level(logging.WARNING):
        par = read_par(p)
    assert "not understood" in caplog.text and par["other"] == {"lvl": "2"}


# --- axes and nuclei -----------------------------------------------------------------------------


def test_axis_ppm_index_round_trip():
    ax = Axis("HN", 1000, 600.0, 6000.0, ref_ppm=4.7, ref_point=500.0)
    assert ax.ppm(500) == pytest.approx(4.7)
    assert ax.ppm(0) == pytest.approx(4.7 + 500 * 0.01)
    assert ax.index(ax.ppm(123.4)) == pytest.approx(123.4)
    assert ax.limits[0] > ax.limits[1]
    assert len(ax.ppm_scale()) == 1000 and ax.hz_per_point == 6.0


@pytest.mark.parametrize(
    "name, nucleus",
    [("HN", "1H"), ("1H", "1H"), ("H1", "1H"), ("N", "15N"), ("N15", "15N"), ("15N", "15N"),
     ("13C", "13C"), ("C13", "13C"), ("CA", "13C"), ("X", None), ("", None), (None, None)],
)  # fmt: skip
def test_axis_nucleus(name, nucleus):
    assert axis_nucleus(name) == nucleus


def test_nucleus_from_frequency():
    a = np.zeros((4, 8), np.float32)
    s = Spectrum(a, (Axis("Y", 4, 60.818, 2000.0, 120.0), Axis("X", 8, 600.133, 6000.0, 9.0)))
    assert [ax.nucleus for ax in s.axes] == ["15N", "1H"]
    s = Spectrum(a, (Axis("Y", 4, 150.9, 2000.0, 40.0), Axis("X", 8, 600.133, 6000.0, 9.0)))
    assert s.nucleus_x == "13C"
    s = Spectrum(a, (Axis("Y", 4, 300.0, 2000.0, 40.0), Axis("X", 8, 600.133, 6000.0, 9.0)))
    assert s.axes[0].nucleus is None
    with pytest.raises(ValueError, match="0 1H axes"):
        Spectrum(a, (Axis("15N", 4, 60.8, 1.0, 0.0), Axis("13C", 8, 150.9, 1.0, 0.0))).hsqc_axes()


def test_spectrum_shape_checked():
    with pytest.raises(ValueError, match="points"):
        Spectrum(np.zeros((4, 8)), (Axis("N", 5, 60.8, 1.0, 0.0), Axis("H", 8, 600.0, 1.0, 0.0)))


def test_with_reference():
    a = np.zeros((4, 8), np.float32)
    s = Spectrum(a, (Axis("N", 4, 60.8, 2000.0, 120.0), Axis("H", 8, 600.0, 6000.0, 9.0)))
    t = s.with_reference(1, 4.7, 4.0)
    assert t.axes[1].ppm(4) == 4.7 and s.axes[1].ref_ppm == 9.0 and t.data is s.data


# --- NMRPipe and Sparky through nmrglue ----------------------------------------------------------


def _udic():
    udic = ng.fileiobase.create_blank_udic(2)
    udic[0].update(size=64, label="15N", obs=60.8, sw=2432.0, car=118.0 * 60.8,
                   complex=False, time=False, freq=True, encoding="states")  # fmt: skip
    udic[1].update(size=256, label="HN", obs=600.0, sw=7200.0, car=4.7 * 600.0,
                   complex=False, time=False, freq=True, encoding="direct")  # fmt: skip
    return udic


def test_pipe_and_ucsf(tmp_path):
    rng = np.random.default_rng(2)
    a = rng.normal(size=(64, 256)).astype(np.float32)
    udic = _udic()
    pdic = ng.pipe.create_dic(udic)
    ng.pipe.write(str(tmp_path / "a.ft2"), pdic, a)
    sp = read_pipe(tmp_path / "a.ft2")
    np.testing.assert_array_equal(sp.data, a)
    assert sp.nucleus_x == "15N" and sp.name == "a"
    # carrier at the centre point (size / 2, 0-based), as nmrglue places it
    assert sp.axes[1].ppm(128) == pytest.approx(4.7, abs=1e-6)
    assert sp.axes[0].ppm(32) == pytest.approx(118.0, abs=1e-5)
    sdic = ng.sparky.create_dic(udic)
    ng.sparky.write(str(tmp_path / "a.ucsf"), sdic, a)
    su = read_ucsf(tmp_path / "a.ucsf")
    np.testing.assert_allclose(su.data, a)
    for x, y in zip(sp.axes, su.axes, strict=True):
        np.testing.assert_allclose(x.ppm_scale(), y.ppm_scale(), atol=1e-4)
    assert isinstance(read_spectrum(tmp_path / "a.ucsf"), Spectrum)
    with pytest.raises(ValueError, match="unknown spectrum type"):
        read_spectrum(tmp_path / "a.txt")
    assert io.read_spectrum is read_spectrum


# --- noise and picking ---------------------------------------------------------------------------


WIDTHS = (2.5, 6.0)  # half-height widths in points, as in the FimH spectra (15N, 1H)


def _gauss2d(shape, peaks, widths=WIDTHS):
    """Sum of 2D Gaussians (centre i0, centre i1, height) on a grid."""
    i0, i1 = np.indices(shape, dtype=float)
    out = np.zeros(shape)
    k = 4 * np.log(2)
    for c0, c1, h in peaks:
        out += h * np.exp(-k * ((i0 - c0) / widths[0]) ** 2 - k * ((i1 - c1) / widths[1]) ** 2)
    return out


def _hsqc(data):
    return Spectrum(
        data.astype(np.float32),
        (
            Axis("15N", data.shape[0], 60.8, 2432.0, 130.0),
            Axis("HN", data.shape[1], 600.0, 3600.0, 10.0),
        ),  # fmt: skip
        name="syn",
    )


PEAKS = [(20.3, 40.6, 100.0), (50.0, 100.2, 60.0), (80.7, 200.5, 30.0), (30.2, 250.9, -50.0)]


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(3)
    data = _gauss2d((128, 300), PEAKS) + rng.normal(scale=1.0, size=(128, 300)) + 5.0
    return _hsqc(data)


def test_noise_estimate(synthetic):
    n = estimate_noise(synthetic)
    assert isinstance(n, NoiseEstimate)
    assert n.sigma == pytest.approx(1.0, rel=0.08)
    assert n.offset == pytest.approx(5.0, abs=0.2)
    assert n.n_tiles == 16 * 16
    assert estimate_noise(synthetic.data, tile=16).n_tiles == 8 * 18
    with pytest.raises(ValueError, match="tile edges"):
        estimate_noise(synthetic.data, tile=(8, 8, 8))


def test_pick_positive(synthetic):
    t = pick_peaks(synthetic, threshold=15)
    assert list(t["peak"]) == [1, 2, 3]
    assert set(t["peaklist"]) == {"syn"} and set(t["nucleus_x"]) == {"15N"}
    h, x = synthetic.axes[1], synthetic.axes[0]
    for (c0, c1, height), r in zip(PEAKS[:3], t.itertuples(), strict=True):
        assert h.index(r.ppm_h) == pytest.approx(c1, abs=0.4)  # noise-limited at SNR 30
        assert x.index(r.ppm_x) == pytest.approx(c0, abs=0.4)
        assert r.intensity == pytest.approx(height, abs=3.0)  # noise sigma 1
        assert r.width_h / h.ppm_per_point == pytest.approx(WIDTHS[1], rel=0.1)
        assert r.width_x / x.ppm_per_point == pytest.approx(WIDTHS[0], rel=0.15)
        assert r.snr == pytest.approx(r.intensity / estimate_noise(synthetic).sigma)


def test_pick_exact_for_gaussians():
    a = _gauss2d((64, 128), [(20.37, 40.81, 100.0), (40.5, 90.5, 70.0)])
    t = pick_peaks(_hsqc(a), noise=0.01)
    h, x = _hsqc(a).axes[1], _hsqc(a).axes[0]
    np.testing.assert_allclose(h.index(t.ppm_h), [40.81, 90.5], atol=1e-6)
    np.testing.assert_allclose(x.index(t.ppm_x), [20.37, 40.5], atol=1e-6)
    np.testing.assert_allclose(t.intensity, [100.0, 70.0], rtol=1e-6)


def test_pick_sign_and_limits(synthetic):
    neg = pick_peaks(synthetic, threshold=15, sign="negative")
    assert len(neg) == 1 and neg["intensity"].iloc[0] < 0
    both = pick_peaks(synthetic, threshold=15, sign="both")
    assert len(both) == 4
    lim = pick_peaks(synthetic, threshold=15, limits={"1H": (9.0, 7.0)})
    h = synthetic.axes[1]
    assert len(lim) == ((h.ppm(np.array([40.6, 100.2, 200.5])) <= 9.0)
                        & (h.ppm(np.array([40.6, 100.2, 200.5])) >= 7.0)).sum()  # fmt: skip
    with pytest.raises(ValueError, match="no 13C axis"):
        pick_peaks(synthetic, limits={"13C": (0, 1)})
    with pytest.raises(ValueError, match="sign"):
        pick_peaks(synthetic, sign="up")
    assert len(pick_peaks(synthetic, threshold=1e6)) == 0


def test_pick_plateau_once():
    a = np.zeros((20, 20))
    a[10, 10] = a[10, 11] = 50.0
    t = pick_peaks(_hsqc(a), noise=1.0)
    assert len(t) == 1


# --- research spectra ----------------------------------------------------------------------------


@pytest.mark.skipif(not (FIMH / "298K/test2.ft").exists(), reason="FimH spectra not present")
def test_fimh_nv_matches_nmrpipe():
    a = read_spectrum(FIMH / "298K/test2.ft")
    b = read_spectrum(FIMH / "298K/298K.nv")
    np.testing.assert_array_equal(a.data, b.data)
    for x, y in zip(a.axes, b.axes, strict=True):
        assert x.nucleus == y.nucleus
        np.testing.assert_allclose(x.ppm_scale(), y.ppm_scale(), atol=1e-5)


HNCA = DATA / "gcn4_1-134/HNCA/2"


@pytest.mark.skipif(not (HNCA / "hnca_gcn4_1-134.nv").exists(), reason="HNCA not present")
def test_3d_nv_matches_nmrpipe_planes():
    # the header block counts of this file are larger than the data's
    a = read_spectrum(HNCA / "ft3/test%03d.ft")
    b = read_spectrum(HNCA / "hnca_gcn4_1-134.nv")
    np.testing.assert_array_equal(a.data, b.data)
    assert [ax.nucleus for ax in b.axes] == ["15N", "13C", "1H"]


@pytest.mark.skipif(not (FIMH / "FimHLD_313K.xpk").exists(), reason="FimH spectra not present")
@pytest.mark.parametrize("temp", ["283K", "298K", "313K"])
def test_fimh_picking_finds_hand_picked_peaks(temp):
    s = read_spectrum(FIMH / f"nv_files/{temp}.nv")
    hand = io.read_xpk(FIMH / f"FimHLD_{temp}.xpk", temp)
    noise = estimate_noise(s)
    # noise against an empty strip (1H 11.0-11.7 ppm)
    hs = s.axes[1].ppm_scale()
    assert noise.sigma == pytest.approx(s.data[:, (hs > 11.0) & (hs < 11.7)].std(), rel=0.05)
    picked = pick_peaks(s, threshold=10, noise=noise)
    tree = cKDTree(np.c_[picked.ppm_h, picked.ppm_x / 5])
    dist, j = tree.query(np.c_[hand.ppm_h, hand.ppm_x / 5])
    found = dist < 0.02
    # the misses are peaks placed by hand on the shoulders of overlapped peaks (283K: 4, 298K: 1)
    assert found.sum() >= len(hand) - 4
    exact = np.abs(picked.ppm_h.to_numpy()[j] - hand.ppm_h.to_numpy()) < 1e-3
    assert exact[found].mean() > 0.9
    # NMRViewJ's intensity is the grid value (x 1e-6 here); ours is the interpolated height
    ratio = picked.intensity.to_numpy()[j][found] / (hand.intensity.to_numpy()[found] * 1e6)
    assert 1.0 <= np.median(ratio) < 1.08  # 3-5% (Gaussian interpolation, ~2-pt 15N lines)


def test_t1_ridges_are_flagged_not_dropped():
    # a strong peak with t1 noise along its 1H column, and a weak real peak on another column
    rng = np.random.default_rng(8)
    shape = (128, 300)
    data = _gauss2d(shape, [(40.0, 100.0, 5000.0), (90.0, 220.0, 40.0)])
    i1 = np.arange(shape[1])
    column = np.exp(-4 * np.log(2) * ((i1 - 100.0) / 6.0) ** 2)  # the strong peak's 1H line
    data += np.outer(rng.normal(scale=40.0, size=shape[0]), column)
    data += rng.normal(scale=1.0, size=shape)
    s = _hsqc(data)
    t = pick_peaks(s, noise=1.0, threshold=10)
    h_strong = float(s.axes[1].ppm(100.0))
    on_line = (t["ppm_h"] - h_strong).abs() < 0.01
    strong = t["intensity"] > 2000
    assert strong.sum() == 1 and not t.loc[strong, "ridge"].any()
    ridges = t[on_line & ~strong]
    assert len(ridges) >= 3 and ridges["ridge"].all()  # t1 noise maxima: flagged
    assert (ridges["comment"] == "possible t1 ridge").all()
    assert (ridges["snr"] > 10).all() and (ridges["snr_column"] < 5).all()
    weak = t[(t["ppm_h"] - float(s.axes[1].ppm(220.0))).abs() < 0.01]
    assert len(weak) == 1 and not weak["ridge"].any()  # a weak real peak elsewhere: kept clean
    dropped = pick_peaks(s, noise=1.0, threshold=10, reject_ridges=True)
    assert len(dropped) == len(t) - int(t["ridge"].sum()) == 2  # the strong and the weak peak


def test_peak_at_picks_one_peak_with_widths(synthetic):
    h, x = synthetic.axes[1], synthetic.axes[0]
    noise = estimate_noise(synthetic)
    # a click a few points off the first peak: its maximum, height and widths
    p = peak_at(synthetic, float(h.ppm(43.0)), float(x.ppm(21.5)), noise)
    assert h.index(p["ppm_h"]) == pytest.approx(40.6, abs=0.4)
    assert x.index(p["ppm_x"]) == pytest.approx(20.3, abs=0.4)
    assert p["intensity"] == pytest.approx(100.0, abs=3.0)
    assert p["width_h"] / h.ppm_per_point == pytest.approx(WIDTHS[1], rel=0.1)
    assert p["width_x"] / x.ppm_per_point == pytest.approx(WIDTHS[0], rel=0.15)
    assert p["snr"] == pytest.approx(p["intensity"] / noise.sigma)
    # a negative peak: the sign of the spectrum where clicked
    q = peak_at(synthetic, float(h.ppm(251.0)), float(x.ppm(30.0)), noise)
    assert q["intensity"] == pytest.approx(-50.0, abs=3.0)
    # nothing near: None
    assert peak_at(synthetic, float(h.ppm(150.0)), float(x.ppm(110.0)), noise) is None
    # widths at a peak's top, as the picker reads them
    w_h, w_x = widths_at(synthetic, p["ppm_h"], p["ppm_x"], noise.offset)
    assert (w_h, w_x) == (p["width_h"], p["width_x"])


def test_recentre_never_moves_two_peaks_onto_one_maximum(synthetic):
    h, x = synthetic.axes[1], synthetic.axes[0]
    noise = estimate_noise(synthetic)
    # peak 10 two points off the first maximum, peak 11 three points off it (a shoulder placed
    # on purpose), peak 12 off the second maximum, peak 13 where there is nothing
    pos = [(42.6, 20.3), (37.6, 20.3), (100.2, 51.5), (150.0, 110.0)]
    out = recentre(synthetic, [float(h.ppm(c1)) for c1, _ in pos],
                   [float(x.ppm(c0)) for _, c0 in pos], noise, ids=[10, 11, 12, 13])
    assert out["moved"].tolist() == [True, False, True, False]
    assert h.index(out.loc[0, "ppm_h"]) == pytest.approx(40.6, abs=0.4)
    assert x.index(out.loc[2, "ppm_x"]) == pytest.approx(50.0, abs=0.4)
    assert out.loc[0, "intensity"] == pytest.approx(100.0, abs=3.0)
    # the one left keeps its place, and says why
    assert h.index(out.loc[1, "ppm_h"]) == pytest.approx(37.6)
    assert "shares its maximum with peak 10" in out.loc[1, "note"]
    assert "no maximum" in out.loc[3, "note"] and np.isnan(out.loc[3, "intensity"])
