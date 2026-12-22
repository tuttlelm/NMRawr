# SPDX-License-Identifier: GPL-3.0-or-later
"""The viewer's parts without Qt: contour lines and their cache, dataset views and planes,
crosshairs, the key map, and the redraw log."""

import logging

import numpy as np
import pytest

pytest.importorskip("contourpy")

from nmrawr.gui import keys  # noqa: E402
from nmrawr.gui.contours import (  # noqa: E402
    ContourCache,
    contour_lines,
    contour_lines_by_level,
    estimate_vertices,
    level_key,
)
from nmrawr.gui.model import (  # noqa: E402
    ContourSettings,
    Crosshairs,
    Dataset,
    DatasetView,
    WindowAxes,
    Workspace,
    dataset_dims,
    default_axes,
    dim_number,
    level_exponent,
    power_of_ten,
)
from nmrawr.gui.timing import RedrawLog  # noqa: E402
from nmrawr.spectrum import Axis, Spectrum  # noqa: E402

H = Axis("HN", 200, 600.0, 2400.0, 10.0, 0.0, "1H")  # 4 ppm from 10 ppm down
N = Axis("15N", 100, 60.8, 60.8 * 30, 135.0, 0.0, "15N")  # 30 ppm from 135 ppm down
C = Axis("13C", 60, 150.9, 150.9 * 60, 75.0, 0.0, "13C")


def gaussian2d(rows: Axis, cols: Axis, peaks, width=(0.4, 0.03)):
    """Gaussian peaks (row ppm, column ppm, height) on the axes' grids; ``width`` in ppm."""
    r, c = np.meshgrid(rows.ppm_scale(), cols.ppm_scale(), indexing="ij")
    z = np.zeros(r.shape)
    for pr, pc, height in peaks:
        z += height * np.exp(-0.5 * (((r - pr) / width[0]) ** 2 + ((c - pc) / width[1]) ** 2))
    return z


def hsqc(peaks=((120.0, 8.0, 100.0),), noise=1.0, seed=0) -> Spectrum:
    z = gaussian2d(N, H, peaks) + np.random.default_rng(seed).normal(scale=noise, size=(100, 200))
    return Spectrum(z, (N, H), name="hsqc")


def three_d(seed=0) -> Spectrum:
    """15N x 13C x 1H: one peak at 15N 120, 13C 55, 1H 8.0."""
    n = N.ppm_scale()[:, None, None]
    c = C.ppm_scale()[None, :, None]
    h = H.ppm_scale()[None, None, :]
    r2 = ((n - 120) / 0.4) ** 2 + ((c - 55) / 0.5) ** 2 + ((h - 8) / 0.03) ** 2
    z = 100 * np.exp(-0.5 * r2)
    z = z + np.random.default_rng(seed).normal(scale=1.0, size=z.shape)
    return Spectrum(z, (N, C, H), name="hncacb")


def test_contour_lines_are_in_ppm_and_separated_by_nan():
    sp = hsqc(noise=0.0)
    xs, ys = (H.ppm(0), -H.ppm_per_point), (N.ppm(0), -N.ppm_per_point)
    lines = contour_lines(sp.data, [50.0], xs, ys)
    assert lines.n_vertices > 10
    ok = np.isfinite(lines.x)
    # the 50 % contour of a Gaussian lies 1.177 widths from the centre
    np.testing.assert_allclose(np.ptp(lines.x[ok]), 2 * 1.177 * 0.03, rtol=0.05)
    np.testing.assert_allclose(np.ptp(lines.y[ok]), 2 * 1.177 * 0.4, rtol=0.05)
    centre = [(v[ok].min() + v[ok].max()) / 2 for v in (lines.x, lines.y)]
    np.testing.assert_allclose(centre, [8.0, 120.0], atol=0.01)
    # two levels: two closed lines, NaN between them
    two = contour_lines(sp.data, [30.0, 60.0], xs, ys)
    assert np.isnan(two.x).sum() == 1


def test_no_lines_above_the_data():
    sp = hsqc(noise=0.0)
    assert contour_lines(sp.data, [1000.0], (0, 1), (0, 1)).empty
    assert contour_lines(sp.data, [], (0, 1), (0, 1)).empty


def test_cache_computes_only_missing_levels():
    sp = hsqc(noise=0.0)
    asked = []

    def compute(levels):
        asked.append(list(levels))
        return contour_lines_by_level(sp.data, levels, (0, 1), (0, 1))

    cache = ContourCache()
    d = Dataset(sp, "a", noise=5.0, top=100.0)
    s = ContourSettings.for_dataset(d, count=4)
    cache.levels(("a",), s.levels(d), compute)
    s.step(1)  # one level step up: three of the four levels are already there
    lines_up = cache.levels(("a",), s.levels(d), compute)
    s.step(-1)  # and back: all four are cached
    cache.levels(("a",), s.levels(d), compute)
    assert [len(a) for a in asked] == [4, 1]
    assert not lines_up.empty
    per_level = cache.level_lines(("a",), s.levels(d), compute)  # one Lines per level
    assert len(per_level) == 4 and per_level[0].n_vertices >= per_level[-1].n_vertices


def test_estimate_vertices_below_the_lowest_level():
    counts = {level_key(v): n for v, n in ((4.0, 100), (8.0, 25), (16.0, 6))}
    # drawn levels count as drawn; one step (half the level) below follows the growth: x4
    assert estimate_vertices(counts, [4.0, 8.0, 16.0]) == pytest.approx(131)
    assert estimate_vertices(counts, [2.0, 4.0, 8.0]) == pytest.approx(400 + 125)
    assert estimate_vertices(counts, [1.0, 2.0, 4.0]) == pytest.approx(1600 + 400 + 100)
    assert estimate_vertices(counts, [32.0]) == pytest.approx(6)  # above: the highest's count
    assert estimate_vertices({}, [1.0]) == 0.0  # nothing drawn: nothing known


def test_cache_bounded_by_vertices():
    cache = ContourCache(max_vertices=40)  # each of these levels has 13-25 vertices
    sp = hsqc(noise=0.0)
    for lv in (10.0, 20.0, 30.0, 40.0, 50.0):
        cache.get(("a", lv), lambda lv=lv: contour_lines(sp.data, [lv], (0, 1), (0, 1)))
    assert len(cache) < 5


def test_default_axes_dimension_1_across_2_up_planes_through_3():
    # as NMRViewJ and NMRPipe count: dimension 1 is the direct one (the last array axis)
    assert default_axes(hsqc()) == (1, 0, None)  # 1H across, 15N up
    assert default_axes(three_d()) == (2, 1, 0)  # 1H across, 13C up, planes through 15N
    assert [dim_number(3, i) for i in range(3)] == [3, 2, 1]


def test_window_axes_by_nucleus_and_z_in_ppm():
    d = Dataset.from_spectrum(three_d())
    axes = WindowAxes.for_dataset(d)
    assert (axes.x, axes.y, axes.z) == ("1H", "13C", "15N")  # dimensions 1, 2, 3
    v = DatasetView.for_axes(d, axes)
    assert (v.x, v.y, v.plane_axis) == (2, 1, 0) and v.planes == (50, 50)  # the middle plane
    # planes through 15N instead: 13C-1H planes; a z range within a plane: the nearest plane
    axes = WindowAxes("1H", "13C", "15N", (120.1, 120.1))
    v = DatasetView.for_axes(d, axes)
    assert (v.x, v.y, v.plane_axis) == (2, 1, 0)
    assert v.plane_data(d).shape == (C.size, H.size)
    assert v.z_ppm(d)[0] == pytest.approx(120.0, abs=0.2) and v.planes[0] == v.planes[1]
    assert v.value_at(d, 8.0, 55.0) == pytest.approx(100, rel=0.1)
    # a wider range: a stack of every plane in it (0.3 ppm apart)
    v.set_z(d, 115.0, 125.0)
    low, high = v.z_ppm(d)
    assert 115.0 <= low < 115.3 and 124.7 < high <= 125.0
    assert len(v.plane_list()) == v.planes[1] - v.planes[0] + 1 == 33  # 124.8 to 115.2
    assert v.value_at(d, 8.0, 55.0) == pytest.approx(100, rel=0.1)  # the largest in the stack
    # stepping keeps the width, in planes of the axis given, and stays within it
    axes.set_z_range(125.0, 115.0)
    assert axes.z_range == (115.0, 125.0)
    assert axes.step_z(N, 1) and axes.z_range == pytest.approx((114.7, 124.7))
    assert axes.step_z(N, -1000) and axes.z_range == pytest.approx((125.0, 135.0))
    assert not axes.step_z(N, -1)
    # a 2D on a 3D window: no planes; a dataset without one of the nuclei: not shown
    h = Dataset.from_spectrum(hsqc())
    assert DatasetView.for_axes(h, WindowAxes("1H", "15N", "13C", (55, 55))).plane_axis is None
    assert DatasetView.for_axes(h, axes) is None  # 1H x 13C


def test_a_repeated_nucleus_offers_each_mapping():
    h1 = Axis("H", 20, 600.0, 6000.0, 12.0, 0.0, "1H")
    noesy = Dataset(Spectrum(np.zeros((20, 30, 40)), (h1, N.__class__(
        "15N", 30, 60.8, 60.8 * 30, 135.0, 0.0, "15N"), H.__class__(
        "HN", 40, 600.0, 2400.0, 10.0, 0.0, "1H")), name="noesy"), "noesy", noise=1.0, top=1.0)
    axes = WindowAxes("1H", "15N", "1H")
    options = dataset_dims(noesy, axes)
    assert options == [(2, 1, 0), (0, 1, 2)]  # the direct 1H (HN) across first
    assert DatasetView.for_axes(noesy, axes, (0, 1, 2)).plane_axis == 2


def test_dataset_noise_and_levels():
    d = Dataset.from_spectrum(hsqc(noise=2.0), "a")
    assert d.noise == pytest.approx(2.0, rel=0.15)
    s = ContourSettings.for_dataset(d)
    lv = s.levels(d)
    assert s.level == lv[0] == pytest.approx(5 * d.noise) and lv[-1] <= d.top < lv[-1] * 1.2
    s.step(2)
    assert s.levels(d)[0] == pytest.approx(5 * 1.2**2 * d.noise)
    assert s.in_noise(d) == pytest.approx(5 * 1.2**2)
    s.level, s.climb, s.count = 30.0, 1.5, 10  # in intensity units
    np.testing.assert_allclose(s.levels(d), 30.0 * 1.5 ** np.arange(10))
    s.automatic(d)  # only the level is reset
    assert (s.level, s.climb, s.count) == (pytest.approx(5 * d.noise), 1.5, 10)


def test_auto_contours_sets_climb_and_lines_to_reach_the_top():
    d = Dataset(hsqc(noise=0.0), "a", noise=1.0, top=1e6)
    s = ContourSettings.for_dataset(d, climb=1.2, count=80)  # level 5; 1.2 to 1e6: 68 lines
    lv = s.levels(d)
    assert len(lv) == 60 and np.allclose(lv[1:] / lv[:-1], 1.2)  # at most 60, climb as set
    s.auto_contours(d)
    # the smallest climb to 0.01 that reaches the top in 60 lines, and the lines it needs, as
    # ordinary settings
    assert s.climb == 1.23 and s.count == 59  # 1.23 rounds up: 59 lines reach the top
    lv = s.levels(d)
    assert lv[-1] <= 1e6 < lv[-1] * s.climb
    assert s.level == 5.0  # the level is kept
    # when 1.2 reaches the top: 1.2, even from a smaller climb
    s.climb = 1.05
    s.level = 1e4
    s.auto_contours(d)
    assert s.climb == 1.2 and s.count == 26  # 1e4 x 1.2^25 = 9.5e5, the 26th line
    lv = s.levels(d)
    assert lv[-1] <= 1e6 < lv[-1] * 1.2
    # a new dataset starts with auto contours from the automatic level
    fresh = ContourSettings.for_dataset(d)
    assert (fresh.level, fresh.climb, fresh.count) == (5.0, 1.23, 59)


def test_level_exponent_puts_the_automatic_level_between_1_and_10():
    def d(noise):
        return Dataset(hsqc(noise=0.0), "a", noise=noise, top=1e9)

    assert level_exponent([d(1.15e5)]) == 5  # automatic level 5.7e5 reads 5.7 x 10^5
    assert level_exponent([d(4e4), d(1.15e5), d(3.4e5)]) == 5  # the median
    assert level_exponent([d(0.01)]) == -2
    assert power_of_ten(5) == "×10⁵" and power_of_ten(-2) == "×10⁻²" and power_of_ten(0) == ""


def test_workspace_reads_each_file_once(tmp_path, monkeypatch):
    calls = []

    def fake_read(path):
        calls.append(path)
        return hsqc()

    monkeypatch.setattr("nmrawr.gui.model.io.read_spectrum", fake_read)
    # the files are fakes: read whole (by the fake), not their axes first
    monkeypatch.setattr("nmrawr.gui.model.io.read_spectrum_axes", lambda path: None)
    ws = Workspace()
    p = tmp_path / "a.nv"
    p.write_text("")
    a = ws.open(p)
    b = ws.open(str(p))
    assert a is b and len(calls) == 1
    c = ws.add(Dataset.from_spectrum(hsqc(), "a"))
    assert c.name == "a (2)"


def test_crosshairs_shared_by_nucleus():
    ch = Crosshairs()
    ch.place("black", {"1H": 8.2, "15N": 120.0})
    ch.place("red", {"1H": 8.0})
    assert ch.get("red", "15N") is None
    assert ch.get("black", "15N") == 120.0
    with pytest.raises(ValueError):
        ch.place("green", {"1H": 1.0})


def test_key_names_and_actions():
    assert keys.normalize_key("Shift++") == "+"
    assert keys.normalize_key("Ctrl+Up") == "Ctrl+Up"
    assert keys.normalize_key("Shift+Ctrl+f") == "Ctrl+Shift+F"
    set1, set2 = keys.KEY_SETS["Set 1"], keys.KEY_SETS["Set 2"]
    in_3d = lambda a: True  # noqa: E731
    in_2d = lambda a: a not in keys.PLANE_ACTIONS  # noqa: E731
    assert keys.action_for(set1, "Up", in_3d) == "plane_next"
    assert keys.action_for(set1, "Up", in_2d) == "pan_up"
    assert keys.action_for(set1, "Shift+Up", in_3d) == "pan_up"
    assert keys.action_for(set2, "Up", in_3d) == "pan_up"
    assert keys.action_for(set2, "PgUp", in_3d) == "plane_next"
    assert keys.action_for(set1, "Shift+PgDown", in_3d) == "plane_prev_10"
    assert keys.action_for(set1, "Ctrl+Up") == "levels_up"
    assert keys.action_for(set1, "Num+8", in_2d) == "pan_up"
    assert keys.action_for(set1, "Num+Up", in_2d) == "pan_up"
    assert keys.action_for(set1, "Shift++") == "zoom_in"
    assert keys.action_for(set1, "F") == "full"
    assert keys.action_for(set1, "Q") is None
    # stepping through the datasets; Shift + comma comes as "Shift+<" on a US keyboard
    assert keys.action_for(set2, ".") == "dataset_next"
    assert keys.action_for(set1, ",") == "dataset_prev"
    assert keys.action_for(set1, "Shift+<") == "dataset_prev_10"
    assert keys.action_for(set1, "Shift+>") == "dataset_next_10"
    # a changed binding
    custom = dict(set1, full=("Home",))
    assert keys.action_for(custom, "Home") == "full" and keys.action_for(custom, "F") is None
    assert all(a in keys.ACTIONS for s in keys.KEY_SETS.values() for a in s)


def test_redraw_log_summarises_gestures(caplog):
    r = RedrawLog("w")
    for ms in (10.0, 20.0, 30.0):
        r.record("pan", ms, 1000)
    with caplog.at_level(logging.INFO, logger="nmrawr.gui.timing"):
        lines = r.flush()
    assert lines == ["w: pan: 3 redraws, median 20.0 ms, max 30.0 ms (1000 vertices)"]
    assert "median 20.0 ms" in caplog.text
    assert r.flush() == [] and len(r.summary()) == 1
