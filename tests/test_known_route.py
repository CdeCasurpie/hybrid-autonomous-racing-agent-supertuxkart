import json

import cv2 as cv
import numpy as np
import pytest

from mkagent.known_route.agent import DirectedCycle, RegisteredRibbon, RouteProvider
from mkagent.known_route.catalog import Catalog, Registration, validate
from mkagent.known_route.lab import measured_hud_scale
from mkagent.known_route.racing_line import build_line
from mkagent.known_route.search_win import winner
from mkagent.minimap_map_observe import HUD_SHAPE


def test_crossing_uses_directed_progress():
    cycle = DirectedCycle(np.array([[10., 10.], [40., 40.], [10., 40.], [40., 10.]]))
    for x in (21., 22., 23.):
        route = cycle.preview(np.array([x, x]), np.pi/4, 35., 1.5)
    assert route is not None
    route = cycle.preview(np.array([25., 25.]), np.pi/4, 35., 3.)
    np.testing.assert_allclose(route.xy[2], [25+np.sqrt(2)]*2)
    assert cycle.previous < 30.


def test_same_heading_overpass_does_not_acquire_and_reset_clears_pending():
    xy = np.array([[5., 20.], [35., 20.], [35., 35.], [5., 35.],
                   [5., 20.2], [35., 20.2], [35., 5.], [5., 5.]])
    cycle = DirectedCycle(xy)
    for _ in range(5):
        assert cycle.locate(np.array([20., 20.]), 0., 1.) is None
    assert cycle.reason == "tramos superpuestos"
    provider = RouteProvider(None, Registration("test", xy, np.eye(2), 1., 1.))
    provider.cycle.pending = 5.
    provider.cycle.streak = 2
    provider.previous = None
    assert provider.cycle.pending is None and provider.cycle.streak == 0


def test_wraparound_and_no_backward_jump():
    xy = np.array([[10., 10.], [40., 10.], [40., 40.], [10., 40.]])
    cycle = DirectedCycle(xy)
    cycle.previous = cycle.total-1.
    assert cycle.locate(np.array([11., 10.]), 0., 2.) == pytest.approx(1.)
    assert cycle.locate(np.array([38., 10.]), 0., 2.) is None


def test_catalog_registers_shift_and_rejects_ambiguous_identity(tmp_path):
    xy = np.array([[20, 20], [70, 20], [70, 65], [32, 75], [20, 50]])
    mask = np.zeros(HUD_SHAPE, np.uint8)
    cv.polylines(mask, [xy.astype(np.int32)], True, 1, 4)
    np.savez(tmp_path/"a.npz", mask=mask, cycle=xy)
    index = tmp_path/"index.json"
    index.write_text(json.dumps(dict(entries=[dict(track="a", file="a.npz",
                                                  reference_px_per_m=.42)])))
    seen = np.roll(mask, 2, axis=1).astype(bool)
    blocked = np.zeros_like(seen)
    match = Catalog(tmp_path).match(seen, ~seen, blocked)
    assert match.track == "a"
    assert match.px_per_m == pytest.approx(.42)
    np.testing.assert_array_equal(match.ribbon.astype(bool), seen)
    np.testing.assert_allclose(match.cycle, xy+[2, 0])
    index.write_text(json.dumps(dict(entries=[dict(track=t, file="a.npz") for t in ("a", "b")])))
    assert Catalog(tmp_path).match(seen, ~seen, blocked) is None
    with pytest.raises(ValueError, match="closure"):
        validate(mask, np.r_[xy, xy[:1]])


def test_hud_scale_independent_of_origin_and_marker_outliers():
    world = np.column_stack((np.linspace(0, 120, 50), np.sin(np.arange(50))*60))
    hud = np.rint(world*.42+[20., 90.])
    hud[[5, 32, 38]] += 20
    result = measured_hud_scale(list(zip(world, hud)))
    assert result["px_per_m"] == pytest.approx(.42, abs=.003)
    assert result["inliers"] == 47


def test_registered_footprint_is_independent_of_live_hud():
    mask = np.zeros(HUD_SHAPE, np.uint8)
    mask[24:30, 50:80] = 1
    footprint = RegisteredRibbon(mask)
    footprint.add(np.zeros((*HUD_SHAPE, 3), np.uint8), None)
    assert footprint.outside_px([61, 27]) == 0.
    assert footprint.outside_px([61, 22]) == pytest.approx(2.)


def test_four_bot_win_requires_finish_and_relevo():
    row = dict(track="scotland", bots=4, difficulty=2, position=1, finished=True, mode="map")
    assert winner(row, "scotland")
    for field, value in (("bots", 3), ("position", 2), ("finished", False),
                         ("difficulty", 0), ("mode", "student"), ("track", "hacienda")):
        assert not winner(dict(row, **{field: value}), "scotland")
    assert not winner(dict(row, mode="race-line", used_racing_line=False), "scotland")


def test_offline_racing_line_smooths_without_crossing_section_bounds():
    heading = np.linspace(0, 2*np.pi, 32, endpoint=False)
    radial = np.column_stack((np.cos(heading), np.sin(heading)))
    center = radial*(36.+.8*np.cos(8*heading))[:, None]
    left, right = center-4*radial, center+4*radial
    sec = np.stack([left, right, np.roll(right, -1, axis=0),
                    np.roll(left, -1, axis=0)], axis=1)
    quads = np.stack([sec[..., 0], np.zeros(sec.shape[:2]), sec[..., 1]], axis=-1)
    t, line, stats = build_line(quads)
    assert np.all(np.diff(t) > 0) and t[0] == 0 and t[-1] < 1
    assert stats["line_bend"] < stats["center_bend"]
    assert 0 < stats["max_offset_m"] <= .32*8+1e-6
    np.testing.assert_allclose(line[0], center[0])


def test_preview_uses_racing_line_without_moving_center_cursor():
    xy = np.array([[10., 10.], [40., 10.], [40., 40.], [10., 40.]])
    cycle = DirectedCycle(xy)
    cycle.previous = 5.
    line = (np.arange(4)/4, xy+[0., 1.])
    route = cycle.preview(np.array([16., 10.]), 0., 15., 1.5, line)
    assert cycle.previous == pytest.approx(6.)
    np.testing.assert_allclose(route.xy[0], [16., 11.])
