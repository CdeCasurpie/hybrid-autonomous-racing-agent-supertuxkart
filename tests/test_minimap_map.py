import unittest
from types import SimpleNamespace

import numpy as np

from mkagent.minimap_map_fusion import MapFusion
from mkagent.minimap_map_observe import HUD_SHAPE, MapObservation, MapObserver
from mkagent.minimap_topology import ObservedRibbon, ObservedTrackGraph


def observation(y, x, positive=0., negative=0., hidden=False, background=50.):
    pos, neg, bg = [np.zeros(HUD_SHAPE, np.float32) for _ in range(3)]
    covered = np.ones(HUD_SHAPE, bool)
    covered[y, x] = hidden
    pos[y, x], neg[y, x], bg[y, x] = positive, negative, background
    return MapObservation(pos, neg, covered, bg)


class VisualMapTest(unittest.TestCase):
    def test_hud_ribbon_uses_compositing_not_fixed_intensity(self):
        observer = MapObserver()
        for background in (25, 105):
            hud = np.full((*HUD_SHAPE, 3), background, np.uint8)
            hud[58:63, 27:122] = round(.50*background + .50*255)
            evidence = observer.observe(hud, ego=(52, 60))
            self.assertGreater(evidence.positive[60, 85], .65)
            self.assertLess(evidence.positive[48, 85], .15)
            self.assertTrue(evidence.occluded[60, 52])
            self.assertEqual(evidence.positive[60, 52], 0.)

    def test_red_line_overlay_keeps_neighbor_support(self):
        hud = np.full((*HUD_SHAPE, 3), 48, np.uint8)
        hud[58:63, 27:122] = 134
        hud[58:63, 72:74] = (22, 22, 140)
        evidence = MapObserver().observe(hud)
        self.assertGreater(evidence.positive[60, 72], .6)
        self.assertFalse(evidence.occluded[60, 72])

    def test_camera_margin_supplies_background_at_hud_edge(self):
        hud = np.full((*HUD_SHAPE, 3), 30, np.uint8)
        hud[136:141, 25:112] = 145
        evidence = MapObserver().observe(hud)
        self.assertGreater(evidence.positive[138, 85], .70)
        self.assertTrue(evidence.occluded[141, 85])

    def test_brown_scenery_is_not_mistaken_for_a_lap_glyph(self):
        hud = np.full((*HUD_SHAPE, 3), (20, 70, 145), np.uint8)
        evidence = MapObserver().observe(hud)
        self.assertFalse(evidence.occluded[60, 72])
        self.assertEqual(evidence.positive[60, 72], 0.)

    def test_multiple_template_matches_exclude_all_seen_icons(self):
        rng = np.random.default_rng(187)
        face = rng.integers(24, 232, (14, 14, 3), dtype=np.uint8)
        opaque = np.ones(face.shape[:2], np.uint8)
        detector = SimpleNamespace(templates={"kart": [(face, opaque, opaque)]})
        hud = np.full((*HUD_SHAPE, 3), 80, np.uint8)
        hud[35:49, 40:54] = face
        hud[61:75, 70:84] = face
        evidence = MapObserver(detector, traffic=True).observe(hud)
        self.assertTrue(evidence.occluded[42, 47])
        self.assertTrue(evidence.occluded[68, 77])
        self.assertFalse(evidence.occluded[70, 112])

    def test_reveals_occluded_pixels_without_erasing_earlier_map(self):
        m = MapFusion()
        for i in range(5):
            m.update(observation(25, 35, positive=1., hidden=True, background=i*20.))
        self.assertEqual(m.views[25, 35], 0.)
        self.assertFalse(m.road[25, 35])
        for _ in range(3):
            m.update(observation(25, 35, positive=1.))
        self.assertTrue(m.candidates[25, 35])
        self.assertFalse(m.road[25, 35])
        for i in range(10):
            m.update(observation(25, 35, negative=1., hidden=True, background=i*20.))
        self.assertTrue(m.candidates[25, 35])

    def test_correlated_weak_evidence_does_not_accumulate_forever(self):
        m = MapFusion()
        for _ in range(40):
            m.update(observation(25, 35, positive=.4))
        self.assertFalse(m.road[25, 35])
        self.assertEqual(m.epochs[25, 35], 1)

    def test_contradictory_visible_views_can_erase_false_positive(self):
        m = MapFusion()
        for _ in range(4):
            m.update(observation(25, 35, positive=1.))
        self.assertTrue(m.candidates[25, 35])
        for background in (10., 30., 70., 110., 20., 40.):
            m.update(observation(25, 35, negative=1., background=background))
        self.assertFalse(m.candidates[25, 35])
        self.assertTrue(m.nonroad[25, 35])

    def test_publishes_multiple_disconnected_bands_but_not_speckle(self):
        m = MapFusion()
        shape = HUD_SHAPE
        pos = np.zeros(shape, np.float32)
        pos[38:41, 20:55] = 1.
        pos[59:62, 40:61] = 1.
        pos[25, 40] = 1.
        o = MapObservation(pos, np.zeros_like(pos), np.zeros(shape, bool), np.full(shape, 25., np.float32))
        for _ in range(4):
            m.update(o)
        self.assertTrue(m.road[39, 32] and m.road[60, 54])
        self.assertTrue(m.candidates[25, 40])
        self.assertFalse(m.road[25, 40])

    def test_close_parallel_bands_are_not_joined(self):
        m = MapFusion()
        m.road[42:45, 20:100] = True
        m.road[46:49, 20:100] = True
        ribbon = ObservedRibbon(m)
        self.assertFalse(ribbon.center[45].any())
        graph = ObservedTrackGraph(ribbon)
        route = graph.preview(np.array([29., 43.]), 0., 45.)
        self.assertIsNotNone(route)
        self.assertTrue((route.xy[:, 1] < 45).all())

    def test_crossing_keeps_heading_only_with_visible_exit(self):
        m = MapFusion()
        m.road[18:65, 42:47] = True
        m.road[39:44, 20:68] = True
        ribbon = ObservedRibbon(m)
        graph = ObservedTrackGraph(ribbon)
        pos = np.array([44., 47.])
        trace = graph.straight_crossing(pos, -np.pi/2, 10.)
        self.assertIsNotNone(trace)
        np.testing.assert_allclose(trace[:, 0], 44.)
        self.assertLess(trace[-1, 1], 39.)
        ribbon.mask[:39] = 0
        ribbon.rebuild()
        self.assertIsNone(graph.straight_crossing(pos, -np.pi/2, 10.))

    def test_rebuild_preserves_local_cursor_when_far_end_changes(self):
        m = MapFusion()
        m.road[42:45, 20:100] = True
        ribbon = ObservedRibbon(m)
        graph = ObservedTrackGraph(ribbon)
        graph.preview(np.array([29., 43.]), 0., 50.)
        past = graph.previous
        ribbon.mask[42:45, 70:100] = 0
        ribbon.rebuild()
        self.assertTrue(graph.cursor_order(past, np.array([34., 43.])))
        self.assertIsNotNone(graph.preview(np.array([34., 43.]), 0., 25.))


if __name__ == "__main__":
    unittest.main()
