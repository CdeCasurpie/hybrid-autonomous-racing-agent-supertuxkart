from collections import Counter, deque
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mkagent.minimap_route_relay import JunctionMemory, Turn


class JunctionMemoryTests(unittest.TestCase):
    def graph(self):
        edges = {}
        for direction in (1, -1):
            for y in range(1, 9):
                q = (0, direction*y)
                edges[q] = [((0, direction*(y+1)), None, 1)] if y < 8 else []
        drive = SimpleNamespace(front=SimpleNamespace(center=None))
        base = SimpleNamespace(ribbon=SimpleNamespace(edges=edges), previous=None)
        graph = JunctionMemory(drive, base, shadow=False)
        graph.trace = deque(np.array([(-6., 0.), (-5., 0.), (-4., 0.), (-3., 0.)]))
        graph.last_marker = graph.trace[-1]
        graph.stamp = 200
        return graph

    def test_uses_directed_memory_only_at_unresolved_junction(self):
        graph = self.graph()
        graph.turns = [Turn(np.array([0., 0.]), np.array([-4., 0.]),
                            np.array([1., 0.]), np.array([0., 7.]),
                            np.array([0., 1.]), 40)]
        path = [(-4, 0), (-3, 0), (-2, 0), (-1, 0), (0, 0)]
        choices = [(0., (0, 1), 1.), (0., (0, -1), 1.)]
        with patch("mkagent.minimap_topology.ObservedTrackGraph.choose_arm", return_value=None):
            graph.shadow = True
            self.assertIsNone(graph.choose_arm(path, choices, path))
            self.assertEqual(graph.counts["suggested"], 1)
            graph.shadow = False
            self.assertEqual(graph.choose_arm(path, choices, path), choices[0])
            graph.turns[0].conflicted = True
            self.assertIsNone(graph.choose_arm(path, choices, path))

    def test_interrupt_drops_provisional_data_and_keeps_memory(self):
        graph = self.graph()
        graph.pending = object()
        graph.turns = [object()]
        graph.interrupt()
        self.assertIsNone(graph.pending)
        self.assertIsNone(graph.last_marker)
        self.assertFalse(graph.trace)
        self.assertEqual(len(graph.turns), 1)
        self.assertEqual(graph.counts, Counter(invalidated=1))

    def test_projected_crossing_does_not_merge_two_incoming_arms(self):
        graph = self.graph()
        node = np.zeros(2)
        a = Turn(node, np.array([-4., 0.]), np.array([1., 0.]),
                 np.array([0., 7.]), np.array([0., 1.]), 20)
        b = Turn(node, np.array([0., -4.]), np.array([0., 1.]),
                 np.array([7., 0.]), np.array([1., 0.]), 40)
        graph.turns = [a, b]
        self.assertIs(graph.matches(node, a.approach, a.incoming)[0], a)
        self.assertIs(graph.matches(node, b.approach, b.incoming)[0], b)
        self.assertFalse(graph.matches(node, a.approach, b.incoming))


if __name__ == "__main__":
    unittest.main()
