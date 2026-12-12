import unittest

from mkagent.eval_road_student import paired, summary


def row(policy, seed, *, speed=10., status="ok", outcome="loss"):
    return dict(policy=policy, seed=seed, track="test", slot=0, sample=False,
                domain="novel", bots=1, status=status, clean_m_s=speed, clean_m=500.,
                finished=outcome != "dnf", clean_finish=False, exits=1,
                offroad_s=2., outcome=outcome)


class RoadEvalTests(unittest.TestCase):
    def test_paired_only_uses_valid_matching_scenarios(self):
        rows = [row("b", 1, speed=15.), row("2170", 1, speed=12.),
                row("b", 2), row("2170", 2, status="timeout"), row("b", 3)]
        result = paired(rows, ("b", False), ("2170", False))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["clean_m_s_delta"], 3.)

    def test_summary_does_not_count_infrastructure_failure_as_dnf(self):
        rows = [row("b", 1, outcome="win"), row("b", 2, outcome="dnf"),
                row("b", 3, status="error")]
        result, = summary(rows)
        self.assertEqual((result["valid"], result["errors"]), (2, 1))
        self.assertEqual((result["wins"], result["dnf"]), (1, 1))
        self.assertEqual(result["exits_per_km"], 2.)


if __name__ == "__main__":
    unittest.main()
