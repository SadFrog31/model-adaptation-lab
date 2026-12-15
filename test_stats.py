import copy
import json
import math
import unittest
from pathlib import Path

import stats

DECISION = json.loads(Path("v2/decision.json").read_text())
POSTHOC = json.loads(Path("v2/posthoc.json").read_text())


class SignTest(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(stats.sign_test(0, 0), 1.0)
        self.assertEqual(stats.sign_test(3, 0), 0.25)
        self.assertEqual(stats.sign_test(0, 3), 0.25)
        self.assertAlmostEqual(stats.sign_test(6, 2), 74 / 256)
        self.assertEqual(stats.sign_test(4, 4), 1.0)
        self.assertAlmostEqual(stats.sign_test(16, 0), 2 / 2**16)

    def test_symmetric_and_bounded(self):
        for wins in range(8):
            for losses in range(8):
                p = stats.sign_test(wins, losses)
                self.assertEqual(p, stats.sign_test(losses, wins))
                self.assertTrue(0 < p <= 1)


class Wilson(unittest.TestCase):
    def test_interval_contains_estimate(self):
        for k in range(33):
            low, high = stats.wilson(k, 32)
            self.assertTrue(0 <= low <= k / 32 <= high <= 1)

    def test_reference_value(self):
        # Wilson 95% interval for 14/32, computed independently.
        low, high = stats.wilson(14, 32)
        self.assertTrue(math.isclose(low, 0.282, abs_tol=0.001))
        self.assertTrue(math.isclose(high, 0.607, abs_tol=0.001))


class Report(unittest.TestCase):
    def setUp(self):
        self.report = stats.report(DECISION, POSTHOC)
        self.pairs = {(p["arm"], p["versus"]): p for p in self.report["pairs"]}

    def test_counts_match_published_tables(self):
        clear = {a: v["clear_hits_at_3"][0] for a, v in self.report["arms"].items()}
        self.assertEqual(
            clear,
            {"original": 14, "prompt": 13, "adapted": 17, "identifier": 20, "or": 30},
        )
        exposed = {
            a: v["unsupported_exposed"][0] for a, v in self.report["arms"].items()
        }
        self.assertEqual(exposed["adapted"], 3)
        self.assertEqual(exposed["or"], 16)

    def test_paired_results_match_decision(self):
        lora = self.pairs["adapted", "original"]
        self.assertEqual(lora["wins"], sorted(DECISION["paired"]["original"]["wins"]))
        self.assertEqual(lora["losses"], [])
        self.assertEqual(lora["sign_test_p"], 0.25)
        self.assertFalse(lora["post_hoc"])
        identifier = self.pairs["identifier", "original"]
        self.assertEqual((len(identifier["wins"]), len(identifier["losses"])), (6, 0))
        self.assertTrue(identifier["post_hoc"])

    def test_small_p_values_do_not_round_to_zero(self):
        self.assertGreater(self.pairs["or", "original"]["sign_test_p"], 0)

    def test_decision_is_unchanged(self):
        self.assertEqual(self.report["recommendation"], "do not integrate")
        self.assertIn("unchanged", self.report["note"])

    def test_disagreeing_inputs_are_rejected(self):
        broken = copy.deepcopy(POSTHOC)
        broken["original"]["ids"]["code"].append("invented-code")
        with self.assertRaises(ValueError):
            stats.report(DECISION, broken)


if __name__ == "__main__":
    unittest.main()
