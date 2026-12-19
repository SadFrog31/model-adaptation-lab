import copy
import json
import math
import unittest
from pathlib import Path
from unittest import mock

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


class HolmAdjust(unittest.TestCase):
    def test_known_vectors(self):
        self.assertEqual(stats.holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        # Ties share the same multiplier rank order but keep a monotone result.
        self.assertEqual(stats.holm_adjust([0.01, 0.01, 0.04]), [0.03, 0.03, 0.04])
        self.assertEqual(stats.holm_adjust([0.5]), [0.5])
        self.assertEqual(stats.holm_adjust([]), [])

    def test_order_preserved(self):
        adjusted = stats.holm_adjust([0.04, 0.01, 0.03])
        self.assertEqual(adjusted, [0.06, 0.03, 0.06])

    def test_never_below_raw_and_capped(self):
        raw = [0.6, 0.02, 0.9, 0.5, 0.001]
        adjusted = stats.holm_adjust(raw)
        for p, q in zip(raw, adjusted):
            self.assertTrue(p <= q <= 1)
        self.assertEqual(adjusted[2], 1.0)

    def test_monotone_in_raw_order(self):
        raw = [0.3, 0.001, 0.2, 0.04, 0.5, 0.01]
        by_raw = sorted(zip(raw, stats.holm_adjust(raw)))
        adjusted = [q for _, q in by_raw]
        self.assertEqual(adjusted, sorted(adjusted))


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


class PairedInterval(unittest.TestCase):
    def test_no_change_is_centred_on_zero(self):
        low, high = stats.paired_interval(10, 0, 0, 32)
        self.assertTrue(low < 0 < high)
        self.assertAlmostEqual(low, -high, places=2)

    def test_contains_difference_and_stays_bounded(self):
        for wins in range(9):
            for losses in range(9):
                low, high = stats.paired_interval(8, wins, losses, 32)
                self.assertTrue(-1 <= low <= (wins - losses) / 32 <= high <= 1)

    def test_reference_values_use_unrounded_limits(self):
        # Computed from unrounded Wilson limits; rounding them first shifts these.
        self.assertEqual(stats.paired_interval(14, 6, 0, 32), [0.051, 0.308])
        self.assertEqual(stats.paired_interval(9, 4, 5, 32), [-0.204, 0.145])

    def test_all_wins_excludes_zero(self):
        low, high = stats.paired_interval(0, 32, 0, 32)
        self.assertGreater(low, 0.8)
        self.assertEqual(high, 1.0)


class FrozenRequestSet(unittest.TestCase):
    def test_universe_matches_protocol(self):
        self.assertEqual((len(stats.CLEAR_IDS), len(stats.UNSUPPORTED_IDS)), (32, 16))
        self.assertFalse(stats.CLEAR_IDS & stats.UNSUPPORTED_IDS)

    def test_unknown_id_is_rejected(self):
        broken = copy.deepcopy(DECISION)
        broken["stats"]["adapted"]["exposure"].append("invented-absent")
        with self.assertRaises(ValueError):
            stats.report(broken, POSTHOC)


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

    def test_effect_size_and_power_fields(self):
        lora = self.pairs["adapted", "original"]
        self.assertEqual(lora["difference"], round(len(lora["wins"]) / 32, 3))
        low, high = lora["difference_interval"]
        self.assertLessEqual(low, lora["difference"])
        self.assertGreaterEqual(high, lora["difference"])
        # With no losses the observed p is the smallest the data could give.
        self.assertEqual(lora["min_possible_p"], lora["sign_test_p"])
        self.assertTrue(self.report["caveats"])

    def test_holm_p_for_every_pair(self):
        self.assertEqual(self.report["family_size"], 6)
        self.assertEqual(len(self.pairs), 6)
        for pair in self.pairs.values():
            self.assertGreaterEqual(pair["holm_p"], pair["sign_test_p"])
            self.assertLessEqual(pair["holm_p"], 1)
        # Smallest raw p is multiplied by the family size.
        self.assertAlmostEqual(
            self.pairs["or", "original"]["holm_p"],
            float(f"{6 * stats.sign_test(30 - 14, 0):.3g}"),
            places=12,
        )

    def test_holm_uses_unrounded_p_values(self):
        with mock.patch.object(stats, "holm_adjust", wraps=stats.holm_adjust) as spy:
            stats.report(DECISION, POSTHOC)
        raw = spy.call_args.args[0]
        # Smallest raw p is 2 / 2**16; rounding it to 3 figures first would shift
        # the adjusted value, so the function must receive the exact number.
        self.assertEqual(min(raw), stats.sign_test(16, 0))
        self.assertNotEqual(min(raw), float(f"{min(raw):.3g}"))

    def test_caveat_mentions_holm(self):
        self.assertTrue(any("Holm" in c for c in self.report["caveats"]))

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
