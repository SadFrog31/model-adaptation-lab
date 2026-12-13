import json
import unittest
from pathlib import Path
from unittest.mock import patch

import decision


def review_with_change(change, name="held-adapted.json"):
    read = Path.read_text

    def altered(path):
        report = json.loads(read(path))
        if path.name == name:
            change(report)
        return json.dumps(report)

    with patch.object(Path, "read_text", altered):
        return decision.review()


class DecisionTests(unittest.TestCase):
    def test_published_decisions(self):
        result = decision.review()
        self.assertEqual(
            result["historical_v1"],
            json.loads(Path("results/decision.json").read_text()),
        )
        self.assertEqual(
            result["robustness_v2"], json.loads(Path("v2/decision.json").read_text())
        )
        self.assertEqual(result["recommendation"], "do not integrate")

    def test_summary_and_cached_scores_cannot_change_decision(self):
        def corrupt(report):
            report["overall"].update(r3=0, r5=0, mrr10=0, p95_ms=5000)
            for row in report["rows"]:
                row.update(r3=0, r5=0, mrr10=0)

        self.assertEqual(review_with_change(corrupt), decision.review())

    def test_passing_summary_cannot_mask_slow_rows(self):
        def slow(report):
            for row in report["rows"][-16:]:
                row["ms"] = 2000

        result = review_with_change(slow)["historical_v1"]
        self.assertFalse(result["checks"]["latency"])
        self.assertFalse(result["advance"])

    def test_passing_summary_cannot_mask_misses(self):
        def miss(report):
            for row in report["rows"]:
                if row["category"] == "exact":
                    row.update(query="nonexistentterm", hits=[])

        result = review_with_change(miss)["historical_v1"]
        self.assertFalse(result["checks"]["recall3"])
        self.assertFalse(result["checks"]["original_exact"])
        self.assertFalse(result["advance"])

    def test_numeric_observations(self):
        for invalid in (True, False, None, float("inf"), float("nan"), 0, -1):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                decision.timings([{"ms": invalid, "repeat": 0}])
        decision.timings([{"ms": 1, "repeat": 0}, {"ms": 0.25, "repeat": 1}])

    def test_boolean_measurements(self):
        with self.assertRaises(ValueError):
            review_with_change(lambda r: r.update(cuda_allocated_mib=True))
        for field, value in (("ms", True), ("repeat", False), ("r3", True)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                review_with_change(
                    lambda r, field=field, value=value: r["rows"][0].update(
                        {field: value}
                    ),
                    "adapted.json",
                )
