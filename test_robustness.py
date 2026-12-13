import tempfile
import unittest
from pathlib import Path

import dataset
import lab
import robustness as v2
from audit_v1 import audit


class RobustnessTests(unittest.TestCase):
    def test_audit(self):
        saved = audit(False)
        for overlap in saved["overlap"].values():
            self.assertFalse(
                overlap["question"] or overlap["target"] or overlap["service"]
            )
            self.assertEqual(len(overlap["question_masked"]), 11)
            self.assertEqual(len(overlap["target_masked"]), 10)
        self.assertEqual(saved["scores"]["held-adapted"]["hits_at_3"], 80)

    def test_labels(self):
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            ev = lab.assistant(tmp)
            _db, cases, known = v2.prepare(tmp, ev)
            self.assertEqual(len(known), 32)
            old = {c["question"].casefold() for c in dataset.generate()[1]}
            self.assertFalse(old & {c["question"].casefold() for c in cases})
            for c in cases:
                self.assertNotIn("target", c)
                groups = c["groups"]
                if c["category"] == "ambiguous":
                    self.assertEqual(ev.score(groups, groups[0])["r3"], 0.5)
                    self.assertEqual(ev.score(groups, groups[0] + groups[1])["r3"], 1)
                elif c["category"] == "absent":
                    self.assertEqual(groups, [])
                else:
                    self.assertEqual(len(groups), 1)

    def test_exposure_veto(self):
        a = {
            "clear": {"r3": 1, "r5": 1, "mrr10": 1},
            "timing": {"p95_ms": 100},
            "categories": {"direct": 12},
            "hits": list(range(32)),
            "both": list(range(12)),
            "exposure": [],
        }
        b = a | {"hits": list(range(30))}
        stats = {"original": b, "prompt": b, "adapted": a}
        self.assertTrue(v2.decide(stats)["advance"])
        a["exposure"] = ["missing"]
        self.assertFalse(v2.decide(stats)["advance"])
