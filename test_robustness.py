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

    def test_inference_boundary(self):
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            ev = lab.assistant(tmp)
            db, cases, known = dataset.prepare(tmp, ev.index)
            seen = []

            def spy(question):
                seen.append(question)
                return question

            case = cases[0] | {
                "target": "GOLD_CANARY",
                "id": "ID_CANARY",
                "reference": "REF_CANARY",
            }
            lab.measure([case], db, known, ev, spy)
            self.assertEqual(seen, [case["question"]] * 3)

    def test_v1_summary_trust(self):
        import json
        from unittest.mock import patch

        import gate

        original = Path.read_text

        def altered(path):
            raw = original(path)
            if path.name != "held-adapted.json":
                return raw
            report = json.loads(raw)
            report["overall"]["r3"] = 0
            return json.dumps(report)

        self.assertTrue(gate.decide()["advance"])
        with patch.object(Path, "read_text", altered):
            self.assertFalse(gate.decide()["advance"])

    def test_v2_replay_and_tamper(self):
        import json

        if not (v2.ROOT / "decision.json").is_file():
            self.skipTest("No completed v2 report")
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            ev = lab.assistant(tmp)
            db, cases, _ = v2.prepare(tmp, ev)
            stats = {}
            for arm in v2.ARMS:
                report = json.loads((v2.ROOT / f"{arm}.json").read_text())
                stats[arm] = v2.summarize(arm, report, cases, db, ev)
                report["rows"][0]["r3"] = 2
                with self.assertRaisesRegex(ValueError, "metric mismatch"):
                    v2.summarize(arm, report, cases, db, ev)
            self.assertEqual(
                v2.decide(stats), json.loads((v2.ROOT / "decision.json").read_text())
            )
