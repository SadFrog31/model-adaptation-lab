import tempfile
import unittest
from pathlib import Path

import dataset
import lab


class DataTests(unittest.TestCase):
    def test_separation(self):
        _, cases = dataset.generate()
        self.assertEqual(
            [sum(c["split"] == s for c in cases) for s in dataset.SPLITS],
            [150, 50, 100],
        )
        for change in (
            {"split": "held"},
            {"question": cases[1]["question"].upper() + "!"},
            {"target": cases[2]["target"]},
        ):
            with self.assertRaises(ValueError):
                dataset.validate([cases[0] | change, *cases[1:]])

    def test_real_index(self):
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            ev = lab.assistant(tmp)
            db, cases, known = dataset.prepare(tmp, ev.index)
            self.assertEqual(len(known), 420)
            train = cases[:5]
            report = lab.measure(train, db, known, ev, str)
            self.assertEqual(report["overall"]["r3"], 0.75)
            self.assertEqual(report["categories"]["absent"]["empty"], 3)
            failed = lab.measure(train, db, known, ev, lambda q: "")
            self.assertEqual(failed["overall"]["errors"], 15)
            self.assertEqual(failed["overall"]["r3"], 0)
            self.assertEqual(ev.score([["x"]], ["a", "b", "x"])["mrr10"], 1 / 3)

    def test_published_runs(self):
        import gate

        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            ev = lab.assistant(tmp)
            db, cases, _ = dataset.prepare(tmp, ev.index)
            by_id = {c["id"]: c for c in cases}
            for path in Path("results").glob("*-*.json"):
                split, arm = path.stem.split("-")
                report, first = gate.read(split, arm)
                self.assertEqual(ev.summarize(report["rows"]), report["overall"])
                for key, row in first.items():
                    c = by_id[key]
                    if arm == "original":
                        self.assertEqual(row["query"], c["question"])
                    hits = [r["id"] for r in ev.candidates(db, row["query"])]
                    self.assertEqual(row["hits"], hits)
                    for metric, v in ev.score(c["groups"], hits).items():
                        self.assertEqual(row[metric], v)

    def test_reject_incomplete(self):
        from unittest.mock import patch

        import gate

        with (
            patch.object(
                Path,
                "read_text",
                return_value='{"split":"held","arm":"prompt","rows":[]}',
            ),
            self.assertRaises(ValueError),
        ):
            gate.read("held", "prompt")

    def test_absent_regression_vetoes_gain(self):
        from unittest.mock import patch

        import gate

        def fake_read(split, arm):
            report = {
                "overall": {"r3": 1, "r5": 1, "mrr10": 1, "p95_ms": 10},
                "cuda_allocated_mib": 1024,
            }
            rows = {}
            for c in dataset.generate()[1]:
                if c["split"] != split:
                    continue
                row = {"category": c["category"], "hits": []}
                if c["reference"]:
                    score = int(arm == "adapted" or c["category"] != "semantic")
                    row.update(r3=score, mrr10=score)
                elif arm == "adapted":
                    row["hits"] = ["irrelevant"]
                rows[c["id"]] = row
            return report, rows

        with patch.object(gate, "read", fake_read):
            result = gate.decide()
        self.assertTrue(result["checks"]["prompt_gain"])
        self.assertFalse(result["checks"]["prompt_absent"])
        self.assertFalse(result["advance"])
