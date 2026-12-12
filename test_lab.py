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
