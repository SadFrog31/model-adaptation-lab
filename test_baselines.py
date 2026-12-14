import json
import tempfile
import unittest
from pathlib import Path

import baselines


class Controls(unittest.TestCase):
    def test_extract(self):
        self.assertEqual(
            baselines.identifier("Find the body of stitch_glyphs."), "stitch_glyphs"
        )
        self.assertEqual(baselines.identifier("Where is it?"), "Where is it?")

    def test_replay(self):
        with tempfile.TemporaryDirectory() as work:
            self.assertEqual(
                baselines.compare(Path(work)),
                json.loads(Path("v2/posthoc.json").read_text()),
            )
