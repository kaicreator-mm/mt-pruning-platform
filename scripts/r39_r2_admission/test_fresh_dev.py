"""Tests for the reserved-family selection and overlap checks."""
import unittest

from freeze_fresh_dev import choose
from overlap_audit import Index


def sample(direction, family, i):
    return {"id": f"{direction}-{family}-{i}", "direction": direction, "family_id": family,
            "domain": "test", "source": f"source {direction} {family} {i}",
            "target": f"target {direction} {family} {i}"}


class FreshDevTest(unittest.TestCase):
    def test_exact_overlap_and_direction(self):
        index = Index()
        index.add("my", "မြန်မာ စာကြောင်း")
        self.assertTrue(index.overlaps("my", "မြန်မာ စာကြောင်း"))
        self.assertFalse(index.overlaps("zh", "မြန်မာ စာကြောင်း"))

    def test_whole_family_excluded_and_panel_balanced(self):
        rows = [(sample(d, f"{d}-f{f}", i), "ACCEPT")
                for d in ("my-zh", "zh-my") for f in range(13) for i in range(8)]
        index = Index()
        index.add_pair(rows[0][0])
        panel, reserved = choose(rows, index, set())
        self.assertEqual(len(panel), 192)
        self.assertEqual(len(reserved), 24)
        self.assertNotIn(("my-zh", "my-zh-f0"), {(r["direction"], r["family_id"]) for r in reserved})
        for d in ("my-zh", "zh-my"):
            self.assertEqual(sum(r["direction"] == d for r in panel), 96)
            self.assertEqual(sum(r["direction"] == d and r["screen"] for r in panel), 32)


if __name__ == "__main__":
    unittest.main()
