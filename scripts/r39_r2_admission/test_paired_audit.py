"""Small CPU tests for the paired development audit."""
import unittest

from paired_audit import analyze, pair


def row(key, text):
    return {"key": key, "direction": "my-zh", "family": key, "source_sha256": key,
            "text_reference": "今天会议已经结束", "prompt_ids": [1], "budget": 64,
            "screen": True, "text": text, "chrfpp": 50.0, "finish": "eos",
            "digit_multiset_diff": False}


class PairedAuditTest(unittest.TestCase):
    def test_alignment_rejects_duplicate_and_mismatched_prompt(self):
        a = row("1", "今天")
        with self.assertRaises(ValueError):
            pair([a, a], [a, a])
        b = dict(a, prompt_ids=[2])
        with self.assertRaises(ValueError):
            pair([a], [b])

    def test_identical_outputs_have_zero_delta(self):
        rows = [row(str(i), "今天会议结束") for i in range(8)]
        result = analyze(pair(rows, rows))["my-zh"]
        self.assertEqual(result["rows"], 8)
        self.assertEqual(result["corpus_delta"], 0)
        self.assertEqual(result["tied"], 8)
        self.assertEqual(sum(x["rows"] for x in result["length_quartiles"]), 8)


if __name__ == "__main__":
    unittest.main()
