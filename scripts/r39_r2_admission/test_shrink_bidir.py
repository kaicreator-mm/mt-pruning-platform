import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shrink_bidir import half_config
from shrink_report import bootstrap


class ShrinkTest(unittest.TestCase):
    def test_half_changes_only_alpha(self):
        c = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "use_rslora": False,
             "use_dora": False, "bias": "none", "rank_pattern": {}, "alpha_pattern": {},
             "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
        out = half_config(c)
        self.assertEqual(out["lora_alpha"], 16)
        self.assertEqual(c["lora_alpha"], 32)
        self.assertEqual({k for k in c if c[k] != out[k]}, {"lora_alpha"})
        with self.assertRaises(ValueError):
            half_config(dict(c, use_rslora=True))

    def test_bootstrap_requires_multiple_families(self):
        pairs = [({"family": "a", "chrfpp": 1}, {"chrfpp": 2})]
        self.assertIsNone(bootstrap(pairs, [([1] * 24, [2] * 24)]))


if __name__ == "__main__":
    unittest.main()
