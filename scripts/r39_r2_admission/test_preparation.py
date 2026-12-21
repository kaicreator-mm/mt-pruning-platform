import hashlib
import importlib.util
import pathlib
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


admit, plan, train, review = [module(x) for x in ("admit", "plan", "train", "review_pack")]


class PreparationTests(unittest.TestCase):
    def test_hash_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            file = root / "a"
            file.write_text("hello", encoding="utf-8")
            self.assertEqual(admit.checked_path(root, "a", admit.digest(file)), file)
            with self.assertRaises(ValueError):
                admit.checked_path(root, "../a", admit.digest(file))
            with self.assertRaises(ValueError):
                admit.checked_path(root, "a", "0" * 64)
        self.assertEqual(admit.text_hash("မြန်မာ"), hashlib.sha256("မြန်မာ".encode()).hexdigest())

    def test_duplicate_ids_fail(self):
        with self.assertRaises(ValueError):
            admit.unique([{"id": "a"}, {"id": "a"}])

    def test_balanced_reproducible_schedule(self):
        rows = [{"id": d + str(i), "direction": d} for d in ("zh-my", "my-zh") for i in range(3)]
        a = plan.schedule(rows, 7, 2, 5)
        self.assertEqual(a, plan.schedule(rows, 7, 2, 5))
        self.assertTrue(all(sum(x.startswith("zh-my") for x in b) == 2 for b in a))
        with self.assertRaises(ValueError):
            plan.schedule(rows[:3], 2, 1, 0)

    def test_length_matched_expansion(self):
        rows = [{"id": "b", "direction": "zh-my", "bucket": "02_existing_A1_review", "response_ids": [1] * 20},
                {"id": "e", "direction": "zh-my", "bucket": "01_expansion_review", "response_ids": [1] * 21},
                {"id": "far", "direction": "zh-my", "bucket": "01_expansion_review", "response_ids": [1] * 50}]
        self.assertEqual(plan.match_expansion([["b", "b"]], rows, 0), [["e", "b"]])

    def test_loss_mask_and_padding(self):
        b = train.collate([{"prompt_ids": [1, 2], "response_ids": [3, 4]},
                           {"prompt_ids": [5], "response_ids": [6]}], 0)
        self.assertEqual(b["labels"], [[-100, -100, 3, 4], [-100, 6, -100, -100]])
        self.assertEqual(b["attention_mask"][1], [1, 1, 0, 0])
        with self.assertRaises(ValueError):
            train.collate([{"prompt_ids": [], "response_ids": [2]}], 0)

    def test_schedule_rates(self):
        self.assertGreater(train.rate(0, 120, .05, .00005), 0)
        self.assertAlmostEqual(train.rate(119, 120, .05, .00005), .000005)

    def test_number_normalization(self):
        self.assertEqual(review.numbers("၁၂ ၃"), ["12", "3"])


if __name__ == "__main__":
    unittest.main()

