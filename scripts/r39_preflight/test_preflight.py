import unittest
import json
import pathlib
import subprocess
import sys
import tempfile
from audit_splits import normalize, grams
from screen import checks, digits, Groups, norm, sha, file_sha
from tokenize_candidates import encode, prompt


class FakeTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        if add_generation_prompt:
            return [1, 2]
        return [1, 2, 3, 99, 4]


class PreflightTests(unittest.TestCase):
    def test_digits(self):
        self.assertEqual(digits("၁၂ ရက်"), digits("12天"))
        self.assertNotEqual(digits("12"), digits("21"))

    def test_scripts_and_numbers(self):
        self.assertIn("script_target", checks("你好世界", "hello", "zh-my"))
        self.assertIn("digits", checks("今天12点", "ဒီနေ့ ၁၃ နာရီ", "zh-my"))
        self.assertNotIn("digits", checks("今天12点", "ဒီနေ့ ၁၂ နာရီ", "zh-my"))

    def test_normalization(self):
        self.assertEqual(normalize("Hello， world!"), normalize("hello world"))
        self.assertEqual(grams("abcde"), {"abc", "bcd", "cde"})
        self.assertEqual(norm("你好 世界"), "你好世界")

    def test_groups(self):
        g = Groups()
        g.join("c", "b")
        g.join("b", "a")
        self.assertEqual(g.root("c"), g.root("a"))

    def test_template_boundaries(self):
        r = encode(FakeTokenizer(), {"id":"x", "direction":"zh-my", "source":"你好", "target":"မင်္ဂလာပါ"})
        self.assertEqual(r, {"prompt_ids":[1, 2], "response_ids":[3, 99], "tail_ids":[4]})
        self.assertIn("Chinese", prompt("my-zh", "မင်္ဂလာပါ"))

    def test_review_identity(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            queue, audit = root / "queue", root / "audit"
            (queue / "requests").mkdir(parents=True)
            audit.mkdir()
            def put(path, value):
                path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
            source, target = "今天下雨了", "ဒီနေ့ မိုးရွာနေတယ်"
            put(queue / "requests/one.jsonl", {"id":"x", "direction":"zh-my", "source":source, "target":target})
            put(queue / "assignments.jsonl", {"id":"x", "group":"g", "split_proposed":"fit", "track":"A2",
                                               "target_origin":"test", "target_sha256":sha(target)})
            put(queue / "summary.json", {"files":{str(p.relative_to(queue)):file_sha(p)
                for p in (queue / "requests/one.jsonl", queue / "assignments.jsonl")}})
            (audit / "quarantined_groups.jsonl").write_text("")
            put(audit / "summary.json", {"queue_sha256":file_sha(queue / "summary.json"),
                "files":{"quarantined_groups.jsonl":file_sha(audit / "quarantined_groups.jsonl")}})
            decision = {"id":"x", "source_sha256":sha(source), "target_sha256":sha(target),
                        "verdict":"ACCEPT", "reviewer":"test", "evidence":"meaning checked"}
            put(root / "decisions.jsonl", decision)
            cmd = [sys.executable, str(pathlib.Path(__file__).with_name("apply_reviews.py")),
                   "--queue", str(queue), "--audit", str(audit), "--decisions", str(root / "decisions.jsonl")]
            p = subprocess.run(cmd + ["--output", str(root / "good")], capture_output=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            decision["target_sha256"] = "bad"
            put(root / "decisions.jsonl", decision)
            p = subprocess.run(cmd + ["--output", str(root / "bad")], capture_output=True)
            self.assertNotEqual(p.returncode, 0)


if __name__ == "__main__":
    unittest.main()
