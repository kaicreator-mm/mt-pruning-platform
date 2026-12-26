import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "mt_corpus_local_admission"))
import l05_quality_rules as q  # noqa: E402
from common import jaccard, norm, norm_hash, shingles, sketch  # noqa: E402
from l06_tokenizer import zawgyi_suspect  # noqa: E402


class TestNormalization(unittest.TestCase):
    def test_norm_strips_punctuation_and_width(self):
        self.assertEqual(norm("你好，世界！"), norm("你好 世界"))
        self.assertEqual(norm("１２ＡＢＣ"), norm("12abc"))
        self.assertNotEqual(norm("နေကောင်းလား"), norm("နေကောင်း"))

    def test_hash_is_of_normalized_text_only(self):
        self.assertEqual(norm_hash("Ａ。"), norm_hash("a"))

    def test_shingles_short_text(self):
        self.assertEqual(shingles("abc"), frozenset(["abc"]))
        self.assertEqual(shingles("abcd"), frozenset(["abcd"]))

    def test_jaccard(self):
        self.assertEqual(jaccard(shingles("abcd"), shingles("abcd")), 1.0)
        self.assertEqual(jaccard(frozenset(), frozenset()), 1.0)
        self.assertEqual(jaccard(frozenset("a"), frozenset("b")), 0.0)

    def test_sketch_is_bottom_k_and_deterministic(self):
        sh = shingles("ကျွန်တော် မနက်ဖြန် ရန်ကုန် ပြန်မယ်")
        self.assertEqual(sketch(sh), sketch(sh))
        self.assertEqual(len(sketch(sh)), min(24, len(sh)))


class TestQualityRules(unittest.TestCase):
    def row(self, zh, my, en=""):
        return {"zh": zh, "my": my, "en": en, "ds": "mobile_v1_0_2"}

    def test_prefix_splice_is_a_near_duplicate(self):
        body = "你好呀，看到你资料里写着看重真诚和情绪稳定，想找个能踏实过日子的人，平时喜欢做饭和散步，周末会去江边走走。"
        a = shingles("正好想起一件事，" + body)
        b = shingles("其实我刚想到，" + body)
        self.assertGreaterEqual(jaccard(a, b), 0.75)

    def test_model_code_must_survive(self):
        f = q.audit(self.row("主体型号是QF-386。", "မော်ဒယ် QF-386 ပါ။"), (0.3, 3.2))
        self.assertFalse([x for x in f if x.startswith("blocking:")])
        f = q.audit(self.row("主体型号是QF-386。", "မော်ဒယ် QF-385 ပါ။"), (0.3, 3.2))
        self.assertIn("blocking:model_code_missing_in_my", f)

    def test_spelled_out_number_is_not_an_error(self):
        f = q.audit(self.row("已经转了120万缅币，你查一下。", "၁၂ သိန်း လွှဲပြီးပြီ ကြည့်ပါ။"), (0.3, 3.2))
        self.assertNotIn("blocking:model_code_missing_in_my", f)
        self.assertIn("lead:numeric_token_differs_zh_my", f)

    def test_bracket_convention_is_not_a_mismatch(self):
        f = q.audit(self.row("【细节核对】尺寸为60×40×25cm。", "[အသေးစိတ်စစ်ဆေးချက်] အတိုင်းအတာက 60×40×25cm ဖြစ်ပြီး။"), (0.3, 3.2))
        self.assertNotIn("blocking:bracket_placeholder_mismatch", f)

    def test_gloss_in_parentheses_is_not_a_speaker_tag(self):
        f = q.audit(self.row("一袋米有24毕（缅升）。", "ဆန်တစ်အိတ်မှာ ၂၄ ပြည်ပါတယ်။"), (0.3, 3.2))
        self.assertNotIn("blocking:speaker_tag_mismatch", f)

    def test_bilingual_row_never_needs_english(self):
        self.assertEqual(q.code_tokens("six"), q.code_tokens("ခြောက်"))

    def test_line_count_and_script(self):
        self.assertIn("blocking:line_count_mismatch", q.audit(self.row("你好\n再见", "မင်္ဂလာပါ။"), (0.3, 3.2)))
        self.assertIn("blocking:cjk_in_myanmar", q.audit(self.row("你好", "你好မင်္ဂလာပါ"), (0.3, 3.2)))


class TestMyanmarUnicode(unittest.TestCase):
    def test_standard_sequences_are_not_zawgyi(self):
        self.assertEqual(zawgyi_suspect("မင်္ဂလာပါနော်၊ ကိစ္စရှင်းပြီးပြီ။"), 0)  # U+1039 virama, asat before visarga/section
        self.assertEqual(zawgyi_suspect("ကျွန်တော် ဖြည်းဖြည်းသွားပါ။"), 0)  # U+103B medial ya, U+103C medial ra

    def test_asat_before_vowel_is_a_suspect(self):
        self.assertEqual(zawgyi_suspect("က်ေ"), 1)

    def test_killed_consonant_plus_kya_syllable_is_standard(self):
        # ယောက်ျား (husband/man): asat + medial ya + vowel. V1 flagged six admitted records as Zawgyi on this.
        self.assertEqual(zawgyi_suspect("ယောက်ျားရေ၊ ကလေးရဲ့ မိဘဆရာအစည်းအဝေးက"), 0)
        self.assertEqual(zawgyi_suspect("ကျွန်တော့ လက်ပ်တော့ Wi-Fi ချိတ်နေပေမဲ့"), 0)

    def test_canonical_order_fault_is_not_nfc(self):
        # ဆယ့် / ထောင့် carry asat before U+1037; NFC gives the standard ဆယ့် / ထောင့်.
        import unicodedata
        bad = "နှစ်ဆယ့်ငါးကျပ်သား"
        self.assertNotEqual(unicodedata.normalize("NFC", bad), bad)
        self.assertEqual(unicodedata.normalize("NFC", bad), "နှစ်ဆယ့်ငါးကျပ်သား")


if __name__ == "__main__":
    unittest.main()
