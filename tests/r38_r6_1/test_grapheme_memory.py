"""N03 grapheme offsets, lexical matching and the occurrence gate (ASCII-only fixtures)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import grapheme_memory as memory


def entry(source, target, support=5, dominance=0.8, ambiguity=0.0):
    return {'source_pattern': list(source), 'target_candidates': [list(target)], 'support': support,
            'dominance': dominance, 'ambiguity': ambiguity, 'confidence': 0.5, 'memory_id': 'm'}


class Graphemes(unittest.TestCase):
    def test_offsets_survive_normalization_and_combining_marks(self):
        text = 'A  \u1000\u1031 B'
        spans = memory.grapheme_spans(text)
        self.assertEqual(spans[0], ('a', 0, 1))
        my = [item for item in spans if item[1] == 3][0]
        self.assertEqual((my[1], my[2]), (3, 5))
        self.assertEqual(text[my[1]:my[2]], '\u1000\u1031')
        self.assertEqual(my[0], '\u1000\u1031')
        self.assertNotIn('', [item[0] for item in spans])
        self.assertEqual(memory.units('word 12.5'), ('word', '12.5'))

    def test_source_extraction_uses_the_pinned_prompt_boundary(self):
        builder = lambda first, second, source: ('translate %s to %s: [%s]' % (first, second, source), None)  # noqa: E731
        prompt = builder('my', 'zh', 'actual source')[0]
        self.assertEqual(memory.source_from_prompt(prompt, 'my-zh', builder), 'actual source')
        with self.assertRaises(RuntimeError):
            memory.source_from_prompt('another prompt', 'my-zh', builder)

    def test_rendered_source_recovery_preserves_chat_scaffolding(self):
        builder = lambda first, second, source: ('translate %s to %s: [%s]' % (first, second, source), None)  # noqa: E731
        render = lambda user: '<user>\n' + user + '\n<assistant>\n'  # noqa: E731
        rendered = render(builder('my', 'zh', 'actual source')[0])
        self.assertEqual(memory.source_from_prompt(rendered, 'my-zh', builder, render=render),
                         'actual source')


class Matching(unittest.TestCase):
    def test_longest_non_overlapping_match(self):
        table = {('a',): entry(('a',), ('x',), support=2),
                 ('a', 'b'): entry(('a', 'b'), ('y', 'z'), support=4),
                 ('b', 'c'): entry(('b', 'c'), ('q',), support=3)}
        matches = memory.select_matches(('a', 'b', 'c'), table)
        self.assertEqual([(m['start'], m['length']) for m in matches], [(0, 2)])
        self.assertEqual(memory.occurs(('x', 'y', 'z'), ('y', 'z')), [1])

    def test_matched_and_unrelated_occurrence_are_separate(self):
        table = {('a', 'b'): entry(('a', 'b'), ('x', 'y'))}
        result = memory.occurrence_diagnosis('a b', 'x y', table, 'c d')
        self.assertEqual(result['matched']['candidate_count'], 1)
        self.assertEqual(result['matched']['target_occurrences'], 1)
        self.assertEqual(result['unrelated']['candidate_count'], 0)
        rows = [dict(result, direction='zh-my')]
        summary = memory.summarize_diagnosis(rows)
        self.assertEqual(summary['zh-my']['occurrence_advantage'], 1.0)
        self.assertEqual(summary['zh-my']['matched']['source_coverage'], 1.0)

    def test_hint_block_is_capped_and_reports_omissions(self):
        matches = [dict(entry(('a',), ('x',)), memory_id='m%d' % i) for i in range(10)]
        text, count, omitted = memory.hint_block(matches)
        self.assertEqual((count, omitted), (8, 2))
        self.assertLessEqual(len(text.encode('utf-8')), 2048)
        self.assertNotIn('reference', text)
        long = [dict(entry(('a' * 2000,), ('x' * 2000,)), memory_id='long')]
        text, count, omitted = memory.hint_block(long)
        self.assertEqual((count, omitted), (0, 1))
        self.assertLessEqual(len(text.encode('utf-8')), 2048)

    def test_generation_gate_is_not_a_quality_claim(self):
        good = {'matched': {'sentences_with_candidates': 8, 'candidates': 20, 'occurrence_rate': 0.3,
                            'source_coverage': 0.05}, 'occurrence_advantage': 0.1}
        summary = {direction: good for direction in memory.DIRECTIONS}
        self.assertTrue(memory.generation_eligible(summary, []))
        for field, value in (('sentences_with_candidates', 7), ('candidates', 19),
                             ('occurrence_rate', 0.29), ('source_coverage', 0.04)):
            changed = {direction: dict(good, matched=dict(good['matched'], **{field: value}))
                       for direction in memory.DIRECTIONS}
            self.assertFalse(memory.generation_eligible(changed, []))


if __name__ == '__main__':
    unittest.main()
