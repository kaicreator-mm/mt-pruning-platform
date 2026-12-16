import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b01', 'scripts/r38_r6/b03'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import contrast_rows

# An ASCII toy lexicon in the shape of the real one (whose words stay on V100).
TOY = {
    'my-zh': {
        'unit': {'pattern': r'(?<=[0-9])(?:yrs|kg)', 'swap': {'yrs': ['months'], 'kg': ['g']}},
        'time': {'pattern': 'monday|today', 'swap': {'monday': ['sunday'], 'today': ['yesterday']}},
        'entity': {'pattern': 'doctor|police', 'swap': {'doctor': ['nurse'], 'police': ['army']}},
        'negation_swap': {'pattern': 'cannot', 'swap': {'cannot': ['can']}},
        'negation_templates': [{'pattern': r'(?<!n)can\b', 'replacement': 'cannot'}],
        'clause': {'separator': r'[,;]', 'min_chars': 4, 'donor_min_chars': 6, 'join': ''},
        'grammar_templates': []},
    'zh-my': {
        'unit': {'pattern': r'(?<=[0-9]) (?:yrs|kg)', 'swap': {'yrs': ['months'], 'kg': ['g']}},
        'time': {'pattern': 'monday|today', 'swap': {'monday': ['sunday'], 'today': ['yesterday']}},
        'entity': {'pattern': 'doctor|police', 'swap': {'doctor': ['nurse'], 'police': ['army']}},
        'negation_swap': {'pattern': 'cannot', 'swap': {'cannot': ['can']}},
        'negation_templates': [],
        'clause': {'separator': r'[,;]', 'min_chars': 4, 'donor_min_chars': 6, 'join': ' '},
        'grammar_templates': [{'pattern': r' (?:at|by)(?= )', 'replacement': '', 'occurrence': 'last'}]},
}


def corrupted(text, direction='my-zh', seed=1, donor='another translation of some other row'):
    return contrast_rows.corrupted(text, TOY[direction], random.Random(seed), donor)


class CharTokenizer:
    """One token per character; the special tokens are never produced."""

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(c) + 1000 for c in text])

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(i - 1000) for i in ids)


class EditTests(unittest.TestCase):
    def test_a_number_edit_moves_the_last_digit_of_a_run_either_way(self):
        edits = contrast_rows.number_edits('a 12 b 3 and \u1047\u1040 c')
        self.assertEqual([(contrast_rows.apply('a 12 b 3 and \u1047\u1040 c', e), e['category']) for e in edits],
                         [('a 13 b 3 and \u1047\u1040 c', 'number'), ('a 11 b 3 and \u1047\u1040 c', 'number'),
                          ('a 12 b 4 and \u1047\u1040 c', 'number'), ('a 12 b 2 and \u1047\u1040 c', 'number'),
                          ('a 12 b 3 and \u1047\u1041 c', 'number'), ('a 12 b 3 and \u1047\u1049 c', 'number')])

    def test_a_swap_edit_needs_its_lookbehind_and_is_keyed_without_spaces(self):
        rule = TOY['zh-my']['unit']
        edits = contrast_rows.swap_edits('he waited 3 yrs and 4 kg', rule, 'unit')
        self.assertEqual([e['replacement'] for e in edits], [' months', ' g'])   # the space before is kept
        self.assertEqual(contrast_rows.apply('he waited 3 yrs and 4 kg', edits[0]), 'he waited 3 months and 4 kg')
        self.assertEqual([e["start"] for e in edits], [11, 21])
        self.assertEqual(contrast_rows.swap_edits('3yrs', rule, 'unit'), [])      # no space before the unit
        self.assertEqual(contrast_rows.swap_edits('3 kg extra', rule, 'unit')[0]['start'], 1)   # the space is part of the match

    def test_a_template_edit_takes_the_first_or_the_last_match_and_honours_exclusions(self):
        rule = {'pattern': 'can', 'replacement': 'cannot'}
        self.assertEqual(contrast_rows.apply('can a can', contrast_rows.template_edits('can a can', rule, 'x')[0]),
                         'cannot a can')
        last = dict(rule, occurrence='last')
        self.assertEqual(contrast_rows.apply('can a can', contrast_rows.template_edits('can a can', last, 'x')[0]),
                         'can a cannot')
        excluded = dict(rule, exclude=['an'])
        self.assertEqual(contrast_rows.template_edits('can a can', excluded, 'x'), [])
        self.assertEqual(contrast_rows.template_edits('cannot', {'pattern': 'yes', 'replacement': 'no'}, 'x'), [])

    def test_an_omission_drops_a_clause_and_joins_as_the_rule_says(self):
        text = 'aa bb, cc dd, ee ff'
        zh = sorted(contrast_rows.apply(text, e) for e in contrast_rows.omission_edits(text, TOY['my-zh']['clause']))
        self.assertEqual(zh, ['aa bb, ee ff', 'cc dd, ee ff'])
        spaced = 'aa bb , cc dd , ee ff'
        my = sorted(contrast_rows.apply(spaced, e) for e in contrast_rows.omission_edits(
            spaced, dict(TOY['zh-my']['clause'], separator=' , ')))
        self.assertEqual(my, ['aa bb , ee ff', 'cc dd , ee ff'])
        self.assertEqual(contrast_rows.omission_edits('aa, bb, cc', TOY['my-zh']['clause']), [])   # clauses too short

    def test_an_addition_appends_the_donors_translation_once(self):
        rule = TOY['zh-my']['clause']
        edit = contrast_rows.addition_edit('first sentence here', rule, 'a whole other sentence ')[0]
        self.assertEqual((edit['category'], contrast_rows.apply('first sentence here', edit)),
                         ('addition', 'first sentence here a whole other sentence'))
        self.assertEqual(contrast_rows.addition_edit('first sentence here', rule, 'short'), [])
        self.assertEqual(contrast_rows.addition_edit('first sentence here', rule, 'first sentence here'), [])


class ChoiceTests(unittest.TestCase):
    def test_a_unit_error_is_taken_before_a_number_error(self):
        edit, counts = corrupted('he waited 3yrs and 3kg')
        self.assertEqual((edit['category'], counts['number']), ('unit', 4))

    def test_time_entity_and_negation_are_drawn_evenly_where_several_apply(self):
        seen = {corrupted('monday doctor cannot go', seed=seed)[0]['category'] for seed in range(60)}
        self.assertEqual(seen, {'time', 'entity', 'negation'})

    def test_a_dropped_clause_or_particle_precedes_an_added_sentence(self):
        edit, _ = corrupted('aa bb, cc dd')
        self.assertEqual((edit['category'], contrast_rows.apply('aa bb, cc dd', edit)), ('omission', 'cc dd'))
        edit, _ = corrupted('x at y and by z', 'zh-my')
        self.assertEqual((edit['category'], contrast_rows.apply('x at y and by z', edit)), ('grammar', 'x at y and z'))
        edit, _ = corrupted('nothing to corrupt here', donor='a whole other sentence')
        self.assertEqual((edit['category'], contrast_rows.apply('nothing to corrupt here', edit)),
                         ('addition', 'nothing to corrupt herea whole other sentence'))
        self.assertEqual(corrupted('nothing', donor='tiny')[0], None)

    def test_the_choice_depends_on_the_seed_only(self):
        for seed in range(20):
            self.assertEqual(corrupted('monday 3 kg doctor cannot', seed=seed), corrupted('monday 3 kg doctor cannot', seed=seed))
        self.assertTrue(any(corrupted('monday doctor cannot', seed=a)[0]['category']
                            != corrupted('monday doctor cannot', seed=b)[0]['category']
                            for a in range(5) for b in range(5)))
        self.assertEqual(contrast_rows.SEVERITY['grammar'], 'minor')
        self.assertTrue(all(contrast_rows.SEVERITY[c] == 'major' for c in contrast_rows.CATEGORIES if c != 'grammar'))


class BuildTests(unittest.TestCase):
    def rows(self):
        rows = []
        for index, (direction, text) in enumerate(
                [('my-zh', 'on monday 3kg'), ('zh-my', 'cannot go'), ('my-zh', 'aa bb, cc dd'), ('zh-my', 'xx at yy'),
                 ('my-zh', 'plain text here'), ('zh-my', 'and more text')]):
            ids = [1, 2, 3] + [ord(c) + 1000 for c in text] + [contrast_rows.EOS]
            rows.append({'ids': ids, 'start': 3, 'direction': direction, 'group': 'g%d' % index,
                         'token_record_sha256': contrast_rows.stage_rows.digest_ids(ids),
                         'origin': 'ALT_REFERENCE', 'pool': 'normal_translation'})
        return rows

    def test_every_reference_row_gets_one_twin_and_a_label(self):
        pairs, rejected, summary = contrast_rows.build_pairs(self.rows(), TOY, CharTokenizer())
        again = contrast_rows.build_pairs(self.rows(), TOY, CharTokenizer())
        self.assertEqual((pairs, rejected), (again[0], again[1]))
        self.assertEqual((summary['sources'], summary['pairs'], summary['without_a_pair']), (6, 6, 0))
        self.assertEqual(summary['severity'], {'major': 5, 'minor': 1})
        self.assertEqual(summary['categories'], {'my-zh:addition': 1, 'my-zh:omission': 1, 'my-zh:unit': 1,
                                                 'zh-my:addition': 1, 'zh-my:grammar': 1, 'zh-my:negation': 1})
        for pair, row in zip(pairs, self.rows()):
            twin = rejected[row['token_record_sha256']]
            self.assertEqual(pair['chosen'], row['token_record_sha256'])
            self.assertEqual(pair['rejected'], twin['token_record_sha256'])
            self.assertEqual((twin['ids'][:3], twin['ids'][-1]), ([1, 2, 3], contrast_rows.EOS))
            self.assertNotEqual(twin['ids'][3:], row['ids'][3:])
            self.assertEqual((twin['origin'], twin['source_record_sha256'], twin['pool']),
                             ('CORRUPTED_REFERENCE', pair['chosen'], 'normal_translation'))
            self.assertEqual((twin['pair']['semantic_difference'], twin['pair']['error_severity']),
                             (pair['semantic_difference'], pair['error_severity']))
        texts = {p['semantic_difference']: CharTokenizer().decode(rejected[p['chosen']]['ids'][3:-1])
                  for p in pairs}   # the target tokens without EOS
        self.assertEqual(texts['unit'], 'on monday 3g')
        self.assertEqual(texts['negation'], 'can go')
        self.assertEqual(texts['omission'], 'cc dd')
        self.assertEqual(texts['grammar'], 'xx yy')
        additions = sorted(CharTokenizer().decode(rejected[p['chosen']]['ids'][3:-1]) for p in pairs
                           if p['semantic_difference'] == 'addition')
        self.assertTrue(additions[0].startswith('and more text ') and len(additions[0]) > 14)
        self.assertTrue(additions[1].startswith('plain text here') and len(additions[1]) > 16)

    def test_a_reference_row_must_end_with_eos(self):
        rows = self.rows()
        rows[0] = dict(rows[0], ids=rows[0]['ids'][:-1])
        with self.assertRaisesRegex(ValueError, 'end with EOS'):
            contrast_rows.build_pairs(rows, TOY, CharTokenizer())


if __name__ == '__main__':
    unittest.main()
