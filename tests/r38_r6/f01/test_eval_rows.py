"""The final-comparison rows on a toy contract, CSV and projection: the binding checks and
the order, with a toy prompt builder and tokenizer."""
import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / 'scripts/r38_r6/f01') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts/r38_r6/f01'))

import eval_rows

SPEC = {'n_predict': 640, 'temperature': 0, 'top_k': 1, 'repeat_penalty': 1}


def prompt_builder(first, second, source):
    return 'translate from %s into %s: %s' % (first, second, source), None


def tokenize(text):
    return [1000 + ord(c) % 200 for c in text]


def sha_text(text):
    return eval_rows.sha(text.strip())


def fixture():
    """A contract whose fresh and retention rows bind toy texts, plus the CSV they bind
    (with decoy lines around them) and a projection with one unbound TICO19 candidate."""
    rows, lines, projection = [], [], []
    number, tico = -1, 0  # the bound lines are the odd rows of the CSV, decoys the even ones
    for (role, direction, corpus), count in sorted(eval_rows.EXPECTED.items()):
        for index in range(count):
            first, second = direction.split('-')
            source, reference = '%s %s source %d' % (role, corpus, index), '%s %s target %d' % (role, corpus, index)
            if corpus == 'OmniL2L':
                number += 2  # every bound line is followed by a decoy line
                lines.append({'id': str(number), 'burmese': source if first == 'my' else reference,
                              'chinese': reference if first == 'my' else source})
                lines.append({'id': str(number + 1), 'burmese': 'decoy', 'chinese': 'decoy'})
                entry_id, group = str(number), 'OMNIL2L:%06d' % number
            else:
                tico += 1
                projection.append({'group': 'TICO19:%04d' % tico, 'source': source, 'reference': reference,
                                   'role': 'retention_supplement', 'status': 'CANDIDATE_ONLY'})
                entry_id, group = 'Wikinews_1:%d' % index, 'TICO19:%04d' % tico
            prompt, _ = prompt_builder(first, second, source)
            ids = tokenize(prompt)
            rows.append({
                'role': role, 'direction': direction, 'source_corpus': corpus, 'group': group, 'id': entry_id,
                'allowed_use': eval_rows.ALLOWED_USE, 'train_allowed': False, 'protected': False,
                'source_sha256': sha_text(source), 'reference_sha256': sha_text(reference),
                'prompt_text_sha256': eval_rows.sha(prompt), 'prompt_token_sha256': eval_rows.sha(eval_rows.canon(ids)),
                'request_sha256': eval_rows.sha(eval_rows.canon(dict(SPEC, prompt=ids))),
                'prompt_tokens': len(ids)})
    projection.append({'group': 'TICO19:9999', 'source': 'unbound candidate', 'reference': 'unbound candidate',
                       'role': 'retention_supplement', 'status': 'CANDIDATE_ONLY'})
    rows.append(dict(rows[0], role='calibration', train_allowed=False, group='OMNIL2L:calibration'))
    rows.append(dict(rows[1], role='fit', train_allowed=True, allowed_use='HISTORICAL_RESEARCH_TRAIN_ONLY',
                     group='ALT_ARTICLE:1'))
    csv = 'id,burmese,chinese\r\n' + ''.join('%s,%s,%s\r\n' % (l['id'], l['burmese'], l['chinese']) for l in lines)
    return {'rows': rows}, csv.encode('utf-8-sig'), projection


class Rows(unittest.TestCase):
    def setUp(self):
        self.contract, self.csv, self.projection = fixture()

    def build(self, **overrides):
        contract = overrides.get('contract', self.contract)
        raw = overrides.get('csv', self.csv)
        projection = overrides.get('projection', self.projection)
        return eval_rows.build(
            contract, raw, projection, SPEC, build_prompt=overrides.get('build_prompt', prompt_builder),
            prompt_ids=overrides.get('prompt_ids', tokenize), tokenize=overrides.get('tokenize', tokenize))

    def test_select_reads_only_the_two_evaluation_roles_in_the_fixed_order(self):
        chosen = eval_rows.select(self.contract)
        self.assertEqual(len(chosen), 96)
        self.assertEqual({r['role'] for r in chosen}, {'fresh', 'retention'})
        self.assertEqual([r['direction'] for r in chosen[:48]], ['my-zh'] * 48)
        self.assertEqual([r['direction'] for r in chosen[48:]], ['zh-my'] * 48)
        self.assertEqual([r['role'] for r in chosen[:48]], ['fresh'] * 32 + ['retention'] * 16)
        self.assertEqual([r['role'] for r in chosen[48:]], ['fresh'] * 32 + ['retention'] * 16)
        self.assertEqual(chosen, sorted(chosen, key=eval_rows.order))

    def test_a_trainable_or_missing_bound_row_is_an_error(self):
        contract = copy.deepcopy(self.contract)
        for row in contract['rows']:
            if row['role'] == 'fresh':
                row['train_allowed'] = True
                break
        with self.assertRaisesRegex(ValueError, 'evaluation-only'):
            eval_rows.select(contract)
        contract = copy.deepcopy(self.contract)
        contract['rows'] = [r for r in contract['rows'] if r['role'] != 'retention']
        with self.assertRaisesRegex(ValueError, '96 bound rows'):
            eval_rows.select(contract)

    def test_build_binds_every_hash_and_the_cap(self):
        rows = self.build()
        self.assertEqual(len(rows), 96)
        for row in rows:
            self.assertEqual(row['token_record_sha256'], eval_rows.sha(eval_rows.canon(row['ids'])))
            self.assertEqual(row['request_sha256'],
                             eval_rows.sha(eval_rows.canon(dict(SPEC, prompt=row['ids']))))
            self.assertEqual(row['reference_tokens'], len(tokenize(row['reference'])) + eval_rows.EOS - eval_rows.EOS + 1)
            self.assertEqual(row['generation_cap'], eval_rows.generation_cap(row['reference_tokens']))
            self.assertEqual(row['start'], len(row['ids']))
        eval_rows.validate(rows)
        self.assertNotIn('reference', eval_rows.summarize(rows)['per_group']['fresh:my-zh:OmniL2L'])

    def test_a_changed_source_text_is_refused(self):
        changed = self.csv.replace(b'fresh OmniL2L source 3', b'fresh OmniL2L source 3x')
        with self.assertRaisesRegex(ValueError, 'does not match the contract'):
            self.build(csv=changed)

    def test_a_changed_tico_candidate_is_refused_and_the_unbound_one_is_never_read(self):
        projection = copy.deepcopy(self.projection)
        projection[0]['reference'] += ' changed'
        with self.assertRaisesRegex(ValueError, 'does not match the contract'):
            self.build(projection=projection)
        projection = [p for p in self.projection if p['group'] != 'TICO19:9999']
        self.assertEqual(len(self.build(projection=projection)), 96)
        projection = [p for p in projection if p['group'] != 'TICO19:0001']
        with self.assertRaisesRegex(ValueError, 'not in the public projection'):
            self.build(projection=projection)

    def test_another_tokenizer_or_prompt_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'do not match the contract'):
            self.build(prompt_ids=lambda text: tokenize(text) + [7])
        with self.assertRaisesRegex(ValueError, 'do not match the contract'):
            self.build(build_prompt=lambda a, b, s: ('another prompt ' + s, None))
        # The reference length only sets the cap; it is not a bound identity.
        self.assertEqual(len(self.build(tokenize=lambda text: tokenize(text) + [7])), 96)

    def test_the_csv_id_column_must_agree_with_the_line_number(self):
        text = self.csv.decode('utf-8-sig')
        lines = text.split('\r\n')
        lines[1] = 'wrong-id,' + lines[1].split(',', 1)[1]  # the first bound line
        with self.assertRaisesRegex(ValueError, 'id column'):
            self.build(csv='\r\n'.join(lines).encode('utf-8-sig'))
        lines = text.split('\r\n')
        for index in range(len(lines) - 1):  # a CSV without an id column binds by line number alone
            lines[index] = lines[index].split(',', 1)[1]
        self.assertEqual(len(self.build(csv='\r\n'.join(lines).encode('utf-8-sig'))), 96)

    def test_validate_refuses_a_changed_cap_a_shared_group_and_another_order(self):
        rows = self.build()
        changed = copy.deepcopy(rows)
        changed[0]['generation_cap'] += 1
        with self.assertRaisesRegex(ValueError, 'own checks'):
            eval_rows.validate(changed)
        with self.assertRaisesRegex(ValueError, 'own checks'):
            eval_rows.validate(rows, known_groups={rows[5]['group']})
        with self.assertRaises(ValueError):
            eval_rows.validate(list(reversed(rows)))
        missing = copy.deepcopy(rows)
        del missing[3]['request_sha256']
        with self.assertRaisesRegex(ValueError, 'panel keys'):
            eval_rows.validate(missing)

    def test_cap_rule_and_summary(self):
        self.assertEqual([eval_rows.generation_cap(n) for n in (10, 100, 400)],
                         [64, 148, 384])
        summary = eval_rows.summarize(self.build())
        self.assertEqual(summary['rows'], 96)
        self.assertEqual(sum(summary['caps'].values()), 96)
        self.assertEqual(sorted(summary['per_group']), sorted('%s:%s:%s' % k for k in eval_rows.EXPECTED))


if __name__ == '__main__':
    unittest.main()
