"""Paired N01/N02 analysis on toy generation records (no model)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_memory


def row(index, direction='zh-my', panel='dev-c', family='unit'):
    return {'group': 'g%d' % index, 'panel': panel, 'direction': direction, 'semantic_family': family,
            'token_record_sha256': 't%d' % index, 'reference_sha256': 'r%d' % index,
            'source_span': (1, 3), 'diagnosis': {'category': family}, 'screen': True}


def record(ids, score, *, eos=True, margin=0.8):
    return {'generated_ids': list(ids), 'top2_margins': [margin] * len(ids), 'prompt_tokens': 5,
            'chrfpp': score, 'generated_tokens': len(ids), 'eos': eos, 'capped': not eos,
            'digit_multiset_diff': 0, 'generated_ids_sha256': 'i' * 64,
            'min_top2_margin': margin, 'hypothesis_sha256': 'h' * 64,
            'decoder_stats': {'memory_residual_positions': 2}}


def outputs(arms, scores):
    return {arm: [record([1, 2, 3] if arm in ('N0', 'N1') else [1, 4, 3], score + index)
                  for index in range(2)] for arm, score in zip(arms, scores)}


class Analysis(unittest.TestCase):
    def test_n01_transfer_and_interaction(self):
        rows = [row(0), row(1, 'my-zh', 'dev-k', 'loanwords')]
        result = analyze_memory.derive(rows, outputs(('N0', 'N1', 'N2', 'N3'), (10, 12, 11, 15)), 'n01', {})
        self.assertAlmostEqual(result['paired']['N2-vs-N0']['all:zh-my']['mean_paired_delta'], 1.0)
        self.assertAlmostEqual(result['paired']['N3-vs-N1']['all:zh-my']['mean_paired_delta'], 3.0)
        self.assertAlmostEqual(result['n01_interaction']['all:zh-my'], 2.0)
        self.assertAlmostEqual(result['n01_interaction']['family:loanwords:my-zh'], 2.0)
        self.assertEqual(result['paired']['N2-vs-N0']['all:zh-my']['decisive_improvements'], 1)
        self.assertEqual(result['screening_eligibility'], {})
        self.assertEqual(result['row_count'], 2)
        self.assertIsInstance(result['rows'], list)

    def decisions(self, rows):
        result = {}
        for arm in ('N0', 'N1', 'N2', 'N3', 'N4'):
            result[arm] = {r['token_record_sha256']: {
                'enabled': arm not in ('N0',) and (arm not in ('N3', 'N4') or r['direction'] == 'zh-my'),
                'reason': 'test'} for r in rows}
        return result

    def test_n02_direction_gate_requires_exact_my_zh_fallback(self):
        rows = [row(0), row(1, 'my-zh')]
        base = outputs(('N0', 'N1', 'N2', 'N3', 'N4'), (10, 11, 12, 13, 14))
        for arm in ('N3', 'N4'):
            base[arm][1] = base['N0'][1]  # exact direction-gated fallback on my-zh
        result = analyze_memory.derive(rows, base, 'n02', self.decisions(rows))
        self.assertTrue(result['screening_eligibility']['N4']['mechanical_expansion_eligible'])
        self.assertTrue(result['screening_eligibility']['N4']['semantic_review_required'])
        self.assertFalse(result['screening_eligibility']['N4']['adopted'])
        # A direction-gated candidate that changes my-zh loses its exact-fallback eligibility.
        changed = {arm: [dict(record) for record in records] for arm, records in base.items()}
        changed['N4'][1] = record([1, 4, 3], 14)
        result = analyze_memory.derive(rows, changed, 'n02', self.decisions(rows))
        self.assertFalse(result['screening_eligibility']['N4']['mechanical_expansion_eligible'])

    def test_capped_pairs_do_not_contribute_a_delta(self):
        rows = [row(0)]
        values = outputs(('N0', 'N1', 'N2', 'N3', 'N4'), (10, 11, 12, 13, 14))
        values['N4'][0] = record([1, 4, 3], 20, eos=False)
        result = analyze_memory.derive(rows, values, 'n02', self.decisions(rows))
        pair = result['paired']['N4-vs-N0']['all:zh-my']
        self.assertEqual((pair['pairs'], pair['complete_pairs'], pair['mean_paired_delta']), (1, 0, None))
        self.assertFalse(result['screening_eligibility']['N4']['mechanical_expansion_eligible'])


if __name__ == '__main__':
    unittest.main()
