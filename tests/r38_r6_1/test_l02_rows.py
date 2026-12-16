"""Torch-free checks for the L02 schedule and its L01 evidence gate."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01'):
    sys.path.insert(0, str(ROOT / _p))

import analyze_run
import b01_worker
import l02_rows
import memory_worker


def rows(direction='my-zh'):
    return [{'token_record_sha256': '%s-%d' % (direction, i), 'direction': direction,
             'group': 'ALT:%d' % i, 'ids': [1, 2, b01_worker.EOS], 'start': 2} for i in range(55)]


class ScheduleTests(unittest.TestCase):
    def test_unique_rows_and_bounded_schedule(self):
        source = rows() + rows('zh-my') + [rows()[0]]
        selected = l02_rows.training_rows({'rows': {'train': source}})
        self.assertEqual(len(selected), 55)
        batches = l02_rows.schedule(selected)
        self.assertEqual((len(batches), {len(batch) for batch in batches}), (32, {2}))
        flattened = [row['token_record_sha256'] for batch in batches for row in batch]
        self.assertEqual(len(set(flattened)), 55)
        self.assertEqual(set(map(flattened.count, set(flattened))), {1, 2})
        self.assertEqual(batches, l02_rows.schedule(selected))
        self.assertEqual(l02_rows.WINDOW['name'], 'W15_16')
        self.assertEqual(l02_rows.learning_rate(1), l02_rows.LEARNING_RATE / 4)
        self.assertAlmostEqual(l02_rows.learning_rate(32), 0.0)
        self.assertEqual(len(l02_rows.config_sha256()), 64)

    def test_l01_admits_exactly_one_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = memory_worker.ROOT
            memory_worker.ROOT = root
            try:
                source = root / 'r38-r6-1-l01-diagnose-v1'
                source.mkdir()
                diagnosis = {'start_checkpoint': {'sha256': 'start'}, 'panel_sha256': 'panel',
                             'l02_candidates': [{'direction': 'my-zh', 'window': 'W15_16'}],
                             'normal_path_equivalence': [{'max_abs_logit_diff': 0.0} for _ in range(4)]}
                (source / 'diagnosis.json').write_text(json.dumps(diagnosis), encoding='utf-8')
                receipt = {'diagnosis_sha256': analyze_run.sha(source / 'diagnosis.json')}
                (source / 'worker_receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
                chain = {'status': 'CHAIN_TERMINAL',
                         'worker_receipt_sha256': analyze_run.sha(source / 'worker_receipt.json')}
                (root / 'r38-r6-1-l01-diagnose-v1.chain_receipt.json').write_text(
                    json.dumps(chain), encoding='utf-8')
                evidence = l02_rows.l01_evidence('start', 'panel')
                self.assertEqual(evidence['candidate']['direction'], 'my-zh')
                diagnosis['l02_candidates'].append({'direction': 'zh-my', 'window': 'W15_16'})
                (source / 'diagnosis.json').write_text(json.dumps(diagnosis), encoding='utf-8')
                with self.assertRaisesRegex(RuntimeError, 'does not admit'):
                    l02_rows.l01_evidence('start', 'panel')
            finally:
                memory_worker.ROOT = old


if __name__ == '__main__':
    unittest.main()
