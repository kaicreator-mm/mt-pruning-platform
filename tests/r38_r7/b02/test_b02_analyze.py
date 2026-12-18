"""The B02 screen analysis on toy batches of every arm it reads. The analysis of the first
registration never reached this step; it would have stopped on the A03 baseline, which its arm
parser refuses. Torch-free."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/b02', 'scripts/r38_r7/a03'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import b02_analyze
import b02_worker
import panels

PANEL_SHA = 'panel-sha'


def screen_rows():
    return [{'group': 'g%02d' % i, 'panel': list(panels.PANELS)[i % 4],
             'direction': 'my-zh' if i < 32 else 'zh-my', 'token_record_sha256': '%064d' % (11 * i + 1),
             'semantic_family': 'f%02d' % (i % 16), 'screen': True, 'reference': 'reference %d' % i}
            for i in range(64)]


def score(arm, row):
    """F3 one point above F0 everywhere; F4 half a point below F0 in my-zh and above in zh-my;
    F2 level with S0."""
    return {'F0': 20.0, 'S0': 20.0, 'F2@64': 20.0, 'F3@32': 19.5, 'F3@64': 21.0,
            'F4@64': 20.5 if row['direction'] == 'zh-my' else 19.5}[arm]


def generation_batch(root, batch, arm, rows, commit):
    """A finished full-prefix generation batch of one arm, as the worker writes it."""
    source = root / batch
    (source / arm).mkdir(parents=True)
    for index, row in enumerate(rows):
        (source / arm / ('gen-%02d.result.json' % index)).write_text(json.dumps({
            'token_record_sha256': row['token_record_sha256'], 'chrfpp': score(arm, row), 'capped': False,
            'generated_ids_sha256': '%s|%s' % (arm, row['token_record_sha256']),
            'hypothesis': 'the output of %s on %s' % (arm, row['group'])}), encoding='utf-8')
    receipt = source / 'worker_receipt.json'
    receipt.write_text(json.dumps({
        'panel_sha256': PANEL_SHA, 'source_commit': commit, 'decoder': 'full_prefix',
        'row_keys': [row['token_record_sha256'] for row in rows]}), encoding='utf-8')
    source.with_name(batch + '.chain_receipt.json').write_text(json.dumps({
        'status': 'CHAIN_TERMINAL',
        'worker_receipt_sha256': hashlib.sha256(receipt.read_bytes()).hexdigest()}), encoding='utf-8')


class B02AnalysisTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root, self.rows = Path(folder.name), screen_rows()
        for target, values in ((b02_analyze, dict(ROOT=self.root)),
                               (b02_analyze.analyze_baselines, dict(RESAMPLES=20)),
                               (panels, dict(load_panels=lambda version: (
                                   {'rows': self.rows}, {'panel_sha256': PANEL_SHA}))),
                               (b02_worker.common.mw, dict(ROOT=self.root))):
            patcher = mock.patch.multiple(target, **values)
            patcher.start()
            self.addCleanup(patcher.stop)
        for arm, batch, commit in (('F0', 'r38-r7-b02-generate-f0-v2', 'redo'),
                                   ('F3@64', 'r38-r7-b02-generate-f3-64-v2', 'redo'),
                                   ('F4@64', 'r38-r7-b02-generate-f4-64-v2', 'redo'),
                                   ('F2@64', 'r38-r7-b02-generate-f2-64-v1', 'first'),
                                   ('S0', 'r38-r7-a03-torch-s0-screen-v3', 'a03')):
            generation_batch(self.root, batch, arm, self.rows, commit)

    def test_every_trained_arm_is_screened_against_its_matched_control(self):
        result, rows, arms = b02_analyze.derive(2, 1, 3, 'redo')
        self.assertEqual((len(rows), sorted(arms), result['optional_arms_not_generated']), (
            64, ['F0', 'F2@64', 'F3@64', 'F4@64', 'S0'], ['F2@32', 'F3@32', 'F4@32']))
        self.assertEqual(sorted(result['results']), ['F2@64', 'F3@64', 'F4@64'])
        self.assertEqual({name: item['control'] for name, item in result['results'].items()},
                         {'F2@64': 'S0', 'F3@64': 'F0', 'F4@64': 'F0'})
        first, second = result['results']['F3@64'], result['results']['F4@64']
        self.assertEqual((first['screen_chrf_not_negative'], second['screen_chrf_not_negative']),
                         (True, False))
        self.assertAlmostEqual(first['paired']['all:my-zh']['mean_paired_delta'], 1.0)
        self.assertAlmostEqual(second['paired']['all:zh-my']['mean_paired_delta'], 0.5)
        self.assertAlmostEqual(first['vs_F2_at_64']['all:my-zh']['mean_paired_delta'], 1.0)
        self.assertTrue(result['results']['F2@64']['screen_chrf_not_negative'])
        self.assertEqual(result['batch_commits'], {'F0': 'redo', 'F2@64': 'first', 'F3@64': 'redo',
                                                   'F4@64': 'redo', 'S0': 'a03'})
        self.assertEqual(result['batches']['F2@64'], 'r38-r7-b02-generate-f2-64-v1')

    def test_another_commit_is_refused_and_the_step_32_arms_are_optional(self):
        with self.assertRaisesRegex(SystemExit, 'another commit'):
            b02_analyze.derive(2, 1, 3, 'other')
        generation_batch(self.root, 'r38-r7-b02-generate-f3-32-v2', 'F3@32', self.rows, 'redo')
        result, _, arms = b02_analyze.derive(2, 1, 3, 'redo')
        self.assertEqual((sorted(arms), sorted(result['results'])), (
            ['F0', 'F2@64', 'F3@32', 'F3@64', 'F4@64', 'S0'], ['F2@64', 'F3@32', 'F3@64', 'F4@64']))
        self.assertFalse(result['results']['F3@32']['screen_chrf_not_negative'])


if __name__ == '__main__':
    unittest.main()
