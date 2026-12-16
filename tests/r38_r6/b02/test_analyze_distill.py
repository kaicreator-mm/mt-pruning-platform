"""The training summary of an arm on a toy batch on disk. A distillation receipt names its
panel `b02_panel_sha256`, a stage or preference receipt `stage_panel_sha256`; the summary
carries whichever field the receipt has (the real-data dry run of the K1 arm raised a
KeyError before this)."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b02', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_distill
import analyze_run
import analyze_stage

PANEL = {'b02_panel_sha256': 'b' * 64, 'stage_panel_sha256': 'd' * 64}


def probes(nll):
    return [{'token_record_sha256': 'row%d' % i, 'direction': 'my-zh' if i < 2 else 'zh-my',
             'tokens': 10, 'nll': nll} for i in range(4)]


def batch(root, name, panel_field):
    """A complete training batch of 32 updates from step 128 with one checkpoint at 160."""
    run = root / name / 'run' / 'B01'
    run.mkdir(parents=True)
    for step in range(129, 161):
        row = {'step': step, 'learning_rate': 1e-4, 'train_loss': 4.0 - 0.01 * step,
               'gradient_norm': 1.0, 'adapter_change_norm': 0.1, 'adapter_weight_norm': 1.0,
               'train_tokens': 64, 'training_tokens_per_second': 100.0,
               'optimizer_step_seconds': 0.5, 'gpu_memory_reserved': 1000,
               'micro_samples': [{'pool': 'ALT', 'origin': 'ALT_REFERENCE'}], 'micro_losses': [3.0]}
        (run / ('%03d.result.json' % step)).write_text(json.dumps(row), encoding='utf-8')
    (run / '160.pt').write_bytes(b'adapter')
    digest = hashlib.sha256(b'adapter').hexdigest()
    analyze_run.dump(run, 'probe-before.json', probes(3.0))
    analyze_run.dump(run, 'probe-160.json', probes(2.5))
    receipt = {'phase': 'train', 'arm': 'teacher', 'start_step': 128, 'source_commit': '0' * 40,
               panel_field: PANEL[panel_field], 'stage_config_sha256': 'c' * 64,
               'start_checkpoint_sha256': 'a' * 64, 'resumed_from': None,
               'checkpoints': [{'step': 160, 'path': '160.pt', 'sha256': digest}],
               'totals': {'micro_steps': 64}, 'train_seconds': 16.0,
               'schedule': {'samples': 32}, 'memory': {'reserved_peak_mib': 1000},
               'segment': {'last_update': 32}}
    (root / name / 'worker_receipt.json').write_text(json.dumps(receipt), encoding='utf-8')


class ArmSummary(unittest.TestCase):
    def setUp(self):
        self._old = (analyze_run.ROOT, analyze_stage.ROOT)
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        analyze_run.ROOT = analyze_stage.ROOT = root
        self.base, self.start = probes(3.0), probes(2.9)
        batch(root, 'distill', 'b02_panel_sha256')
        batch(root, 'stage', 'stage_panel_sha256')

    def tearDown(self):
        analyze_run.ROOT, analyze_stage.ROOT = self._old
        self._tmp.cleanup()

    def test_distillation_receipt_names_its_own_panel_field(self):
        out = Path(self._tmp.name) / 'derived'
        out.mkdir()
        summary = analyze_distill.arm(out, 'teacher', 'distill', self.base, self.start)
        self.assertEqual(summary['b02_panel_sha256'], PANEL['b02_panel_sha256'])
        self.assertNotIn('stage_panel_sha256', summary)
        self.assertEqual(summary['stage_config_sha256'], 'c' * 64)
        self.assertEqual(list(summary['loss_blocks']), ['129-160'])
        self.assertAlmostEqual(summary['loss_blocks']['129-160']['mean_loss'], 4.0 - 0.01 * 144.5)
        self.assertEqual(list(summary['probe']), ['before', '160'])
        self.assertAlmostEqual(summary['probe']['160']['my-zh']['relative_change'], (2.5 - 3.0) / 3.0)
        self.assertAlmostEqual(summary['probe']['before']['max_abs_diff_to_r5_best_probe'], 0.1)
        steps = [json.loads(line) for line in
                 (out / 'teacher' / 'training-steps.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([s['step'] for s in steps], list(range(129, 161)))
        self.assertEqual(steps[0]['pools'], ['ALT'])
        self.assertNotIn('pairs_active', steps[0])

    def test_stage_receipt_keeps_the_stage_field(self):
        root = Path(self._tmp.name)
        step_path = root / 'stage' / 'run' / 'B01' / '129.result.json'
        step = json.loads(step_path.read_text(encoding='utf-8'))
        step.update(pairs_active=1, pairs=2, mean_gap=0.5, mean_start_gap=0.25)
        step_path.write_text(json.dumps(step), encoding='utf-8')
        out = Path(self._tmp.name) / 'stage-out'
        out.mkdir()
        summary = analyze_stage.arm(out, 'teacher', 'stage', self.base, self.start)
        self.assertEqual(summary['stage_panel_sha256'], PANEL['stage_panel_sha256'])
        self.assertNotIn('b02_panel_sha256', summary)
        first = json.loads((out / 'teacher' / 'training-steps.jsonl').read_text(encoding='utf-8').splitlines()[0])
        self.assertEqual({k: first[k] for k in ('pairs_active', 'pairs', 'mean_gap', 'mean_start_gap')},
                         {'pairs_active': 1, 'pairs': 2, 'mean_gap': 0.5, 'mean_start_gap': 0.25})

    def test_assemble_uses_the_continuation_start_for_an_interrupted_first_segment(self):
        root = Path(self._tmp.name)
        first = 'r38-r6-b02-r2-reference-v1'
        second = 'r38-r6-b02-r2-reference-v2'
        for name, low, high in ((first, 129, 230), (second, 193, 256)):
            run = root / name / 'run' / 'B01'
            run.mkdir(parents=True)
            for step in range(low, high + 1):
                (run / ('%03d.result.json' % step)).write_text('{"step": %d}' % step, encoding='utf-8')
        checkpoint = root / first / 'run' / 'B01' / '192.pt'
        checkpoint.write_bytes(b'adapter')
        digest = hashlib.sha256(b'adapter').hexdigest()
        (root / first / 'run' / 'B01' / 'reload-192.json').write_text(json.dumps({
            'status': 'VERIFIED', 'step': 192, 'checkpoint_path': '192.pt',
            'checkpoint_sha256': digest, 'adapter_identity': 'a'}), encoding='utf-8')
        final = root / second / 'run' / 'B01' / '256.pt'
        final.write_bytes(b'adapter2')
        (root / second / 'worker_receipt.json').write_text(json.dumps({
            'start_step': 128, 'resumed_from': {'batch': first, 'step': 192, 'sha256': digest},
            'checkpoints': [{'step': 256, 'path': '256.pt',
                             'sha256': hashlib.sha256(b'adapter2').hexdigest()}]}), encoding='utf-8')
        segments, checkpoints, steps = analyze_run.assemble([first, second])
        self.assertEqual(sorted(steps), list(range(129, 257)))
        self.assertEqual([c['step'] for c in checkpoints], [192, 256])
        self.assertEqual([s['name'] for s in segments], [first, second])

    def test_stage_default_does_not_read_a_distillation_receipt(self):
        out = Path(self._tmp.name) / 'wrong'
        out.mkdir()
        with self.assertRaises(KeyError):
            analyze_stage.arm(out, 'teacher', 'distill', self.base, self.start)


if __name__ == '__main__':
    unittest.main()
