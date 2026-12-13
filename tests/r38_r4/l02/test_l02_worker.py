"""L02 final local integration chain tests: independent synthetic inputs only.

Exercises the complete CPU chain (synthetic panel -> toy model binding -> four
arm driver core -> guarded optimizer steps -> generation -> evaluator ->
attribution -> checkpoint manifest -> receipts) plus the evaluator's equivalence
with sacrebleu CHRF(char6, word_order=2, beta=2) and the lease status interface.
No historical tests are re-implemented; no fit data, corpus or panel identity.
"""
import json
import sys
import unittest
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r32-recovery', 'scripts/r38_r4/q00'):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

import l02_eval
import l02_worker


class EvalTests(unittest.TestCase):
    def _pairs(self):
        import random
        rng = random.Random(4242)
        alphabet = 'abcdefghij0123456789 ,.;:!?()'
        pairs = []
        for _ in range(40):
            n = rng.randint(1, 40)
            ref = ''.join(rng.choice(alphabet) for _ in range(n))
            k = rng.randint(0, n // 2)
            cut = rng.randrange(n) if n > 1 else 0
            hyp = ref[:cut] + ''.join(rng.choice(alphabet) for _ in range(k))
            pairs.append((hyp, ref))
        pairs += [('abc', 'abd'), ('123 456', '123 457'), ('', 'a'), ('x(1)', 'x(2)'), ('äöü', 'äöx')]
        return pairs

    def test_chrfpp_matches_sacrebleu(self):
        from sacrebleu.metrics import CHRF
        metric = CHRF(char_order=6, word_order=2, beta=2)
        for hyp, ref in self._pairs():
            want = metric.sentence_score(hyp, [ref]).score
            got = l02_eval.chrfpp(hyp, ref)
            self.assertAlmostEqual(want, got, places=7, msg=(hyp, ref))

    def test_digit_diff_and_hashes(self):
        self.assertTrue(l02_eval.digit_multiset_diff('a1b2', 'a1b3'))
        self.assertFalse(l02_eval.digit_multiset_diff('a1b23', 'b23a1'))
        r = l02_eval.score_texts('ab3', 'ab4')
        self.assertEqual(r['hypothesis_sha256'], l02_eval.text_sha256('ab3'))
        self.assertTrue(0 <= r['chrfpp'] <= 100)


class PanelTests(unittest.TestCase):
    def test_shape_and_determinism(self):
        a = l02_worker.synthetic_panel(64, 7)
        self.assertEqual([len(a[k]) for k in ('train', 'probe', 'generation')], [12, 4, 2])
        tokens = [r['token_record_sha256'] for role in a for r in a[role]]
        groups = [r['group'] for role in a for r in a[role]]
        self.assertEqual(len(set(tokens)), 18)
        self.assertEqual(len(set(groups)), 18)
        for role in a:
            for d in ('my-zh', 'zh-my'):
                self.assertEqual(sum(1 for r in a[role] if r['direction'] == d), len(a[role]) // 2)
            for r in a[role]:
                self.assertTrue(1 <= r['start'] < len(r['ids']) <= 24)
        b = l02_worker.synthetic_panel(64, 7)
        self.assertEqual(a, b)
        c = l02_worker.synthetic_panel(64, 8)
        self.assertNotEqual(a, c)

    def test_decode_synthetic_deterministic(self):
        self.assertEqual(l02_worker.decode_synthetic([2, 3, 4]), l02_worker.decode_synthetic([2, 3, 4]))
        self.assertTrue(all(ch.isdigit() or ch.isalpha() for ch in l02_worker.decode_synthetic([0, 1, 2, 3])))


class ChainTests(unittest.TestCase):
    def _chain(self, tmp, drift=False, seed=31337):
        binding = l02_worker.build_toy(seed)
        real = binding['frozen_identity']()
        calls = {'n': 0}
        flipped = real[:-1] + ('0' if real[-1] != '0' else '1')

        def drifting():
            calls['n'] += 1
            return flipped if drift and calls['n'] > 3 else real

        return l02_worker.chain(binding, Path(tmp) / 'run', guard=lambda: None, cap=4, lr=0.001, seed=seed), drifting

    def test_full_chain_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            binding = l02_worker.build_toy(31337)
            expected = binding['frozen_identity']()

            def identity():
                return expected

            (Path(tmp) / 'run').parent.mkdir(parents=True, exist_ok=True)
            result, attr, manifest = l02_worker.chain(binding, Path(tmp) / 'run', guard=lambda: None,
                                                      cap=4, lr=0.001, seed=31337)
            self.assertEqual(result['status'], 'DEVELOPMENT_TERMINAL')
            t = result['totals']
            self.assertEqual(t['update_attempts'], 24)
            self.assertEqual(t['confirmed_updates'], 24)
            self.assertEqual(t['generation_attempts'], 8)
            self.assertEqual(t['scored_generations'], 8)
            run = Path(tmp) / 'run'
            for arm in ('NONREPEAT_ADAPTER', 'REPEAT_ADAPTER'):
                files = sorted(p.name for p in (run / arm).glob('*.result.json'))
                self.assertEqual(len([f for f in files if f[0:2].isdigit()]), 12)
                self.assertIn('04.result.json', files)
                self.assertIn('12.result.json', files)
                ckpts = sorted(p.name for p in (run / arm).glob('*.pt'))
                self.assertEqual(ckpts, ['04.pt', '08.pt', '12.pt'])
            for arm in ('BASE', 'BARE_REPEAT'):
                self.assertFalse(list((run / arm).glob('*.pt')))
            self.assertEqual(set(attr['directions']), {'my-zh', 'zh-my'})
            self.assertFalse(attr['promotion_eligible'])
            self.assertEqual(attr['scope'], 'DEVELOPMENT_ONLY_FOUR_ARM_DIAGNOSTIC')
            for arm in ('BASE', 'BARE_REPEAT', 'NONREPEAT_ADAPTER', 'REPEAT_ADAPTER'):
                rows = [json.loads(p.read_text()) for p in sorted((run / arm).glob('gen-*.result.json'))]
                self.assertEqual(len(rows), 2)
                for r in rows:
                    for key in ('chrfpp', 'digit_multiset_diff', 'reference_sha256',
                                'hypothesis_sha256', 'eos', 'capped', 'generated_tokens'):
                        self.assertIn(key, r)

    def test_checkpoints_manifest_and_glue_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._chain(tmp)
            run = Path(tmp) / 'run'
            manifest = json.loads((run / 'checkpoints.json').read_text())
            self.assertEqual(manifest['recovery'], 'SAVED_NOT_AUTOMATIC')
            self.assertEqual(len(manifest['checkpoints']), 6)
            import hashlib
            for entry in manifest['checkpoints']:
                data = (run / entry['path']).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry['sha256'])
            attr = json.loads((run / 'attribution.json').read_text())
            self.assertEqual(set(attr['directions']), {'my-zh', 'zh-my'})

    def test_guard_trip_fails_without_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            binding = l02_worker.build_toy(31337)
            real = binding['frozen_identity']()
            calls = {'n': 0}
            flipped = real[:-1] + ('0' if real[-1] != '0' else '1')

            def drifting():
                calls['n'] += 1
                return flipped if calls['n'] > 3 else real

            (Path(tmp) / 'run').parent.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(RuntimeError):
                l02_worker.chain(binding, Path(tmp) / 'run', guard=lambda: None, cap=4, lr=0.001,
                                 seed=31337, frozen_identity=drifting)
            terminal = json.loads((Path(tmp) / 'run' / 'terminal.json').read_text())
            self.assertEqual(terminal['status'], 'FAILED_NO_REPLAY')
            self.assertFalse((Path(tmp) / 'run' / 'attribution.json').exists())
            self.assertFalse((Path(tmp) / 'run' / 'checkpoints.json').exists())

    def test_independent_seed_changes_panel(self):
        a = l02_worker.synthetic_panel(64, 31337)
        b = l02_worker.synthetic_panel(64, 4711)
        tok_a = {r['token_record_sha256'] for role in a for r in a[role]}
        tok_b = {r['token_record_sha256'] for role in b for r in b[role]}
        self.assertFalse(tok_a & tok_b)


class LeaseInterfaceTests(unittest.TestCase):
    def test_status_parse(self):
        st = l02_worker.lease_status()
        self.assertIn('locks_all_free', st)
        self.assertIsInstance(st['locks_all_free'], bool)
        self.assertIn('lease', st)

    def test_legacy_json_repair(self):
        raw = '{"a":1,"locks":""FREE x"","mt_units":"","gpu_used_mib":0}'
        fixed = l02_worker.parse_legacy_json(raw)
        self.assertEqual(fixed['locks'], 'FREE x')
        self.assertEqual(fixed['gpu_used_mib'], 0)


if __name__ == '__main__':
    unittest.main()
