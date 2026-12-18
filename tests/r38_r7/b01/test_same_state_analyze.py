"""R38-R7 B01 same-state reading on a synthetic capture: a mechanism check, not a measurement."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/b02', 'scripts/r38_r7/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

try:
    import numpy as np
except ImportError:
    np = None

import same_state_analyze as analysis
import same_state_direction as direction

POSITIONS, WIDTH = 24, 8


def synthetic(kind):
    """A toy capture of 6 rows and 24 positions. K64 keeps experts 0 to 63, selects slots 1 to
    8 and never selects the weak slot 0; its experts are the K128 originals.
    kind 'swap': the teacher puts most of its weight on the deleted expert 64, which K64 lacks.
    kind 'bias': the teacher routes to the retained experts 0 to 3 and the deleted experts 64
    to 67; slots 9 to 12 already carry the function of a deleted expert but are not selected."""
    mask = list(range(64))
    Ps = np.full((POSITIONS, 64), 0.20, np.float32)
    Ps[:, 0], Ps[:, 1:9] = 0.01, 0.21
    Pt = np.full((POSITIONS, 128), 0.10, np.float32)
    rng = np.random.default_rng(0)
    Yt = rng.normal(size=(128, POSITIONS, WIDTH)).astype(np.float32)
    Ys = Yt[:64].copy()
    if kind == 'swap':
        Pt[:] = 0.05
        Pt[:, 1:8], Pt[:, 64] = 0.10, 0.90          # the teacher selects expert 64 and slots 1 to 7
    else:
        Pt[:, :4], Pt[:, 64:68] = 0.90, 0.90
        for k in range(8):
            Ys[9 + k] = Yt[64 + k]
    zeros = lambda n: np.zeros(n, np.float32)
    floats = {'Ps': Ps, 'Pt': Pt, 'Ys': Ys, 'Yt': Yt, 'Ws': zeros((64, WIDTH)), 'bs': zeros(64),
              'Wt': zeros((128, WIDTH)), 'bt': zeros(128)}
    meta = [{'row': '%064d' % (index * 3 + (0 if index % 2 else 1)), 'direction': 'my-zh' if index % 2 else 'zh-my',
             'pool': 'p%d' % (index % 3), 'positions': list(range(4)),
             'predicts_response': [False, False, True, True]} for index in range(6)]
    return floats, mask, meta


def directional():
    """A toy capture in which one deleted expert matters in zh-my positions only: every expert
    output is a common vector plus small noise; the teacher selects experts 1 to 8 in my-zh and
    expert 64 with experts 1 to 7 in zh-my; K64 selects slots 1 to 8 and never slot 0."""
    mask = list(range(64))
    Ps = np.full((POSITIONS, 64), 0.20, np.float32)
    Ps[:, 0], Ps[:, 1:9] = 0.01, 0.21
    Pt = np.full((POSITIONS, 128), 0.05, np.float32)
    meta = [{'row': '%064d' % (index * 3 + (0 if index % 2 else 1)), 'direction': 'my-zh' if index % 2 else 'zh-my',
             'pool': 'p%d' % (index % 3), 'positions': list(range(4)),
             'predicts_response': [False, False, True, True]} for index in range(6)]
    zh = np.repeat([m['direction'] == 'zh-my' for m in meta], 4)
    Pt[zh, 1:8], Pt[zh, 64], Pt[~zh, 1:9] = 0.10, 0.90, 0.10
    noise = np.random.default_rng(1).normal(size=(128, POSITIONS, WIDTH)).astype(np.float32) * 0.1
    Yt = noise + np.ones(WIDTH, np.float32)
    zeros = lambda n: np.zeros(n, np.float32)
    floats = {'Ps': Ps, 'Pt': Pt, 'Ys': Yt[:64].copy(), 'Yt': Yt, 'Ws': zeros((64, WIDTH)), 'bs': zeros(64),
              'Wt': zeros((128, WIDTH)), 'bt': zeros(128)}
    return floats, mask, meta


def read(floats, mask, meta):
    split, direction, _, _ = analysis.position_table(meta)
    return analysis.Layer(floats, mask), analysis.selections(split, direction)


@unittest.skipUnless(np is not None, 'numpy not installed')
class SameStateReadingTests(unittest.TestCase):
    def test_routing_and_reconstruction(self):
        score = np.array([[0.5, 0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4, 0.5]])
        probability = np.full((2, 5), 0.5)
        ids, weights = analysis.routing(score, probability, np.array([True, False, True, False, True]), top_k=2)
        self.assertEqual(sorted(ids[0].tolist()), [0, 2])
        self.assertEqual(sorted(ids[1].tolist()), [2, 4])
        self.assertAlmostEqual(float(weights.sum(1).mean()), analysis.SCALE, places=5)
        table = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
        dense = analysis.weights_matrix(np.array([[0, 2], [1, 2]]), np.array([[1.0, 3.0], [0.5, 0.5]]), 3)
        rebuilt = analysis.reconstruct(dense, table)
        self.assertTrue(np.allclose(rebuilt, (dense.T[:, :, None] * table).sum(0)))
        ones = np.ones((2, 4), np.float32)
        replaced = analysis.reconstruct(dense, table, replace=(2, ones))
        self.assertTrue(np.allclose(replaced, rebuilt - dense[:, 2:3] * table[2] + dense[:, 2:3] * ones))
        self.assertEqual(analysis.relative_error(table[0], table[0], np.array([True, False])), 0.0)

    def test_rows_alternate_between_fit_and_validation_inside_a_direction(self):
        _, _, meta = synthetic('swap')
        split, direction, pool, response = analysis.position_table(meta)
        self.assertEqual(len(split), POSITIONS)
        self.assertEqual(sorted(set(split)), ['fit', 'validation'])
        for name in analysis.DIRECTIONS:
            for rank, row in enumerate(sorted(m['row'] for m in meta if m['direction'] == name)):
                at = [i for i, m in enumerate(meta) if m['row'] == row][0] * 4
                self.assertTrue(all(split[at:at + 4] == ('fit' if rank % 2 == 0 else 'validation')))
        self.assertEqual(int(response.sum()), 12)
        select = analysis.selections(split, direction)
        self.assertEqual((int(select['fit']['both'].sum()), int(select['validation']['both'].sum())), (16, 8))

    def test_a_missing_deleted_expert_is_seen_and_a_swap_is_proposed(self):
        floats, mask, meta = synthetic('swap')
        layer, select = read(floats, mask, meta)
        by_split, drift, restoration = analysis.report(layer, select)
        seen = by_split['validation']['both']
        self.assertEqual(seen['positions'], 8)
        self.assertGreater(seen['deleted_mass'], 0.5)             # most of the teacher weight is on expert 64
        self.assertAlmostEqual(seen['selection_overlap'], 7 / 8, places=5)
        self.assertGreater(seen['E_student'], 0.8)                   # the missing expert is most of the target
        self.assertAlmostEqual(seen['E_student'], seen['E_student_routing_teacher_functions'], places=5)
        for name in ('fit', 'validation'):
            for direction in analysis.DIRECTIONS:
                self.assertGreater(restoration['64'][name][direction], 0.5)
                self.assertEqual(max(restoration[str(e)][name][direction] for e in range(65, 128)), 0.0)
        self.assertAlmostEqual(drift['1']['cosine_to_k128'], 1.0, places=5)
        self.assertIsNone(drift['0']['cosine_to_k128'])            # never selected
        swaps = analysis.swap_search(layer, select)
        self.assertEqual(swaps['evaluated'], 64 * 64)
        self.assertEqual(len(swaps['best_fit']), 10)
        self.assertIsNotNone(swaps['proposal'])
        self.assertEqual(swaps['proposal']['retained_expert'], swaps['proposal']['slot'])   # the mask is the identity
        self.assertEqual(swaps['proposal']['expert'], 64)
        self.assertTrue(all(v >= analysis.SWAP_MIN_GAIN for v in swaps['proposal']['validation_gain'].values()))
        self.assertFalse(analysis.bias_search(layer, select)['proposed'])   # no slot carries the missing function

    def test_a_router_bias_is_proposed_when_unselected_slots_carry_missing_functions(self):
        floats, mask, meta = synthetic('bias')
        layer, select = read(floats, mask, meta)
        self.assertAlmostEqual(layer.error(layer.arms['student'], select['validation']['both']),
                               analysis.relative_error(layer.target, analysis.reconstruct(layer.student, floats['Yt']),
                                                       select['validation']['both']), places=5)
        swaps = analysis.swap_search(layer, select)
        self.assertEqual(swaps['evaluated'], 64 * 64)
        biased = analysis.bias_search(layer, select)
        self.assertTrue(biased['proposed'])
        self.assertEqual(len(biased['shifts']), analysis.BIAS_STEPS)
        self.assertTrue(all(shift['delta'] == 0.02 and 9 <= shift['slot'] <= 12 for shift in biased['shifts']))
        self.assertTrue(all(v >= analysis.BIAS_MIN_GAIN for v in biased['validation_gain'].values()))

    def test_no_gain_no_proposal(self):
        """With the teacher target equal to what K64 already computes, nothing is proposed."""
        floats, mask, meta = synthetic('bias')
        floats['Pt'][:, :4], floats['Pt'][64:68] = 0.10, 0.10
        floats['Pt'][:, 64:72] = 0.90                   # the teacher routes to deleted experts only
        floats['Yt'][:64] = floats['Ys']
        for k in range(8):
            floats['Yt'][64 + k] = floats['Ys'][1 + k]  # each deleted expert repeats a selected slot
        layer, select = read(floats, mask, meta)
        self.assertLess(layer.error(layer.arms['student'], select['validation']['both']), 0.01)
        self.assertIsNone(analysis.swap_search(layer, select)['proposal'])
        biased = analysis.bias_search(layer, select)
        self.assertEqual((biased['shifts'], biased['proposed']), ([], False))


@unittest.skipUnless(np is not None, 'numpy not installed')
class DirectionalReadingTests(unittest.TestCase):
    """The reading registered for zh-my on a capture where one deleted expert matters in
    zh-my only: the rule for both directions proposes nothing, this one a swap."""

    def test_the_both_direction_rule_proposes_nothing_and_the_directional_rule_a_swap(self):
        floats, mask, meta = directional()
        layer, select = read(floats, mask, meta)
        self.assertLess(layer.error(layer.arms['student'], select['validation']['my-zh']), 0.01)
        self.assertGreater(layer.error(layer.arms['student'], select['validation']['zh-my']), 0.03)
        self.assertIsNone(analysis.swap_search(layer, select)['proposal'])
        swaps = direction.swap_search(layer, select)
        self.assertEqual((swaps['evaluated'], swaps['target']), (64 * 64, 'zh-my'))
        proposal = swaps['proposal']
        self.assertEqual(proposal['expert'], 64)
        self.assertEqual(proposal['retained_expert'], proposal['slot'])        # the mask is the identity
        self.assertGreaterEqual(proposal['validation_gain']['zh-my'], direction.MIN_GAIN)
        self.assertLessEqual(proposal['validation_error']['my-zh'], 0.0)      # a zero error may not rise
        self.assertIn(proposal['slot'], [0] + list(range(9, 64)))   # a slot K64 never selects
        self.assertTrue(all(item['expert'] == 64 for item in swaps['best_fit']))


@unittest.skipUnless(np is not None, 'numpy not installed')
class SameStateDeriveTests(unittest.TestCase):
    """The whole reading on a toy capture batch laid out as the worker writes it: the analysis
    steps of 2026-12-18 that stopped had never read a batch through their own file paths."""

    def capture(self, root, toy=None):
        import contextlib
        import io
        import json
        from unittest import mock
        import common
        source = root / 'r38-r7-b01-same-state-v1'
        source.mkdir()
        floats, mask, meta = toy() if toy else synthetic('swap')
        (source / 'positions.json').write_text(json.dumps({'per_row': [4, 4], 'rows': meta}), encoding='utf-8')
        sha = common.mw.l02_worker.sha256_file
        layers = {}
        for layer in (3, 8, 15, 31):
            files = {}
            for name, tensor in floats.items():
                path = source / ('layer-%02d-%s.npy' % (layer, name))
                np.save(path, tensor)
                files[path.name] = {'sha256': sha(path), 'shape': list(tensor.shape), 'dtype': 'float32'}
            layers[str(layer)] = {'positions': POSITIONS, 'mask': mask, 'files': files,
                                  'rebuilt_relative_gap': 0.1}
        # terminal() hands the worker receipt to the reading, so it carries the batch identity
        (source / 'worker_receipt.json').write_text(json.dumps({
            'status': 'COMPLETE', 'batch': source.name, 'source_commit': 'c', 'rows': len(meta),
            'positions': sum(len(row['positions']) for row in meta), 'layers': layers,
            'positions_sha256': sha(source / 'positions.json')}), encoding='utf-8')
        (root / 'r38-r7-b01-same-state-v1.chain_receipt.json').write_text(json.dumps({
            'status': 'CHAIN_TERMINAL', 'batch': 'r38-r7-b01-same-state-v1', 'source_commit': 'c',
            'worker_receipt_sha256': sha(source / 'worker_receipt.json')}), encoding='utf-8')

        def run(function, *args):
            with contextlib.redirect_stdout(io.StringIO()):       # the reading prints one line per layer
                return function(*args)
        return source, floats, run

    def test_the_whole_reading_runs_on_a_toy_capture(self):
        import tempfile
        from unittest import mock
        import common
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with mock.patch.object(common.mw, 'ROOT', root):
                source, floats, run = self.capture(root)
                result, layers = run(analysis.derive, 1, 'c')
                self.assertEqual((result['status'], result['batch'], result['rows'], result['positions']), (
                    analysis.STATUS, 'r38-r7-b01-same-state-v1', 6, 24))
                self.assertEqual(sorted(result['layers']), ['15', '3', '31', '8'])
                self.assertTrue(result['replacement_candidate']['proposed'])
                self.assertEqual(len(result['replacement_candidate']['layers']), analysis.SWAPS_PER_MODEL)
                self.assertTrue(all(set(item) == {'layer', 'slot', 'retained_expert', 'expert'}
                                    for item in result['replacement_candidate']['layers']))
                self.assertFalse(result['router_calibration']['proposed'])
                with self.assertRaisesRegex(SystemExit, 'another commit'):
                    run(analysis.derive, 1, 'other')
                np.save(source / 'layer-03-Pt.npy', floats['Pt'] * 0.5)
                with self.assertRaisesRegex(SystemExit, 'array drift'):
                    run(analysis.derive, 1, 'c')

    def test_the_directional_reading_runs_on_a_toy_capture(self):
        import tempfile
        from unittest import mock
        import common
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with mock.patch.object(common.mw, 'ROOT', root):
                source, floats, run = self.capture(root, directional)
                result, layers = run(direction.derive, 1, 'c')
                self.assertEqual((result['status'], result['target'], result['batch'], result['rows']),
                                 (direction.STATUS, 'zh-my', 'r38-r7-b01-same-state-v1', 6))
                self.assertEqual(result['thresholds']['per_model'], 2)
                self.assertTrue(result['replacement_candidate']['proposed'])
                self.assertTrue(all(item['expert'] == 64 and item['slot'] in [0] + list(range(9, 64))
                                    for item in result['replacement_candidate']['layers']), result['replacement_candidate'])
                self.assertEqual(len(result['replacement_candidate']['layers']), 2)    # four toy layers pass, two are kept
                self.assertFalse(result['router_calibration']['proposed'])
                with self.assertRaisesRegex(SystemExit, 'another commit'):
                    run(direction.derive, 1, 'other')
                np.save(source / 'layer-03-Pt.npy', floats['Pt'] * 0.5)
                with self.assertRaisesRegex(SystemExit, 'array drift'):
                    run(direction.derive, 1, 'c')


if __name__ == '__main__':
    unittest.main()
