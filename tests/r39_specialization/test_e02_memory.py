"""R39-DENSE-R1 E02: the address, the hits and the memory (scripts/r39_specialization/e02_engram/). The parts
that need torch run only where torch is installed (the V100); no model is loaded here."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'e02_engram',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'e01_memory',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'f01_sft',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p02_smoke',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import e02_memory  # noqa: E402
import f01_train  # noqa: E402

try:
    import torch
    from e02_torch import Memory
except ImportError:                                   # the Windows side has no torch
    torch = None

TABLES = {('zh-my', 'token'): [(('bank',), 'ngwe', True), (('road',), 'lam', False)],
          ('zh-my', 'grapheme'): [(('river',), 'myit', False)],
          ('zh-my', 'phrase'): [(('river', 'bank'), 'myit ngwe', False)],
          ('my-zh', 'token'): [(('nway',), 'bank', False)],
          ('my-zh', 'phrase'): [(('nway', 'lam'), 'bank road', False)]}
KEYS = [('zh-my', 'token', ('bank',)), ('zh-my', 'token', ('road',)), ('zh-my', 'grapheme', ('river',)),
        ('zh-my', 'phrase', ('river', 'bank')), ('my-zh', 'token', ('nway',)), ('my-zh', 'phrase', ('nway', 'lam'))]


class Fake:
    """A segment of space separated words: a unit a word, a model token a word."""

    def units(self, text):
        return tuple(text.split())

    def tokens(self, text):
        return [(n, n + 1, word) for n, word in enumerate(text.split())]

    def template(self, direction):
        return ''


class Tokens:
    """A tokenizer of single characters wrapped in a fixed chat template."""
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {'input_ids': [ord(c) % 1000 + 1 for c in text]}
        if return_offsets_mapping:
            out['offset_mapping'] = [(n, n + 1) for n in range(len(text))]
        return out

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        text = '<u>' + messages[0]['content'] + '</u><a>'
        return [ord(c) % 1000 + 1 for c in text] if tokenize else text


def frozen_index(folder):
    """The frozen tables of a small index on disk, and the fit report that names them."""
    reading, fit = e02_memory.module(), {'cal': {}}
    for (direction, kind), rows in TABLES.items():
        support, dominance, occurrence = 8, 0.6, 0.25
        entries = [dict(key=list(key), source_pattern=list(key), target_candidates=[[sense]], support=9, dominance=0.9,
                        collision=collision) for key, sense, collision in rows]
        data = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
        (folder / reading.table_name(direction, kind, support, dominance, occurrence)).write_bytes(data)
        fit['cal'].setdefault(direction, {})[kind] = {
            'closed_on_cal': False, 'chosen': {'support': support, 'dominance': dominance, 'occurrence': occurrence,
                                               'sha256': hashlib.sha256(data).hexdigest()}}
    fit['cal']['my-zh']['grapheme'] = {'closed_on_cal': True, 'chosen': {'failed': ['coverage']}}
    return fit


def with_index(test):
    folder = tempfile.TemporaryDirectory()
    try:
        fit = frozen_index(Path(folder.name))
        keys, tables = e02_memory.address(fit, Path(folder.name))
        test(fit, keys, tables, str(folder.name))
    finally:
        folder.cleanup()


class Address(unittest.TestCase):
    def test_the_address_holds_the_keys_of_the_open_cells_and_numbers_them(self):
        def look(fit, keys, tables, raw):
            self.assertEqual([(k['direction'], k['family'], tuple(k['key'])) for k in keys], KEYS)
            self.assertEqual(sorted(tables['my-zh']), ['phrase', 'token'])
            self.assertEqual([tables['zh-my']['token'][k]['index'] for k in (('bank',), ('road',))], [0, 1])
            self.assertTrue(all(k['index'] == tables[k['direction']][k['family']][tuple(k['key'])]['index'] for k in keys))
            facts = e02_memory.address_facts(keys)
            self.assertEqual((facts['keys'], len(facts['sha256'])), (6, 64))
            self.assertEqual(facts['by_direction'], {
                'zh-my': {'keys': 4, 'with_a_second_sense': 1, 'by_family': {'grapheme': 1, 'phrase': 1, 'token': 2}},
                'my-zh': {'keys': 2, 'with_a_second_sense': 0, 'by_family': {'phrase': 1, 'token': 1}}})
        with_index(look)

    def test_a_table_that_is_not_the_frozen_one_stops_the_address(self):
        with tempfile.TemporaryDirectory() as tmp:
            fit = frozen_index(Path(tmp))
            fit['cal']['zh-my']['token']['chosen']['sha256'] = 'f' * 64
            with self.assertRaises(RuntimeError):
                e02_memory.address(fit, Path(tmp))

    def test_matches_keep_the_longest_and_best_supported_and_do_not_overlap(self):
        def look(fit, keys, tables, raw):
            kept = e02_memory.matches('river bank road', 'zh-my', tables, Fake())
            self.assertEqual([(m['family'], m['key'], m['low'], m['high']) for m in kept],
                             [('phrase', ('river', 'bank'), 0, 10), ('token', ('road',), 11, 15)])
            self.assertEqual(e02_memory.matches('bank', 'zh-my', tables, Fake())[0]['collision'], True)
            self.assertEqual(e02_memory.matches('nothing', 'my-zh', tables, Fake()), [])
        with_index(look)

    def test_hits_sit_at_the_last_prompt_token_and_refuse_keys_with_a_second_sense(self):
        def look(fit, keys, tables, raw):
            tokenizer = Tokens()
            for source, want, refused in (('river bank road', [('phrase', 'bank'), ('token', 'road')], 0),
                                          ('river bank', [('phrase', 'bank')], 0), ('bank', [], 1)):
                user, text, ids = e02_memory.prompt(tokenizer, 'zh-my', source)
                low, high = e02_memory.source_span(text, 'zh-my', tokenizer)
                self.assertEqual(text[low:high], source)
                found, refused_seen = e02_memory.hits(text, ids, source, 'zh-my', tables, Fake(), tokenizer)
                self.assertEqual([(h['family'], h['position']) for h in found],
                                 [(family, text.index(word) + len(word) - 1) for family, word in want])
                self.assertEqual(refused_seen, refused)
            with self.assertRaises(RuntimeError):
                e02_memory.hits(text, ids[:-1] + [1], 'bank', 'zh-my', tables, Fake(), tokenizer)
        with_index(look)

    def test_the_hits_of_the_training_rows_come_from_the_prompt_and_the_hint_block_is_capped(self):
        def look(fit, keys, tables, raw):
            tokenizer, rows, sources = Tokens(), [], {}
            for n, (direction, source) in enumerate((('zh-my', 'river bank road'), ('my-zh', 'nway lam'), ('zh-my', 'plain words'))):
                _, _, ids = e02_memory.prompt(tokenizer, direction, source)
                rows.append({'id': 'r%d' % n, 'direction': direction, 'input_ids': ids + [7, 8], 'labels': [-100] * len(ids) + [7, 8],
                             'length': len(ids) + 2})
                sources['r%d' % n] = source
            facts = e02_memory.training_rows(rows, keys, tables, Fake(), tokenizer, sources)
            self.assertEqual((facts['rows'], facts['hits'], facts['refused'], facts['max_position_before_the_answer']), (3, 3, 0, True))
            self.assertEqual(facts['rows_with_a_hit'], {'zh-my': 1, 'my-zh': 1})
            block, count, omitted = e02_memory.hint_of({'hits': [{'index': n % len(keys), 'support': 5} for n in range(10)]},
                                                       keys, decode=str)
            self.assertEqual((count, omitted, json.loads(block)['translation_memory'][0]['support']), (8, 2, 5))
        with_index(look)


if torch is not None:
    class TinyBase(torch.nn.Module):
        """A causal model of the form the memory and the adapter expect: an embedding, layers with a query
        projection, a head; the loss over the labels."""

        def __init__(self, vocab=1024, hidden=16, layers=2):
            super().__init__()
            from types import SimpleNamespace
            self.config = SimpleNamespace(use_cache=True, vocab_size=vocab, hidden_size=hidden, _attn_implementation='eager',
                                       model_type='tiny', architectures=['TinyBase'])
            self.config.to_dict = lambda: {'model_type': 'tiny'}
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(vocab, hidden)
            self.model.layers = torch.nn.ModuleList(
                [torch.nn.ModuleDict({'q_proj': torch.nn.Linear(hidden, hidden)}) for _ in range(layers)])
            self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)
            generator = torch.Generator().manual_seed(1)
            for parameter in self.parameters():
                torch.nn.init.normal_(parameter, std=0.2, generator=generator)

        @property
        def device(self):
            return self.model.embed_tokens.weight.device

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def gradient_checkpointing_enable(self, **kwargs):
            return None

        def enable_input_require_grads(self):
            return None

        def prepare_inputs_for_generation(self, input_ids, attention_mask=None, **kwargs):
            return {'input_ids': input_ids, 'attention_mask': attention_mask}

        def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
            from types import SimpleNamespace
            hidden = self.model.embed_tokens(input_ids)
            if attention_mask is not None:                     # causal mixing of the positions up to each one
                hidden = hidden * attention_mask.unsqueeze(-1).to(hidden.dtype)
                hidden = hidden.cumsum(1) / torch.arange(1, hidden.shape[1] + 1, device=hidden.device)[None, :, None].to(hidden.dtype)
            for layer in self.model.layers:
                hidden = hidden + torch.tanh(layer['q_proj'](hidden))
            logits = self.lm_head(hidden).float()
            if labels is None:
                return SimpleNamespace(loss=None, logits=logits)
            shift = logits[:, :-1].reshape(-1, logits.shape[-1])
            return SimpleNamespace(loss=torch.nn.functional.cross_entropy(shift, labels[:, 1:].reshape(-1), ignore_index=-100),
                                   logits=logits)


@unittest.skipIf(torch is None, 'torch is not installed here')
class MemoryTests(unittest.TestCase):
    def rows(self, tokenizer):
        rows, sources = [], {}
        texts = {'zh-my': ['river bank road', 'river bank again', 'plain words here', 'more plain words'],
                 'my-zh': ['nway lam', 'nway lam too', 'other text', 'other text again']}
        for direction in common.DIRECTIONS:
            for n, source in enumerate(texts[direction]):
                _, _, ids = e02_memory.prompt(tokenizer, direction, source)
                row = {'id': '%s-%d' % (direction, n), 'direction': direction, 'role': 'fit',
                       'input_ids': ids + [301, 302, 303], 'labels': [-100] * len(ids) + [301, 302, 303], 'length': len(ids) + 3}
                rows.append(row)
                sources[row['id']] = source
            for n, source in enumerate(('river bank' if direction == 'zh-my' else 'nway lam', 'nothing here')):
                _, _, ids = e02_memory.prompt(tokenizer, direction, source)
                row = {'id': '%s-cal-%d' % (direction, n), 'direction': direction, 'role': 'cal',
                       'input_ids': ids + [304, 305], 'labels': [-100] * len(ids) + [304, 305], 'length': len(ids) + 2}
                rows.append(row)
                sources[row['id']] = source
        return rows, sources

    def plan(self, keys, raw, layers=2, hidden=16):
        return {'recipe': dict(f01_train.RECIPE, loss_weighting='direction', epochs=1, rows_per_direction_per_step=2,
                               microbatch_rows=2, lr=1e-2, cal_every=2),
                'steps': {'total': 2, 'warmup': 1, 'checkpoints': [2]},
                'index': {'raw_dir': raw, 'address': e02_memory.address_facts(keys)},
                'memory': {'parameters': {'table': len(keys) * hidden, 'gate': hidden + 1, 'out': hidden * hidden},
                           'trainable_parameters': len(keys) * hidden + hidden * hidden + hidden + 1},
                'controls': {'adapter': {'modules': ('q_proj',), 'r': 2, 'lora_alpha': 4, 'lora_dropout': 0.0,
                                         'trainable_parameters': layers * 2 * hidden * 2}},
                'data': {'inputs': {}}}

    def train(self, arm, keys, tables, raw):
        import e02_train
        tokenizer = Tokens()
        rows, sources = self.rows(tokenizer)
        results, original = Path(tempfile.mkdtemp()), common.RESULTS
        common.RESULTS = results
        try:
            common.write_new(results / 'E02' / 'plan.json', {'status': 'REGISTERED_BEFORE_TRAINING'})
            return e02_train.train(arm, results / 'run', self.plan(keys, raw), loader=lambda: TinyBase().eval(),
                                   rows=rows, sources=sources, tokenizer=tokenizer, segment=Fake(), hidden=16, dim=16,
                                   address=(keys, tables), device='cpu')
        finally:
            common.RESULTS = original

    def test_the_memory_writes_nothing_at_its_start_and_the_shuffled_one_keeps_its_vectors(self):
        memory = Memory(5, 16, 16)
        hidden = torch.arange(64).float().reshape(1, 4, 16)
        self.assertEqual(float(memory(hidden, [[(1, 0), (3, 2)]]).abs().max()), 0.0)
        self.assertIsNone(memory(hidden, [[]]))
        self.assertEqual(memory.parameters_of(), {'table': 80, 'gate': 17, 'out': 256})
        passed = Memory(9, 4, 3)
        with torch.no_grad():
            passed.table.copy_(torch.arange(27).float().reshape(9, 3))
        e02_memory.shuffled(passed, 7)
        self.assertEqual(sorted(passed.table.flatten().tolist()), list(range(27)))
        own = torch.arange(27).float().reshape(9, 3)
        self.assertFalse(any((passed.table[n] == own[n]).all() for n in range(9)))

    def test_the_trained_memory_passes_the_gates_that_do_not_depend_on_learning(self):
        def trained(fit, keys, tables, raw):
            value = self.train('memory', keys, tables, raw)
            self.assertEqual(sorted(g['name'] for g in value['functional_gates']), sorted(e02_memory.FUNCTIONAL))
            self.assertLessEqual(set(value['functional_failed']), {'learnable'})
            self.assertTrue(all(value['checks'][k] for k in (
                'off_equals_the_base_token_for_token', 'reload_reproduces_the_trained_answers', 'base_not_moved',
                'zero_injection', 'miss_equivalence', 'future_isolation', 'request_isolation', 'conflict_refusal', 'reload')))
            self.assertEqual(value['hits']['rows_with_a_hit'], {'zh-my': 3, 'my-zh': 3})
            self.assertEqual(value['functional_gates'][0]['detail']['max_abs'], 0.0)
            self.assertTrue((Path(value['selected']['path']).parents[1] / 'candidate' / 'memory.pt').is_file())
        with_index(trained)

    def test_the_adapter_of_the_plan_is_trained_on_the_same_steps(self):
        try:
            import peft  # noqa: F401
        except ImportError:
            self.skipTest('peft is not installed here')

        def trained(fit, keys, tables, raw):
            value = self.train('adapter', keys, tables, raw)
            self.assertEqual((value['trainable_parameters'], value['modules_wrapped']), (128, 2))
            self.assertEqual([g['name'] for g in value['functional_gates']], ['reload'])
            self.assertTrue(value['checks']['reload_reproduces_the_trained_answers'])
            self.assertTrue(value['checks']['off_equals_the_base_token_for_token'])
        with_index(trained)


class Node(unittest.TestCase):
    """The receipt of E02 over the directories the workers leave; no model and no torch."""

    @staticmethod
    def arm(root, name, mechanical, trained):
        train, run = root / ('train-' + name), root / ('run-' + name)
        for path in (train, run):
            path.mkdir()
        import f01_node
        receipt = dict({k: None for k in f01_node.TRAINING},
                       **{'plan': {'file': 'plan.json', 'sha256': 'b' * 64}, 'functional_failed': [], 'hits': {},
                          'checks': {'reload_reproduces_the_trained_answers': True, 'base_not_moved': True}})
        if trained:
            receipt['functional_gates'] = [{'name': n, 'ok': True, 'detail': {}} for n in e02_memory.FUNCTIONAL]
        common.write_new(train / 'train_receipt.json', receipt)
        common.write_new(run / 'worker_receipt.json', {
            'records': {'rows': 192, 'sha256': 'c' * 64}, 'tables': {}, 'speed': {'wall_seconds': 1.0}, 'adapter': {},
            'budget': {'sha256': 'd' * 64}, 'decoding': {}})
        common.write_new(run / 'gate.json', {
            'mechanical': mechanical, 'failed_readings': [], 'sets': {}, 'bootstrap': 'families',
            'base': {'sha256': 'e' * 64}, 'candidate': {}})
        return str(run), str(train)

    def test_an_arm_that_passed_the_mechanical_step_and_was_not_read_is_blocked_not_negative(self):
        import e02_node
        import f01_node

        def mark(key, direction, screen, base, candidate):
            return {'key': key * 64, 'direction': direction, 'screen': screen, 'base': base, 'candidate': candidate}

        marks = [mark('a', 'zh-my', True, 'minor', 'correct'), mark('b', 'my-zh', True, 'correct', 'correct'),
                 mark('c', 'zh-my', False, 'correct', 'correct'), mark('d', 'my-zh', False, 'minor', 'minor')]
        with tempfile.TemporaryDirectory() as tmp:
            root, original = Path(tmp), common.RESULTS
            common.RESULTS = root / 'results'
            try:
                common.write_new(common.RESULTS / 'E02' / 'plan.json', {
                    'base': {}, 'rule': '', 'development_gate': {'full_dev192': 'as F01'}, 'selection': 'cal',
                    'functional_gates': {},
                    'index': {'address': {}, 'verified': {}},
                    'memory': {k: None for k in ('keys', 'by_direction', 'trainable_parameters', 'parameters', 'written_at',
                                                  'initialisation', 'gate', 'refusal', 'scale_not_registered')}})
                memory = self.arm(root, 'memory', {'screen_64': True, 'full_dev192': True}, True)
                adapter = self.arm(root, 'adapter', {'screen_64': False, 'full_dev192': False}, False)
                shuffled = self.arm(root, 'shuffled', {'screen_64': True, 'full_dev192': False}, False)
                marks_file = root / 'marks.json'
                common.write_new(marks_file, marks)
                runs = {'memory': memory[0], 'adapter': adapter[0], 'shuffled': shuffled[0]}
                unread, _ = e02_node.run(memory[1], adapter[1], runs, (), 'unread.json')
                read, digest = e02_node.run(memory[1], adapter[1], runs, ['run-memory=%s' % marks_file], 'read.json')
            finally:
                common.RESULTS = original
        arms = {c['arm']: c for c in unread['candidates']}
        self.assertEqual((unread['status'], unread['new_candidate'], unread['usable_start']['candidate']), ('BLOCKED', False, None))
        self.assertEqual((arms['memory']['status'], arms['memory']['classes_not_read']), ('BLOCKED', True))
        self.assertEqual(arms['memory']['gate']['steps']['screen_semantic'], None)
        self.assertEqual(arms['adapter']['status'], 'COMPLETE_NEGATIVE')          # it failed the mechanical step
        self.assertEqual(arms['shuffled']['status'], 'COMPLETE_NEGATIVE')         # a reading could not have saved it
        self.assertNotIn('classes_not_read', arms['shuffled'])
        self.assertEqual([text[:11] for text in unread['not_proven'] if 'classes were not read' in text], ['run-memory:'])
        self.assertEqual((read['status'], read['new_candidate'], read['usable_start']['candidate']), ('PASS', True, 'run-memory'))
        self.assertEqual(read['gain_attributed_to_the_memory'], True)
        self.assertEqual(read['candidates'][0]['status'], 'PASS')
        self.assertEqual(read['candidates'][0]['plan']['gate'], {'full_dev192': 'as F01'})     # read under the name of the plan
        self.assertEqual(len(digest), 64)


if __name__ == '__main__':
    unittest.main()
