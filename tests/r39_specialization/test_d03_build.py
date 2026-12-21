"""R39-DENSE-R1: D03 builds the unified dataset (scripts/r39_specialization/d03_build.py)."""
import json
import random
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization', HERE.parents[1] / 'scripts' / 'r38_r7'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import textutil  # noqa: E402
import d03_build as d03  # noqa: E402

ZH = '外面开始下小雨了，出门记得带伞。'
MY = 'အပြင်မှာ မိုးဖွဲဖွဲ စရွာနေပြီ၊ အပြင်ထွက်ရင် ထီးယူသွားဖို့ နော်။'
LONG = '今天天气很好我们一起去公园散步然后再去吃午饭好吗我很久没有这样放松过了'
END, TAIL = chr(20020), chr(20026)     # the assistant end marker, and what a template appends after it


def pair(track, number, state='QUALIFIED_CANDIDATE', **changes):
    base = {'id': '%s-%06d' % (track, number), 'track': track, 'direction': 'zh-my', 'source': ZH, 'target': MY,
            'group': 'LG-%s-%06d' % (track, number), 'chain': [], 'state': state}
    base.update(changes)
    return base


def wave(track, number, state='QUALIFIED_CANDIDATE', **changes):
    base = {'id': 'R39-W01-%s-%06d' % (track, number), 'track': track, 'direction': 'zh-my', 'source': ZH, 'target': MY,
            'family_id': 'R39-W01-%s-F%06d' % (track, number), 'state': state}
    base.update(changes)
    return base


class FakeTokenizer:
    """A character tokenizer whose assistant turn is the content and one end marker; a template may put a
    newline inside the turn or append a tail after the end marker."""
    eos_token_id, bos_token_id = 120020, 120000

    def __init__(self, newline=False, tail=False):
        self.newline, self.tail = newline, tail

    def __len__(self):
        return 120818

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [100000 + ord(c) for c in text]}

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True):
        text = ''.join(m['content'] + ('\n' if self.newline else '')
                       + ((END + (TAIL if self.tail else '')) if m['role'] == 'assistant' else '') for m in messages)
        return [100000 + ord(c) for c in text]


class NearIndex(unittest.TestCase):
    def test_agrees_with_the_rule_of_r7_on_random_texts(self):
        rng = random.Random(152)
        alphabet = 'abcdefghij'

        def text(count):
            return ''.join(rng.choice(alphabet) for _ in range(count))

        texts = [text(rng.randint(0, 40)) for _ in range(150)]
        entries = [('t%03d' % i, t) for i, t in enumerate(texts)] + [('dup', texts[0])]
        queries = texts + [t[:len(t) // 2] + 'xy' + t[len(t) // 2 + 2:] for t in texts[:80]] + [text(20) for _ in range(50)]
        queries += ['', 'a', 'ab', 'abc']
        for threshold in (0.8, 0.5, 0.95):
            rule, index = textutil.NearDuplicates(entries), common.NearIndex(entries, threshold)
            for query in queries:
                self.assertEqual(index.matches(query), rule.matches(query, threshold), (threshold, query))

    def test_the_probes_find_a_near_duplicate_of_a_text_of_common_trigrams(self):
        entries = [('a', 'hello world how are you'), ('b', 'hello world how are yau'), ('c', 'something else entirely')]
        self.assertEqual(common.NearIndex(entries).matches('hello world how are you'), ['a', 'b'])


class Groups(unittest.TestCase):
    def test_the_label_is_the_smallest_id_whatever_the_order(self):
        one, two = d03.Groups(), d03.Groups()
        for left, right in (('c', 'd'), ('a', 'b'), ('b', 'c')):
            one.union(left, right)
        for left, right in (('d', 'c'), ('c', 'b'), ('b', 'a')):
            two.union(left, right)
        self.assertEqual([one.find(k) for k in 'abcd'], ['a'] * 4)
        self.assertEqual([two.find(k) for k in 'abcd'], ['a'] * 4)

    def test_a_group_has_one_role_and_the_three_roles_are_used(self):
        roles = {d03.role_of('group-%d' % n) for n in range(400)}
        self.assertEqual(roles, set(d03.ROLES))
        self.assertEqual(d03.role_of('group-7'), d03.role_of('group-7'))
        self.assertNotEqual(d03.role_of('group-7'), d03.role_of('group-7', seed='other'))


class Rows(unittest.TestCase):
    def test_what_becomes_a_row(self):
        doc = {'id': 'E1-001-0001', 'track': 'E1', 'group': 'LG-E1-001-0001', 'text': MY, 'spans': [{'span': 'မိုး'}],
               'state': 'QUALIFIED_CANDIDATE'}
        row = d03.to_row(doc, 'E1', 'D01')
        self.assertEqual((row['kind'], row['direction'], row['family'], row['text']), ('doc', None, 'LG-E1-001-0001', MY))
        self.assertIsNone(d03.to_row(dict(doc, state='FAILED'), 'E1', 'D01'))
        case = pair('E3', 3, 'GATING_CASE_WITHOUT_TARGET', target='', label={'expected_action': 'ABSTAIN'})
        row = d03.to_row(case, 'E3', 'D01')
        self.assertEqual((row['kind'], row['target'], row['label']), ('gating', None, {'expected_action': 'ABSTAIN'}))
        gate = wave('B4', 1, 'GATING_CASE', target=MY, expected_action='ACCEPT')
        self.assertEqual(d03.to_row(gate, 'B4', 'D02')['kind'], 'gating')
        self.assertIsNone(d03.to_row(pair('FT', 1, 'ISOLATED_UNCERTAIN'), 'FT', 'D01'))
        row = d03.to_row(pair('FT', 1, entity_id='E9'), 'FT', 'D01')
        self.assertEqual((row['kind'], row['family'], row['entity_id'], row['origin']), ('pair', 'LG-FT-000001', 'E9', 'D01'))
        self.assertEqual(d03.to_row(wave('B2', 4), 'B2', 'D02')['family'], 'R39-W01-B2-F000004')

    def test_the_sides_by_language(self):
        self.assertEqual(d03.side_texts({'kind': 'pair', 'direction': 'my-zh', 'source': MY, 'target': ZH}),
                         {'zh': [ZH], 'my': [MY]})
        self.assertEqual(d03.side_texts({'kind': 'gating', 'direction': 'zh-my', 'source': ZH, 'target': None}),
                         {'zh': [ZH], 'my': []})


class Build(unittest.TestCase):
    def run_build(self, items, protected=(), lineage=None):
        rows, removals = d03.build([(item['track'], 'D01', item) for item in items], list(protected), lineage)
        return {row['id']: row for row in rows}, removals

    def test_a_record_stays_together_and_the_mirror_is_the_same_group(self):
        rows, _ = self.run_build([pair('E2', 1, group='LG-E2-1', id='E2-001-0001-A', source='例子的来源。', target='ဥပမာရင်းမြစ်။'),
                                 pair('E2', 2, group='LG-E2-1', id='E2-001-0001-B', source='例子的来源。', target='ဒါကဥပမာရဲ့ရင်းမြစ်ပါ။'),
                                 pair('FT', 5, id='FT-000005'), pair('FT', 6, id='FT-000006', direction='my-zh', source=MY, target=ZH),
                                 pair('FT', 7, id='FT-000007', source='完全不同的另一句话，讲的是别的事情。', target='လုံးဝမတူဘူး။')])
        self.assertEqual(rows['E2-001-0001-A']['group'], rows['E2-001-0001-B']['group'])
        self.assertEqual((rows['FT-000005']['group'], rows['FT-000006']['group']), ('FT-000005',) * 2)
        self.assertEqual(rows['FT-000007']['group'], 'FT-000007')
        self.assertEqual({r['state'] for r in rows.values()}, {'IN_DATASET'})

    def test_the_same_pair_twice_keeps_the_smallest_id(self):
        rows, removals = self.run_build([pair('FT', 2), pair('FT', 1), pair('FT', 3, source='另一句话。', target='အခြားစာကြောင်း။')])
        self.assertEqual(removals['duplicates'], [['FT-000001', 'FT-000002']])
        self.assertEqual((rows['FT-000001']['state'], rows['FT-000002']['state']), ('IN_DATASET', 'DUPLICATE_REMOVED'))

    def test_near_duplicates_are_one_group(self):
        changed = LONG[:20] + '们' + LONG[21:]
        self.assertGreaterEqual(textutil.jaccard(textutil.trigrams(LONG), textutil.trigrams(changed)), 0.8)
        rows, removals = self.run_build([pair('FT', 1, source=LONG, target=MY), pair('FT', 2, source=changed, target='တစ်ခြားဘာသာပြန်။'),
                                         pair('FT', 3, source=ZH, target='မတူပါ။')])
        self.assertEqual((rows['FT-000001']['group'], rows['FT-000002']['group']), ('FT-000001',) * 2)
        self.assertEqual(rows['FT-000003']['group'], 'FT-000003')
        self.assertEqual(removals['near_duplicate_links']['zh'], 2)

    def test_a_group_that_touches_an_old_evaluation_role_is_taken_out_whole(self):
        rows, removals = self.run_build(
            [pair('FT', 1), pair('FT', 2, source=LONG, target=MY), pair('FT', 3, source='无关的一句。', target='မဆိုင်ဘူး။')],
            protected=[('dev192:zh-my:0123456789ab:my', textutil.normalize(MY))])
        self.assertEqual([rows[k]['state'] for k in ('FT-000001', 'FT-000002', 'FT-000003')],
                         ['ISOLATED_EVALUATION_OVERLAP'] * 2 + ['IN_DATASET'])
        self.assertEqual(removals['evaluation_overlap_groups'], 1)
        self.assertEqual(removals['isolation_control'], {'queries': 1, 'found': 1})
        self.assertEqual(rows['FT-000001']['role'], rows['FT-000002']['role'])

    def test_entities_of_one_lineage_are_one_group(self):
        items = [wave('B6', 1, entity_id='E1'), wave('B6', 2, entity_id='E2', source='另一个实体。', target='အခြား။'),
                 wave('B6', 3, entity_id='E9', source='第三个实体。', target='တတိယ။')]
        rows, _ = self.run_build(items, lineage={'E1': 'LIN-1', 'E2': 'LIN-1'})
        self.assertEqual((rows['R39-W01-B6-000001']['group'], rows['R39-W01-B6-000002']['group']),
                         ('R39-W01-B6-000001',) * 2)
        self.assertEqual(rows['R39-W01-B6-000003']['group'], 'R39-W01-B6-000003')

    def test_no_text_lies_in_two_groups_and_no_group_crosses_roles(self):
        rng = random.Random(7)
        items = [pair('FT', n, source=LONG[:rng.randint(8, 34)], target=MY[:rng.randint(8, 30)]) for n in range(1, 90)]
        rows, _ = self.run_build(items)
        roles = {row['group']: row['role'] for row in rows.values()}
        self.assertTrue(all(roles[row['group']] == row['role'] for row in rows.values()))
        seen = {}
        for row in rows.values():
            for language, texts in d03.side_texts(row).items():
                for text in texts:
                    self.assertEqual(seen.setdefault((language, text), row['group']), row['group'])


class Tokenize(unittest.TestCase):
    def rows(self):
        return [{'id': 'FT-000001', 'track': 'FT', 'kind': 'pair', 'role': 'fit', 'direction': 'zh-my', 'state': 'IN_DATASET',
                 'source': ZH, 'target': MY},
                {'id': 'E1-000001', 'track': 'E1', 'kind': 'doc', 'role': 'cal', 'direction': None, 'state': 'IN_DATASET',
                 'text': MY},
                {'id': 'R39-W01-B4-000001', 'track': 'B4', 'kind': 'gating', 'role': 'dev_probe', 'direction': 'zh-my',
                 'state': 'IN_DATASET', 'source': ZH, 'target': None},
                {'id': 'FT-000002', 'track': 'FT', 'kind': 'pair', 'role': 'fit', 'direction': 'my-zh', 'state': 'IN_DATASET',
                 'source': MY, 'target': ZH},
                {'id': 'FT-000003', 'track': 'FT', 'kind': 'pair', 'role': 'fit', 'direction': 'zh-my', 'state': 'DUPLICATE_REMOVED',
                 'source': ZH, 'target': MY}]

    def test_the_turn_is_the_target_and_the_end_marker(self):
        from mtpruning.corpus import build_prompt
        tokens, facts = d03.tokenize_rows(self.rows(), {'fake': FakeTokenizer()})
        ids = lambda text: [100000 + ord(c) for c in text]               # noqa: E731
        prompt = build_prompt('zh', 'my', ZH)[0]
        self.assertEqual(tokens['fake']['FT-000001'],
                         {'prompt_ids': ids(prompt), 'response_ids': ids(MY) + [120020], 'tail_ids': []})
        self.assertEqual(tokens['fake']['E1-000001'], {'ids': ids(MY)})
        self.assertEqual(tokens['fake']['R39-W01-B4-000001'], {'prompt_ids': ids(ZH)})
        self.assertNotIn('FT-000003', tokens['fake'])
        self.assertTrue(facts['fake']['assistant_turn_is_target_then_eos'])
        self.assertEqual(facts['fake']['rows_with_a_target'], 2)
        self.assertEqual({k: v for k, v in facts['fake']['tokens'].items() if k.endswith('|rows')},
                         {'doc|E1|cal|rows': 1, 'pair|FT|fit|zh-my|rows': 1, 'pair|FT|fit|my-zh|rows': 1})
        self.assertEqual(facts['fake']['tokens']['pair|FT|fit|zh-my|supervised_tokens'], len(MY) + 1)
        self.assertEqual(facts['fake']['tokens']['pair|FT|fit|zh-my|rows_within_max_sequence'], 1)
        self.assertEqual(facts['fake']['tokens']['gating|B4|dev_probe|zh-my|prompt_only_rows'], 1)
        self.assertEqual(facts['fake']['template_after_the_end_token'], {})

    def test_what_a_template_appends_after_the_end_token_is_kept_apart(self):
        tokens, facts = d03.tokenize_rows(self.rows(), {'tail': FakeTokenizer(tail=True)})
        ids = lambda text: [100000 + ord(c) for c in text]               # noqa: E731
        self.assertTrue(facts['tail']['assistant_turn_is_target_then_eos'])
        self.assertEqual(tokens['tail']['FT-000001']['response_ids'], ids(MY) + [120020])
        self.assertEqual(tokens['tail']['FT-000001']['tail_ids'], ids(TAIL))
        self.assertEqual(facts['tail']['template_after_the_end_token'], {'[120026]': 2})

    def test_a_template_that_adds_to_the_turn_is_counted_and_long_rows_are_counted(self):
        _, facts = d03.tokenize_rows(self.rows(), {'nl': FakeTokenizer(newline=True)}, max_sequence=20)
        self.assertFalse(facts['nl']['assistant_turn_is_target_then_eos'])
        self.assertEqual(facts['nl']['rows_where_the_turn_differs_from_target_then_eos'], 2)
        self.assertEqual(facts['nl']['rows_over_max_sequence'], 3)
        self.assertEqual(facts['nl']['tokens']['rows_over_max_sequence|FT'], 2)
        self.assertEqual(facts['nl']['tokens']['pair|FT|fit|zh-my|rows_within_max_sequence'], 0)


class Inputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.original_results = common.RESULTS
        common.RESULTS = self.root / 'results'

    def tearDown(self):
        common.RESULTS = self.original_results
        self.tmp.cleanup()

    def test_the_inputs_are_checked_against_the_receipts(self):
        data = self.root / 'data'
        for directory, node, key, files in (('d01-v2', 'D01', 'snapshot', {'items-FT.jsonl': [pair('FT', 1)]}),
                                            ('d02', 'D02', 'snapshot_output', {'items-B2.jsonl': [wave('B2', 1)]})):
            for name, rows in files.items():
                path = data / directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
            common.write_new(common.RESULTS / node / 'receipt.json',
                             {key: {name: {'sha256': common.sha256_file(data / directory / name), 'rows': len(rows)}
                                    for name, rows in files.items()}})
        items, dictionary, facts = d03.load_inputs(data)
        self.assertEqual([(t, o, i['id']) for t, o, i in items], [('FT', 'D01', 'FT-000001'), ('B2', 'D02', 'R39-W01-B2-000001')])
        self.assertEqual(len(facts), 2)
        (data / 'd01-v2' / 'items-FT.jsonl').write_text('{}\n', encoding='utf-8')
        with self.assertRaises(RuntimeError):
            d03.load_inputs(data)

    def test_the_protected_texts_come_from_the_recorded_archive(self):
        r7 = self.root / 'r7'
        r7.mkdir()
        members = {'r38-r7-a01-dataset-v1/train.json': {'rows': [{'direction': 'my-zh', 'source': MY, 'target': ZH,
                                                                   'token_record_sha256': 'a' * 64}]},
                   'r38-r7-a03-panels-v1/panels.json': {'rows': [{'direction': 'zh-my', 'source': ZH, 'reference': MY,
                                                                    'screen': True, 'token_record_sha256': 'b' * 64}]}}
        archive = r7 / 'r7.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            for name, value in members.items():
                data = json.dumps(value, ensure_ascii=False).encode('utf-8')
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, __import__('io').BytesIO(data))
        original = d03.R7_ARCHIVE, d03.R7_FILE_SHA256
        d03.R7_ARCHIVE = {'name': 'r7.tar.gz', 'bytes': archive.stat().st_size, 'sha256': common.sha256_file(archive)}
        d03.R7_FILE_SHA256 = {'train': None, 'panels': None}
        try:
            entries, facts = d03.protected_texts(self.root)
        finally:
            d03.R7_ARCHIVE, d03.R7_FILE_SHA256 = original
        self.assertEqual(len(entries), 4)
        self.assertEqual([label for label, _ in entries], ['r7-train:my-zh:aaaaaaaaaaaa:zh', 'r7-train:my-zh:aaaaaaaaaaaa:my',
                                                          'dev192:zh-my:bbbbbbbbbbbb:zh', 'dev192:zh-my:bbbbbbbbbbbb:my'])
        self.assertEqual(dict(entries)['dev192:zh-my:bbbbbbbbbbbb:my'], textutil.normalize(MY))
        self.assertEqual((facts['r7_train_rows'], facts['dev192_rows'], facts['dev192_screen_rows']), (1, 1, 1))


def sentences(count):
    """`count` pairs of four different words each: nothing two of them share enough of to be grouped."""
    zh_words = '天气 市场 学校 朋友 晚饭 公交 电影 医院 书桌 花园 电话 旅行'.split()
    my_words = 'မိုး အိမ် ကျောင်း မိတ်ဆွေ ထမင်း ဘတ်စ် ရုပ်ရှင် ဆေးရုံ စားပွဲ ဥယျာဉ် ဖုန်း ခရီး'.split()
    rng = random.Random(3)
    return [(''.join(rng.sample(zh_words, 4)) + '。', ' '.join(rng.sample(my_words, 4)) + '။') for _ in range(count)]


class Node(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.original_results = common.RESULTS
        common.RESULTS = self.root / 'results'
        data = self.root / 'data'
        files = {('d01-v2', 'D01', 'snapshot'): {
            'items-FT.jsonl': [pair('FT', n * 2 + (d == 'my-zh'), direction=d, **dict(zip(('source', 'target'), (source, target))))
                               for n, (source, target) in enumerate(sentences(12), 1)
                               for d, (source, target) in ((d, (s, t) if d == 'zh-my' else (t, s)) for d in ('zh-my', 'my-zh')
                                                           for s, t in [(source, target)])],
            'docs-E1.jsonl': [{'id': 'E1-%06d' % n, 'track': 'E1', 'group': 'LG-E1-%06d' % n, 'text': MY * (n % 2 + 1),
                               'spans': [], 'state': 'QUALIFIED_CANDIDATE'} for n in range(1, 4)]},
                 ('d02', 'D02', 'snapshot_output'): {
            'items-B2.jsonl': [wave('B2', n, source='第二轨的第%d句话。' % n, target='ဒုတိယ။' * (n % 2 + 1)) for n in range(1, 5)],
            'items-B4.jsonl': [wave('B4', 1, 'GATING_CASE', expected_action='ABSTAIN', target=None)],
            'dictionary-E4.jsonl': [{'entity_id': 'E1', 'lineage_group_id': 'LIN-1'}]}}
        for (directory, node, key), tables in files.items():
            recorded = {}
            for name, rows in tables.items():
                path = data / directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
                recorded[name] = {'sha256': common.sha256_file(path), 'rows': len(rows)}
            common.write_new(common.RESULTS / node / 'receipt.json', {key: recorded})
        self.data = data

    def tearDown(self):
        common.RESULTS = self.original_results
        self.tmp.cleanup()

    def test_the_node_passes_and_writes_once(self):
        elsewhere = [('dev192:my-zh:0123456789ab:my', textutil.normalize('မနက်ဖြန်မနက်မှာ မိုးရွာမယ်လို့ ထင်ပါတယ် ဆရာကြီး။'))]
        original = d03.load_tokenizers, d03.protected_texts
        d03.load_tokenizers = lambda: {'fake': FakeTokenizer()}
        d03.protected_texts = lambda root: (elsewhere, {'protected_texts': len(elsewhere)})
        try:
            receipt, digest = d03.run(self.data, 'receipt.json', 'd03')
            with self.assertRaises(FileExistsError):
                d03.run(self.data, 'receipt-2.json', 'd03')
        finally:
            d03.load_tokenizers, d03.protected_texts = original
        self.assertEqual(receipt['status'], 'BLOCKED')
        self.assertTrue(receipt['structure_passed'])
        self.assertEqual(receipt['removals']['isolation_control'], {'queries': 1, 'found': 1})
        self.assertEqual(receipt['self_checks'], {'faults': []})
        self.assertGreater(receipt['sft_fit']['zh-my']['pairs'], 0)
        self.assertGreater(receipt['sft_fit']['my-zh']['pairs'], 0)
        self.assertEqual(receipt['summary']['SFT']['states'], {'IN_DATASET': 28})
        self.assertEqual(receipt['summary']['ENGRAM']['states'], {'IN_DATASET': 4})
        self.assertNotIn('LOOP', receipt['summary'])
        self.assertEqual(receipt['tokenizers']['fake']['assistant_turn_is_target_then_eos'], True)
        self.assertEqual(receipt['snapshot']['rows.jsonl']['rows'], 32)
        self.assertEqual(receipt['snapshot']['tokens-fake.jsonl']['rows'], 32)
        self.assertEqual(receipt['sft_fit']['zh-my']['fake']['rows_within_max_sequence'],
                         receipt['sft_fit']['zh-my']['pairs'])
        self.assertTrue((self.data / 'd03' / 'tokens-fake.jsonl').exists())
        self.assertEqual(common.sha256_file(common.RESULTS / 'D03' / 'receipt.json'), digest)
        self.assertEqual(common.read_json(common.RESULTS / 'D03' / 'receipt.json')['status'], 'BLOCKED')


if __name__ == '__main__':
    unittest.main()
