"""R39-DENSE-R1 K01A: the same-source teacher source pack (scripts/r39_specialization/k01_teacher/k01_pack.py) and
the identity reading of the 30B teacher (k01c_identity.py). The admitted rows are synthetic; nothing is read from
the data root and nothing is written into the real tree."""
import json
import os
import random
import struct
import sys
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'k01_teacher',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import admission  # noqa: E402
import k01_pack  # noqa: E402
import k01c_identity  # noqa: E402
import k01c_generate  # noqa: E402

BURMESE = 'ရန်ကုန်မြို့မှာ နေမည့်အကြောင်း သူက ပြောခဲ့ပါတယ်။'
LABELS = {'FT': ['日常', '购物', '否定条件', '词义歧义'], 'B2': [None], 'B6': [None]}


def rows(count=300):
    """Admitted teacher_source rows as the snapshot holds them: fit pairs with a reference, FT invariants and,
    on B6, alignment spans; one row of four has the text of another row of the other direction as its source."""
    out = []
    for index in range(count):
        track = ('FT', 'FT', 'FT', 'B2', 'B6')[index % 5]
        direction = common.DIRECTIONS[index % 2]
        source = ('ကုန်ပစ္စည်းအမှတ် %d ကို နေ့စဉ် စစ်ဆေးပါ။' if direction == 'my-zh' else '第%d号设备每天都要检查。') % index
        if index % 8 == 3 and index >= 8:                     # the other direction of the pair five rows before
            source = out[index - 5]['target']
        target = ('设备%d号。' if direction == 'my-zh' else 'စက်ပစ္စည်း အမှတ် %d။') % index
        row = {'id': '%s-TEST-%04d' % (track, index), 'family': 'F-%04d' % (index // 3), 'group': 'G-%04d' % (index // 3),
               'track': track, 'origin': 'D01' if track == 'FT' else 'D02', 'role': 'fit', 'kind': 'pair', 'state': 'IN_DATASET',
               'direction': direction, 'source': source, 'target': target, 'category': None, 'chain': [], 'unified_group': None}
        if track == 'FT':
            row['category'] = LABELS['FT'][index % 4]
            row['invariants'] = ['否定条件:没有原始发票%d' % index]
        if track == 'B6':
            row.update(entity_id='ENT-%d' % index, alignments=[{'sense_id': 's%d' % index, 'source_span': source[:6],
                                                                 'target_span': target}])
        out.append(row)
    return out


def admit(table):
    """The admission read from the synthetic rows: what admission.admitted and admission.snapshot return."""
    return (patch('admission.admitted', return_value=(table, 'a' * 64)), patch('admission.snapshot', return_value=(table, 'b' * 64)),
            patch.dict(os.environ, {'R39_TEACHER_SOURCE_REVIEW': '/x/review/all/teacher_source.all-v2.reviewed.json'}))


def gguf(path):
    """A GGUF file of two tensors: the header, the tensor directory, the padding, a little data."""
    def string(text):
        data = text.encode('utf-8')
        return struct.pack('<Q', len(data)) + data

    def pair(key, kind, payload):
        return string(key) + struct.pack('<I', kind) + payload

    meta = pair('general.architecture', 8, string('hunyuan_moe')) + pair('general.alignment', 4, struct.pack('<I', 32)) \
        + pair('tokenizer.ggml.tokens', 9, struct.pack('<IQ', 8, 3) + string('a') + string('b') + string('c')) \
        + pair('llama.expert_count', 4, struct.pack('<I', 8))
    head = b'GGUF' + struct.pack('<IQQ', 3, 2, 4) + meta      # version 3, two tensors, four pairs
    tensor = string('blk.0.attn') + struct.pack('<I', 2) + struct.pack('<QQ', 4, 4) + struct.pack('<I', 1) + struct.pack('<Q', 0)
    tensor += string('blk.0.expert.0') + struct.pack('<I', 2) + struct.pack('<QQ', 4, 4) + struct.pack('<I', 12) + struct.pack('<Q', 32)
    path.write_bytes(head + tensor + b'\x00' * 64)


class Allocation(unittest.TestCase):
    def test_seats_follow_the_sizes_with_the_rest_to_the_largest_remainders(self):
        got = k01_pack.allocate({'a': 10, 'b': 1, 'c': 89}, 50)
        self.assertEqual(sum(got.values()), 50)
        self.assertEqual(got['a'], 5)
        self.assertEqual(got['b'] + got['c'], 45)                              # one of the two takes the half seat
        self.assertEqual(got, k01_pack.allocate({'c': 89, 'a': 10, 'b': 1}, 50))   # a tie is settled by the seeded hash
        self.assertEqual(k01_pack.allocate({'a': 10, 'b': 1}, 11), {'a': 10, 'b': 1})
        self.assertEqual(k01_pack.allocate({'a': 10, 'b': 1}, 0), {'a': 0, 'b': 0})
        with self.assertRaises(ValueError):
            k01_pack.allocate({'a': 10}, 11)

    def test_the_pilot_is_sixty_four_a_direction_by_stratum_and_a_function_of_the_rows_alone(self):
        table = rows()
        picked = k01_pack.choose_pilot(table)
        self.assertEqual(Counter(r['direction'] for r in table if r['id'] in picked), {'zh-my': 64, 'my-zh': 64})
        shuffled = list(table)
        random.Random(7).shuffle(shuffled)
        self.assertEqual(k01_pack.choose_pilot(shuffled), picked)
        for direction in common.DIRECTIONS:
            sizes = Counter(k01_pack.label_of(r) for r in table if r['direction'] == direction)
            taken = Counter(k01_pack.label_of(r) for r in table if r['id'] in picked and r['direction'] == direction)
            self.assertEqual(sum(taken.values()), 64)
            for label, size in sizes.items():                                  # proportional, never more than the stratum holds
                self.assertLessEqual(abs(taken[label] - 64 * size / sum(sizes.values())), 1.0)
                self.assertLessEqual(taken[label], size)
        with self.assertRaises(RuntimeError):
            k01_pack.choose_pilot(table[:100])


class Pack(unittest.TestCase):
    def setUp(self):
        self.table = rows()

    def build(self, tmp, identity=None):
        admitted, snapshot, environment = admit(self.table)
        with admitted, snapshot, environment:
            return k01_pack.build(Path('/none'), Path(tmp) / 'pack', identity)

    def test_the_pack_holds_sources_only_and_its_manifest_hashes_its_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = self.build(tmp)
            out = Path(tmp) / 'pack'
            manifest = common.read_json(out / 'manifest.json')
            self.assertEqual(common.sha256_file(out / 'manifest.json'), summary['manifest_sha256'])
            for entry in manifest['files']:
                data = (out / entry['path']).read_bytes()
                self.assertEqual(common.sha(data), entry['sha256'], entry['path'])
                self.assertEqual(len(data), entry['bytes'])
            self.assertEqual([f['path'] for f in manifest['files']][:3], ['README.md', 'pilot/zh-my.jsonl', 'pilot/my-zh.jsonl'])
            held = k01_pack.exposes(self.table)
            kept = [r for r in self.table if r['id'] not in held]
            self.assertGreaterEqual(len(held), 36)
            sizes = Counter(k01_pack.label_of(r) for r in kept if r['direction'] == 'zh-my')
            self.assertEqual({k: v['rows'] for k, v in manifest['pilot']['strata']['zh-my'].items()}, dict(sizes))
            self.assertEqual({k: v['pilot'] for k, v in manifest['pilot']['strata']['zh-my'].items()}, k01_pack.allocate(dict(sizes), 64))
            lines = lambda folder: [json.loads(line) for path in sorted(folder.glob('*.jsonl'))
                                    for line in path.read_text(encoding='utf-8').splitlines()]
            records, pilot = lines(out / 'pool'), lines(out / 'pilot')
            self.assertEqual({r['source_id'] for r in pilot}, {r['source_id'] for r in records if r['pilot']})
            self.assertEqual(len(records), len(kept))
            self.assertEqual(sum(r['pilot'] for r in records), 128)
            self.assertEqual(Counter(r['direction'] for r in records if r['pilot']), {'zh-my': 64, 'my-zh': 64})
            self.assertEqual(summary['leak_check'], {'texts_of_the_target_side_beside_the_sources': [], 'rows_admitted': len(self.table),
                                                     'rows_held_for_exposing_another_rows_target_side': len(held), 'rows_packed': len(kept)})
            self.assertEqual((summary['data']['held_rows'], summary['data']['pack_rows']), (len(held), len(kept)))
            self.assertEqual(summary['data']['review_sha256'], 'a' * 64)
            self.assertEqual(sorted(entry['source_id'] for entry in summary['data']['held']), sorted(held))
            self.assertTrue(all(set(entry) == {'source_id', 'its_source_carries'} for entry in summary['data']['held']))
            blob = ''.join(json.dumps(r, ensure_ascii=False) for r in records) + json.dumps(manifest, ensure_ascii=False)
            for row in self.table:                                             # the target side is in no value and in no source kept
                self.assertNotIn(row['target'], blob)
                self.assertTrue(all(text not in blob for text in row.get('invariants') or []))
                self.assertTrue(all(a['target_span'] not in blob for a in row.get('alignments') or []))
            for record in records:
                self.assertEqual(set(k01_pack.FORBIDDEN) & set(k01_pack.keys(record)), set())
                self.assertEqual(record['context'], 'none')
                self.assertEqual(record['usage']['purpose'], 'teacher_source')
                self.assertEqual(record['row_sha256'], common.sha(common.canonical(next(r for r in self.table if r['id'] == record['source_id']))))
            self.assertIn('T01_ZH_MY', (out / 'README.md').read_text(encoding='utf-8'))
            self.assertIn('%d 行已准入但未入包' % len(held), (out / 'README.md').read_text(encoding='utf-8'))
            with self.assertRaises(FileExistsError):                            # written once per directory
                self.build(tmp)

    def test_the_leak_reading_names_a_reference_an_invariant_or_a_span_that_slipped_in(self):
        table = self.table[:20]
        record = k01_pack.record(table[0], {}, 'a' * 64, 'b' * 64, 'review.json')
        self.assertEqual(k01_pack.leaks([record], table), [])
        self.assertEqual(k01_pack.leaks([dict(record, note=table[1]['target'])], table), [common.sha(table[1]['target'])[:12]])
        self.assertEqual(k01_pack.leaks([dict(record, note=table[0]['invariants'][0])], table),
                         [common.sha(table[0]['invariants'][0])[:12]])
        span = next(r for r in table if r['track'] == 'B6')['alignments'][0]['target_span']
        self.assertEqual(k01_pack.leaks([dict(record, target=span)], table), [common.sha(span)[:12], 'keys:' + record['source_id']])

    def test_a_row_whose_source_carries_another_rows_target_side_is_held_and_one_that_carries_its_own_is_not(self):
        held = k01_pack.exposes(self.table)
        self.assertEqual(held['FT-TEST-0011'], ['target of FT-TEST-0006'])
        self.assertNotIn('FT-TEST-0006', held)                                 # the row the text belongs to is kept
        self.assertTrue(all(reason.split(' of ')[0] in ('target', 'target_span', 'invariant')
                            for reasons in held.values() for reason in reasons))
        row = self.table[0]
        own = dict(row, source=row['source'] + row['invariants'][0][-6:])     # a piece of its own invariant is no text
        self.assertEqual(k01_pack.exposes([own]), {})
        own = dict(row, source=row['source'] + row['invariants'][0])           # its own invariant inside its own source
        self.assertEqual(k01_pack.exposes([own]), {})
        other = dict(row, id='X-TEST-0001', source=row['source'] + row['invariants'][0])
        self.assertEqual(k01_pack.exposes([row, other]), {'X-TEST-0001': ['invariant of ' + row['id']]})
        short = dict(row, source=row['source'] + 'ab')                        # under four characters is no text to hold
        self.assertEqual(k01_pack.exposes([short, dict(row, id='X-TEST-0001', target='ab', invariants=[])]), {})

    def test_the_labels_come_from_the_category_or_the_track_and_never_from_the_target(self):
        domain, phenomena = k01_pack.describe({'track': 'FT', 'category': '购物'})
        self.assertEqual((domain, phenomena), ('shopping', []))
        domain, phenomena = k01_pack.describe({'track': 'FT', 'category': '否定条件'})
        self.assertEqual((domain, phenomena), (None, ['negation and condition']))
        self.assertIn('transliteration', k01_pack.describe({'track': 'B6', 'category': None})[1][0])
        self.assertEqual(k01_pack.label_of({'track': 'B2', 'category': None}), 'B2')


class Generation(unittest.TestCase):
    """The CPU side of the driver: the cap, the plan, what a run resumes from, the candidate file, the lease read."""

    def setUp(self):
        self.table = rows()

    def test_the_cap_reads_the_source_alone(self):
        self.assertEqual(k01c_generate.cap_for(20, 40, 'v1'), 160)              # v1: the floor that cut the zh-my rows
        self.assertEqual(k01c_generate.cap_for(150, 200, 'v1'), 632)
        self.assertEqual(k01c_generate.cap_for(20, 40), 384)                    # v2: sixteen times the source and a margin
        self.assertEqual(k01c_generate.cap_for(150, 200), 640)                  # the protocol's ceiling
        self.assertEqual(k01c_generate.cap_for(300, 200), 640)
        self.assertEqual(k01c_generate.cap_for(150, 1900), 148)                 # the context
        self.assertEqual(k01c_generate.cap_for(150, 2030), 18)                  # no room: the run refuses the row
        self.assertEqual((k01c_generate.cap_for(10, 100), k01c_generate.cap_for(400, 100)), (256, 640))
        self.assertIn('source alone', k01c_generate.CAP_RULE)
        with self.assertRaises(KeyError):
            k01c_generate.cap_for(20, 40, 'v3')

    def test_the_plan_names_the_rows_of_the_pack_as_units_with_the_pins_of_r38(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp) / 'pack'
            admitted, snapshot, environment = admit(self.table)
            d03 = Path(tmp) / 'results'
            (d03 / 'D03').mkdir(parents=True)
            common.write_new(d03 / 'D03' / 'receipt.json', {'snapshot': {'rows.jsonl': {'sha256': 'b' * 64}}})
            real, pins_file = common.RESULTS, k01c_identity.PANEL
            common.RESULTS = d03
            try:
                with admitted, snapshot, environment:
                    k01_pack.build(Path('/none'), pack)
                    out = Path(tmp) / 'generation'
                    value, digest = k01c_generate.plan(pack, out, Path('/none'))
            finally:
                common.RESULTS = real
            self.assertEqual(common.sha256_file(out / 'plan.json'), digest)
            held = k01_pack.exposes(self.table)
            kept = [r for r in self.table if r['id'] not in held]
            self.assertEqual(len(value['units']), len(kept))
            self.assertEqual(value['units'][0], admission.identity([kept[0]], 'teacher_source'))
            self.assertEqual((value['node'], value['original_model'], value['training_admitted']), ('K01C', 'k128-q4_k_m', False))
            self.assertEqual(value['teacher']['model_sha256'], '5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619')
            self.assertEqual((value['pack']['rows'], value['pack']['dir']), (len(kept), str(pack.resolve())))
            self.assertEqual(sorted(value['pilot']), sorted(k01_pack.choose_pilot(kept)))
            self.assertEqual(value['inputs']['rows.jsonl']['sha256'], 'b' * 64)
            records, manifest_sha256 = k01c_generate.pack_rows(pack)
            self.assertEqual((len(records), manifest_sha256), (len(kept), value['pack']['manifest_sha256']))
            (pack / 'pool' / 'pool-part001.jsonl').write_text('{}\n', encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'not the one its manifest hashed'):
                k01c_generate.pack_rows(pack)

    def test_a_run_resumes_from_the_files_that_are_what_they_say(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            good = {'id': 'A', 'plan_sha256': 'p', 'text': 'x', 'text_sha256': common.text_sha('x'), 'status': 'CANDIDATE_ONLY'}
            common.write_new(out / (common.sha('A') + '.json'), good)
            common.write_new(out / (common.sha('B') + '.json'), dict(good, id='B', text='y', text_sha256=common.text_sha('y')))
            self.assertEqual(k01c_generate.existing(out, 'p', ['A', 'B', 'C']), (['A', 'B'], ['C']))
            common.write_new(out / (common.sha('C') + '.json'), dict(good, id='D'))             # the name says C, the file says D
            self.assertEqual(k01c_generate.existing(out, 'p', ['A', 'B']), (['A', 'B'], []))
            with self.assertRaisesRegex(RuntimeError, 'old or damaged candidate'):
                k01c_generate.existing(out, 'p', ['A', 'C'])

    def test_one_row_through_the_protocol_is_one_candidate_file_written_once(self):
        class Fake:
            EOS = 120025

            def __init__(self, finish='eos'):
                self.finish, self.asked = finish, []

            def body(self, ids, cap):
                return {'prompt': ids, 'n_predict': cap}

            def request_once(self, port, request, log, timeout, capture):
                self.asked.append(request)
                Path(capture).mkdir(parents=True)
                return {'verified': {'text': ' 译文。 ', 'finish': self.finish, 'tokens': [7, 8, 9],
                                     'timings': {'prompt_ms': 1.5, 'predicted_ms': 2.5}},
                        'request_sha256': 'r', 'response_sha256': 's', 'server_log_sha256': 'l', 'wall_seconds': 0.25}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'evidence').mkdir()
            class Server:
                port, log, seen = 8080, out / 'server.log', []

                def prompt_ids(self, messages):
                    self.seen.append(messages[0]['content'])
                    return [3, 1, 4, 1, 5], '<r>%s</r>' % messages[0]['content']

                def count(self, text):
                    return 20
            server = Server()
            row = k01c_generate.translate(server, Fake(), 'FT-TEST-0000', 'zh-my', '他三点到。', 'plan-sha', out, out / 'evidence')
            path = out / (common.sha('FT-TEST-0000') + '.json')
            self.assertEqual(common.read_json(path), row)
            self.assertEqual((row['id'], row['plan_sha256'], row['text'], row['text_sha256'], row['finish'], row['tokens'], row['cap']),
                             ('FT-TEST-0000', 'plan-sha', '译文。', common.text_sha('译文。'), 'eos', 3, 384))
            self.assertEqual((row['status'], row['teacher']), ('CANDIDATE_ONLY', 'k128-q4_k_m'))
            self.assertEqual(row['evidence']['prompt_tokens'], 5)
            self.assertEqual(server.seen, [k01c_generate.content('zh-my', '他三点到。')])
            self.assertEqual((row['evidence']['prompt_sha256'], row['evidence']['source_tokens']), (common.sha('<r>%s</r>' % server.seen[0]), 20))
            self.assertTrue((out / 'evidence' / common.sha('FT-TEST-0000')).is_dir())
            with self.assertRaises(FileExistsError):                           # written once
                k01c_generate.translate(server, Fake(), 'FT-TEST-0000', 'zh-my', '他三点到。', 'plan-sha', out, out / 'evidence')
            capped = k01c_generate.translate(server, Fake('length'), 'X', 'my-zh', 'x', 'plan-sha', out, out / 'evidence')
            self.assertEqual(capped['finish'], 'budget')

    def test_the_lease_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease = Path(tmp) / 'lease.json'
            real = k01c_generate.LEASE
            k01c_generate.LEASE = lease
            try:
                self.assertEqual(k01c_generate.lease_ok(), (False, 'the lease state cannot be read'))
                lease.write_text(json.dumps({'batch': 'r39-r1-l02-ce-v3'}), encoding='utf-8')
                self.assertEqual(k01c_generate.lease_ok(), (False, "the lease is held by 'r39-r1-l02-ce-v3'"))
                future = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time() + 3600))
                lease.write_text(json.dumps({'batch': 'r39-r1-k01c-pilot-v1', 'deadline_utc': future}), encoding='utf-8')
                self.assertEqual(k01c_generate.lease_ok(), (True, 'held by r39-r1-k01c-pilot-v1'))
                past = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time() - 60))
                lease.write_text(json.dumps({'batch': 'r39-r1-k01c-pilot-v1', 'deadline_utc': past}), encoding='utf-8')
                self.assertFalse(k01c_generate.lease_ok()[0])
            finally:
                k01c_generate.LEASE = real


class Identity(unittest.TestCase):
    def test_the_pins_are_read_from_the_r38_module(self):
        pins = k01c_identity.pins(k01c_identity.PANEL.read_text(encoding='utf-8'))
        self.assertEqual(pins['model_sha256'], '5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619')
        self.assertTrue(pins['model'].name.endswith('k128-q4_k_m.gguf'), pins['model'])
        self.assertEqual((pins['context'], pins['max_predict']), (2048, 640))
        self.assertEqual(pins['server_command'][pins['server_command'].index('--n-cpu-moe') + 1], '40')
        self.assertEqual(pins['server_command'][-2:], ['--n-predict', '640'])
        self.assertIn('0', pins['server_command'][pins['server_command'].index('--seed') + 1:])
        with self.assertRaises(RuntimeError):
            k01c_identity.pins('MODEL = ROOT / "x.gguf"\n')

    def test_the_gguf_header_is_read_without_the_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tiny.gguf'
            gguf(path)
            head = k01c_identity.gguf_header(path)
            self.assertEqual((head['version'], head['tensors'], head['tokenizer_vocabulary']), (3, 2, 3))
            self.assertEqual(head['metadata']['general.architecture'], 'hunyuan_moe')
            self.assertEqual(head['metadata']['llama.expert_count'], 8)
            self.assertNotIn('tokenizer.ggml.tokens', head['metadata'])
            self.assertEqual(head['tensor_types'], {'F16': 1, 'Q4_K': 1})
            path.write_bytes(b'GGML' + path.read_bytes()[4:])
            with self.assertRaises(RuntimeError):
                k01c_identity.gguf_header(path)


if __name__ == '__main__':
    unittest.main()
