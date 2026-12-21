"""K01A: the same-source teacher source pack R39_TEACHER_SOURCE_PACK. CPU, torch-free.

  python -I -B scripts/r39_specialization/k01_teacher/k01_pack.py --data-root DIR --out DIR [--k128-identity FILE] [--receipt]

Every record of the pack is one admitted fit row of the teacher_source track (the review admission.py binds):
the source text, the direction, the family it belongs to and the label a comparison is read by, and nothing
of the target side. The reference, the invariants a reader wrote from it and the alignment spans stay out, as
does every teacher or student translation: those are read where the translations are verified, never by a
teacher. The pilot (64 a direction for the teacher comparison) is drawn by a rule fixed here before any teacher
saw a row: proportional to the strata of direction and label, largest remainder first, ties and the order inside
a stratum by a seeded hash. The pool is every admitted row. The pack is written once per directory; the receipt
once per node run (a rerun writes another name and leaves the first as it is).
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
REPO = NODES.parents[1]
for _p in (NODES, NODES / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import p01_budget  # noqa: E402
import admission  # noqa: E402

NODE = 'K01A'
CODE = ['k01_teacher/k01_pack.py']
PACK = 'R39_TEACHER_SOURCE_PACK'
VERSION = 'v1'
PILOT = 64                                   # rows a direction of the pilot holds
SEED = 'R39-K01A-PILOT-V1'                    # the pilot is a function of the admitted rows and this string
SHARD = 128                                  # rows a file of the pool holds at most
TOPICS = {'日常': 'daily life', '购物': 'shopping', '交通': 'transport', '办公': 'office', '技术': 'technology'}
PHENOMENA = {'时间数量': 'time and quantity', '实体称谓': 'entity and appellation', '否定条件': 'negation and condition',
             '词义歧义': 'lexical ambiguity', '跨句指代': 'cross-sentence reference',
             'B2': 'supplement FT: register, reference, negation and quantity, long sentences',
             'B6': 'entity context and the transliteration of names'}
# What no file of the pack holds: the target side of a row, what a reader or an alignment derived from it, and
# every translation that is not the one the teacher is asked to produce.
FORBIDDEN = ('target', 'invariants', 'alignments', 'target_span', 'reference', 'translation', 'candidate', 'output')
FIELDS = {
    'source_id': 'the id of the D03 row (the id the review lists): every translation is bound by it',
    'family_id': 'the family of the row; rows of a family are never split by a delivery',
    'group_id': 'the group of the row inside its family',
    'direction': 'zh-my: the source is Chinese and the translation is Burmese; my-zh: Burmese into Chinese',
    'source': 'the only text to translate, as the data holds it',
    'source_sha256': 'sha256 of the source text as UTF-8: copied into every delivery of the row',
    'context': 'none: the row is translated alone, with no context before or after and none invented',
    'track': 'FT, B2 or B6: the corpus the row comes from',
    'origin': 'the node of this round that admitted the row into the snapshot',
    'domain': 'the topic of an FT row, or null',
    'phenomena': 'what the row was collected to exercise, or an empty list',
    'label': 'the stratum the pilot was drawn by',
    'pilot': 'true for the 64 rows a direction of the teacher comparison pilot',
    'usage': 'the purpose the row is admitted for (teacher_source, fit only) and the review and the snapshot it is bound to',
    'row_sha256': 'sha256 of the canonical D03 row: the row, with its target side, is identified without being given',
}
RULE = ('per direction, the admitted rows by label (the category of an FT row, the track otherwise): seats in '
        'proportion to the size of the stratum, the whole part first, the rest to the largest remainders, a tie '
        'to the lower sha256("%s|stratum|<label>"); inside a stratum the first rows by sha256("%s|<source_id>")' % (SEED, SEED))
README = '''# R39_TEACHER_SOURCE_PACK %(version)s

同源教师原文包。每一行是一个已准入的 fit 原文（teacher_source 用途，双读者语义核验通过），供教师模型翻译。
**只有原文，没有别的**：包里没有参考译文、没有其他教师的译文、没有学生模型输出、没有参考侧的语义要点或对齐片段。

- `manifest.json`：分片路径、行数、每个文件的 SHA-256、准入依据（D03 快照散列、核验清单散列）、pilot 抽样规则。本包身份 = manifest.json 的 SHA-256。
- `pilot/zh-my.jsonl`、`pilot/my-zh.jsonl`：教师比较 pilot，每向 %(pilot)d 行（`pilot: true`）。**请先交付这两份。**
- `pool/pool-partNNN.jsonl`：完整已准入池（%(pool)d 行，含 pilot 行）。pilot 之后按分片顺序继续。

## 教师要做的

对每条记录的 `source` 按 `direction` 给出一个译文：zh-my 译成缅语（Unicode 缅文，不用 Zawgyi），my-zh 译成简体中文。
- 只给译文本身：不加解释、注释、引号包装、原文回显或备选；保持句末标点与原文一致。
- 保留数字、单位、否定与条件、人称与主客体关系；专名转写前后一致；不补写原文没有的内容，不臆造上下文。
- 独立翻译：不要查找或使用任何参考译文、其他教师的输出、学生模型输出、历史冻结教师数据；不要读取 holdout、dev192 或任何评价集。

## 交付格式

写入你的交付目录 `R39/Wave03_Gemini_Teacher/`：`T01_ZH_MY/T01-partNNN.jsonl`（zh-my）、`T02_MY_ZH/T02-partNNN.jsonl`（my-zh）。
每条输入一行输出，字段：

```
{"source_id": "<原样>", "family_id": "<原样>", "direction": "<原样>", "source_sha256": "<原样>",
 "translation": "<译文>", "teacher": {"provider": "Gemini", "model": "<实际模型名与版本>"},
 "batch_id": "<批次号>", "self_check": {"numbers": true, "negation": true, "complete": true, "uncertain": false, "note": ""},
 "admission_status": "PENDING"}
```

- 每个分片在 `manifest.json` 里登记路径、记录数、方向数、字节数与真实 SHA-256，并写 `source_pack_sha256`（本包 manifest 的散列）与 `same_source_pack_used: true`。
- 不确定或无法确定的行照样交付，`uncertain: true` 并在 `note` 说明；不要静默丢弃。已发布的分片不覆盖，新批次递增编号。
- 自检不等于训练准入：每条译文由本仓库的两名读者对照原文与参考译文核验后才进入训练集。
'''


def label_of(row):
    """The stratum of a row: the category an FT row carries (a topic or a phenomenon), the track otherwise."""
    return (row.get('category') or 'unlabelled') if row['track'] == 'FT' else row['track']


def describe(row):
    """domain and phenomena of a record, read from the label and the track only, never from the target side."""
    label = label_of(row)
    if label in TOPICS:
        return TOPICS[label], []
    if label in PHENOMENA:
        return None, [PHENOMENA[label]]
    return None, []


def seeded(*parts):
    return common.sha('|'.join((SEED,) + parts))


def allocate(sizes, seats):
    """Seats per stratum in proportion to the sizes: the whole part of each quota first, the rest to the largest
    remainders, a tie to the lower seeded hash of the stratum. Never more than the stratum holds."""
    total = sum(sizes.values())
    if not 0 <= seats <= total:
        raise ValueError('%d seats for %d rows' % (seats, total))
    quota = {k: seats * n / total for k, n in sizes.items()}
    got = {k: int(q) for k, q in quota.items()}
    for k in sorted(sizes, key=lambda k: (-(quota[k] - got[k]), seeded('stratum', k)))[:seats - sum(got.values())]:
        got[k] += 1
    if sum(got.values()) != seats or any(got[k] > sizes[k] for k in sizes):
        raise RuntimeError('the allocation does not hold')
    return got


def choose_pilot(rows, seats=PILOT):
    """source id -> stratum, for the rows of the pilot: `seats` a direction by the registered rule."""
    picked = {}
    for direction in common.DIRECTIONS:
        strata = defaultdict(list)
        for row in rows:
            if row['direction'] == direction:
                strata[label_of(row)].append(row)
        if sum(len(v) for v in strata.values()) < seats:
            raise RuntimeError('%s admits fewer than %d rows' % (direction, seats))
        for label, number in allocate({k: len(v) for k, v in strata.items()}, seats).items():
            for row in sorted(strata[label], key=lambda r: seeded(r['id']))[:number]:
                picked[row['id']] = label
    return picked


def record(row, pilot, pin, digest, review):
    domain, phenomena = describe(row)
    return {
        'source_id': row['id'], 'family_id': row['family'], 'group_id': row['group'], 'direction': row['direction'],
        'source': row['source'], 'source_sha256': common.sha(row['source']), 'context': 'none',
        'track': row['track'], 'origin': row.get('origin'), 'domain': domain, 'phenomena': phenomena,
        'label': label_of(row), 'pilot': row['id'] in pilot,
        'usage': {'purpose': 'teacher_source', 'role': row['role'], 'split': 'fit',
                  'admission': {'snapshot_sha256': digest, 'review_sha256': pin, 'review_file': review}},
        'row_sha256': common.sha(common.canonical(row)),
    }


def leaks(records, rows):
    """The digests of what the pack must not hold and does: the text of a reference, of an invariant or of an
    alignment target span, inside any value of any record. A text that is itself the source of a row of the pack
    (the two directions of one pair) is no secret: it is what a teacher is asked to translate."""
    blob = common.canonical(records).decode('utf-8')
    sources = {row['source'] for row in rows}
    secrets = [row['target'] for row in rows] + [s for row in rows for s in row.get('invariants') or []] + \
              [a['target_span'] for row in rows for a in row.get('alignments') or [] if a.get('target_span')]
    found = []
    for text in secrets:
        if len(text) >= 4 and text not in sources and json.dumps(text, ensure_ascii=False)[1:-1] in blob:
            found.append(common.sha(text)[:12])
    for item in records:                                    # the keys themselves: nothing of the target side is named
        if set(FORBIDDEN) & set(keys(item)):
            found.append('keys:' + item['source_id'])
    return sorted(set(found))


def keys(value):
    for key, item in (value.items() if isinstance(value, dict) else []):
        yield key
        yield from keys(item)


def write_rows(out, path, records):
    """One file of the pack, written once: its path inside the pack, its rows, its hash."""
    data = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in records).encode('utf-8')
    return {'path': path.relative_to(out).as_posix(), 'rows': len(records), 'sha256': common.write_new(path, data),
            'bytes': len(data),
            'directions': dict(Counter(r['direction'] for r in records)),
            'pilot': sum(r['pilot'] for r in records)}


def build(data_root, out, identity=None):
    rows, pin = admission.admitted(data_root, 'teacher_source')
    _, digest = admission.snapshot(data_root)
    review = Path(os.getenv('R39_TEACHER_SOURCE_REVIEW') or '').name
    pilot = choose_pilot(rows)
    records = [record(row, pilot, pin, digest, review) for row in rows]
    found = leaks(records, rows)
    if found:
        raise RuntimeError('the pack would hold %d texts of the target side' % len(found))
    if len({r['source_id'] for r in records}) != len(records):
        raise RuntimeError('a source id is not unique')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    files = []
    for direction in common.DIRECTIONS:
        lines = [r for r in records if r['direction'] == direction and r['pilot']]
        files.append(write_rows(out, out / 'pilot' / ('%s.jsonl' % direction), lines))
    order = {d: i for i, d in enumerate(common.DIRECTIONS)}
    pool = sorted(records, key=lambda r: (order[r['direction']], not r['pilot'], seeded(r['source_id'])))
    for number, start in enumerate(range(0, len(pool), SHARD), 1):
        files.append(write_rows(out, out / 'pool' / ('pool-part%03d.jsonl' % number), pool[start:start + SHARD]))
    readme = (README % {'version': VERSION, 'pilot': PILOT, 'pool': len(records)}).encode('utf-8')
    files.insert(0, {'path': 'README.md', 'sha256': common.write_new(out / 'README.md', readme), 'bytes': len(readme)})
    strata = {}
    for direction in common.DIRECTIONS:
        sizes = Counter(label_of(r) for r in rows if r['direction'] == direction)
        strata[direction] = {label: {'rows': sizes[label], 'pilot': n} for label, n in
                             sorted(allocate(dict(sizes), PILOT).items(), key=lambda kv: seeded('stratum', kv[0]))}
    reverse = sum(1 for r in rows if any(r['direction'] != o['direction'] and r['source'] == o['target'] for o in rows))
    manifest = {
        'pack': PACK, 'version': VERSION, 'created_at': common.now(), 'node': NODE, 'issue': 'kaicreator-mm/mt-pruning-platform#152',
        'meaning': 'sources only: what a teacher translates, and nothing of the target side',
        'data': {'snapshot_sha256': digest, 'review_sha256': pin, 'review_file': review, 'admitted_rows': len(rows),
                 'by_direction': dict(Counter(r['direction'] for r in rows)), 'by_track': dict(Counter(r['track'] for r in rows)),
                 'by_label': dict(Counter(label_of(r) for r in rows)),
                 'pairs_whose_source_is_another_rows_target': reverse},
        'pilot': {'rows_a_direction': PILOT, 'seed': SEED, 'rule': RULE, 'strata': strata},
        'files': files, 'record': FIELDS, 'holds_none_of': list(FORBIDDEN),
        'delivery': {'root': 'R39/Wave03_Gemini_Teacher/', 'zh-my': 'T01_ZH_MY/T01-partNNN.jsonl', 'my-zh': 'T02_MY_ZH/T02-partNNN.jsonl',
                     'binds': ['source_id', 'family_id', 'direction', 'source_sha256'],
                     'order': 'the two pilot files first, then the pool shards in their order; a family is never split by a delivery',
                     'uncertain_rows': 'delivered with uncertain true and a note, never dropped',
                     'admission': 'PENDING until two readers of this repository verified the translation; a self-check is no admission'},
    }
    manifest_sha256 = common.write_new(out / 'manifest.json', manifest)
    return {
        'status': 'PASS', 'pack': PACK, 'version': VERSION, 'manifest_sha256': manifest_sha256,
        'data': manifest['data'], 'pilot': {'rows_a_direction': PILOT, 'rows': sum(r['pilot'] for r in records), 'seed': SEED, 'rule': RULE,
                                            'strata': strata},
        'pool_rows': len(records), 'files': files, 'record_fields': sorted(FIELDS),
        'holds_none_of': list(FORBIDDEN), 'leak_check': {'texts_of_the_target_side_found': found, 'rows_checked': len(rows)},
        'k128': identity or None, 'teacher30b_ready': bool(identity and identity.get('verified') is True),
    }


def receipt(summary):
    node = common.node(NODE)
    value = {**summary, 'node': NODE, 'title': node['title'], 'work': node['work'], 'acceptance': node['acceptance'],
             'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
             'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(), 'run': True,
             'not_a_teacher_result': True,
             'scope': 'R39_DENSE_R1_K01A_SOURCE_PACK_NOT_A_TEACHER_RESULT_NOT_AN_ADMISSION_OF_ANY_TRANSLATION'}
    return value, common.write_receipt(NODE, value, 'pack')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=admission.ROOT)
    parser.add_argument('--out', type=Path, required=True, help='a new directory: the pack is written once')
    parser.add_argument('--k128-identity', type=Path, help='the identity file k01c_identity.py wrote')
    parser.add_argument('--receipt', action='store_true')
    args = parser.parse_args()
    identity = common.read_json(args.k128_identity) if args.k128_identity else None
    summary = build(args.data_root, args.out, identity)
    written = receipt(summary) if args.receipt else (None, None)
    print(json.dumps({'node': NODE, 'status': summary['status'], 'manifest_sha256': summary['manifest_sha256'],
                      'pilot_rows': summary['pilot']['rows'], 'pool_rows': summary['pool_rows'],
                      'teacher30b_ready': summary['teacher30b_ready'], 'leaks': summary['leak_check'],
                      'files': [(f['path'], f['rows']) for f in summary['files']],
                      'receipt_sha256': written[1]}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
