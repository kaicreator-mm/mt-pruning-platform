"""R38-R6.1 A01/A03: development-only diagnosis and matched panels.

The panel reuses the 32 revealed R5/R6 calibration/selection rows and the authored R4
semantic contrasts. Fresh, retention and Final groups are not read. No development row is
relabelled as training data. Raw text and token ids stay on the V100; the preflight contains
counts, categories and hashes only.
"""
import ast
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
for _p in (HERE, HERE.parent / 'r38_r6' / 'f01', HERE.parent / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b01_worker
import eval_rows

PANEL_BATCH = 'r38-r6-1-panel-v%d'
PANEL_STATUS = 'R38_R6_1_DEVELOPMENT_PANEL_PASS'
DIRECTIONS = ('my-zh', 'zh-my')
R4_DRIVERS = (
    'r38r4-k96-expanded-mechanism-20261214-v1/driver.py',
    'r38r4-k96-hardcontrast-20261214-v1/driver.py',
    'r38r4-k96-directiongen-20261214-v1/driver.py',
)
R4_VARIABLES = (('CASES', 'contrast'), ('FRESH', 'direction_generation'))
KNOWLEDGE = {
    'loanword_as_place_name': 'loanwords',
    'loanword_as_direction': 'loanwords',
    'garbled_loanword': 'loanwords',
    'garbled_transliteration_of_loanword': 'loanwords',
    'wrong_body_part': 'anatomical_terms',
    'wrong_body_part_capped': 'anatomical_terms',
    'wrong_anatomical_term': 'anatomical_terms',
    'lexical_mismatch_boss_as_teacher': 'social_roles',
    'lexical_mismatch_engagement_as_contract': 'social_roles',
    'lexical_mismatch_engagement_as_wedding': 'social_roles',
    'wrong_key_noun': 'terminology',
    'wrong_car_part': 'terminology',
}
COMPUTATION = {
    'time': 'time', 'negation': 'negation', 'scope': 'scope', 'unit': 'numerical_reasoning',
    'number': 'numerical_reasoning', 'ordinal': 'ordinal_relationship',
    'subject_object': 'subject_object_relationship', 'sequence': 'ordinal_relationship',
    'quantity': 'numerical_reasoning', 'role': 'subject_object_relationship',
    'condition': 'multi_clause_semantic_composition', 'modality': 'scope',
    'location': 'multi_clause_semantic_composition',
    'long_context': 'long_context_consistency', 'multi_clause': 'multi_clause_semantic_composition',
}
REVIEWED_MECHANISMS = ('K128_correct_K64_wrong', 'K128_and_K64_wrong', 'plain_adapter_recovered',
                       'knowledge_prompt_recovered', 'loop_or_state_recovered', 'unrecovered')


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def locate_span(rendered, source, offsets):
    """The half-open token span of the exact source inside the rendered chat prompt."""
    if not source or rendered.count(source) != 1:
        raise ValueError('the source is not exactly once in the rendered prompt')
    first, last = rendered.index(source), rendered.index(source) + len(source)
    tokens = [index for index, (start, end) in enumerate(offsets)
              if start < last and end > first and end > start]
    if not tokens or tokens != list(range(tokens[0], tokens[-1] + 1)):
        raise ValueError('the source does not map to one contiguous token span')
    return tokens[0], tokens[-1] + 1


def category_for_error(error_type):
    return KNOWLEDGE.get(error_type or '', 'unclassified')


def r4_category(family):
    return COMPUTATION.get(family, 'multi_clause_semantic_composition')


def review_map(review):
    """The authored R5 review keyed by (direction, panel row index within direction)."""
    result = {}
    for direction in DIRECTIONS:
        for index, row in enumerate(review['rows'][direction]):
            result[(direction, index)] = row
    return result


def development_diagnosis(panel, row, reviewed=None):
    """A row's knowledge/computation label and what existing evidence actually establishes."""
    if panel == 'dev-r':
        return {'kind': 'retention', 'category': 'ordinary_translation', 'hypothesis_only': False,
                'evidence': 'revealed_development_row_outside_the_fixed_generation_sixteen'}
    if panel == 'dev-c':
        return {'kind': 'computation_gap', 'category': r4_category(row['semantic_family']),
                'hypothesis_only': True,
                'evidence': 'historical_authored_semantic_contrast_family;_family_label_is_not_a_recovery_claim'}
    error = (reviewed or {}).get('error_type')
    category = category_for_error(error)
    if not error:
        return {'kind': 'knowledge_panel_control', 'category': 'no_reviewed_error', 'hypothesis_only': False,
                'evidence': 'bound_review_correct'}
    base, candidate, teacher = reviewed['class_base'], reviewed['class_b01'], reviewed['class_teacher']
    mechanisms = []
    if teacher == 'correct' and base != 'correct':
        mechanisms.append('K128_correct_K64_wrong')
    if teacher != 'correct' and base != 'correct':
        mechanisms.append('K128_and_K64_wrong')
    if base != 'correct' and candidate == 'correct':
        mechanisms.append('plain_adapter_recovered')
    if base != 'correct' and candidate != 'correct':
        mechanisms.append('unrecovered_by_the_R5_candidate')
    return {'kind': 'knowledge_gap', 'category': category, 'error_type': error,
            'hypothesis_only': category == 'unclassified',
            'evidence': mechanisms or ['reviewed_error_without_a_taxonomy_gap'],
            'loop_or_state_recovery': 'NOT_ESTABLISHED',
            'knowledge_prompt_recovery': 'NOT_ESTABLISHED'}


def parse_r4_cases(source_dir=ROOT):
    """Read only literal FRESH/CASES assignments from the pinned historical drivers.

    No historical driver is executed. Every returned case carries source provenance and hashes.
    """
    cases = []
    for relative in R4_DRIVERS:
        path = source_dir / relative
        tree = ast.parse(path.read_text(encoding='utf-8'))
        assignments = {node.targets[0].id: node.value for node in tree.body
                       if isinstance(node, ast.Assign) and len(node.targets) == 1
                       and isinstance(node.targets[0], ast.Name)}
        for variable, origin in R4_VARIABLES:
            if variable not in assignments:
                continue
            values = ast.literal_eval(assignments[variable])
            if not values:
                continue
            for index, value in enumerate(values):
                alternative = None
                if isinstance(value, dict):
                    direction, family = value['direction'], value.get('family', value.get('semantic_family'))
                    source, reference = value['source'], value['reference']
                    alternative = value.get('alternative')
                elif len(value) == 5:
                    direction, family, source, reference, alternative = value
                else:
                    direction, family, source, reference = value
                if direction not in DIRECTIONS or not source or not reference:
                    raise ValueError('malformed R4 case: %s %s %d' % (relative, variable, index))
                cases.append({'direction': direction, 'semantic_family': family,
                              'source': source, 'reference': reference,
                              'contrast_alternative_sha256': sha_text(alternative) if alternative else None,
                              'provenance': {'driver': relative, 'variable': variable, 'index': index,
                                             'origin': origin,
                                             'driver_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}})
    return cases


def deduplicate(cases):
    """Deduplicate repeated R4 cases by direction and exact texts; retain every provenance."""
    unique = {}
    for case in cases:
        key = case['direction'], sha_text(case['source']), sha_text(case['reference'])
        if key in unique:
            unique[key]['provenance'].append(case['provenance'])
        else:
            unique[key] = dict(case, provenance=[case['provenance']])
    return sorted(unique.values(), key=lambda row: (DIRECTIONS.index(row['direction']),
                                                    row['semantic_family'], sha_text(row['source'])))


def screening_rows(rows, limit=16):
    """All DEV-K rows plus a deterministic family-round-robin subset of DEV-C."""
    knowledge = [row for row in rows if row['panel'] == 'dev-k']
    contrasts = [row for row in rows if row['panel'] == 'dev-c']
    selected = []
    for direction in DIRECTIONS:
        families = sorted({row['semantic_family'] for row in contrasts if row['direction'] == direction})
        buckets = {family: sorted((row for row in contrasts
                                   if row['direction'] == direction and row['semantic_family'] == family),
                                  key=lambda row: row['source_sha256']) for family in families}
        for index in range(max((len(bucket) for bucket in buckets.values()), default=0)):
            for family in families:
                if index < len(buckets[family]):
                    selected.append(buckets[family][index])
    # Per-direction quotas first; an actually smaller direction is not padded by dropping its rows.
    chosen, used = [], set()
    for direction in DIRECTIONS:
        for row in [r for r in selected if r['direction'] == direction][:limit // 2]:
            chosen.append(row)
            used.add(row['group'])
    for row in selected:
        if len(chosen) >= limit:
            break
        if row['group'] not in used:
            chosen.append(row)
            used.add(row['group'])
    screen = {row['group'] for row in knowledge + chosen}
    return [dict(row, screen=row['group'] in screen) for row in rows]


def summarize(rows):
    groups = {}
    for panel in ('dev-k', 'dev-c', 'dev-r'):
        for direction in DIRECTIONS:
            subset = [row for row in rows if row['panel'] == panel and row['direction'] == direction]
            groups['%s:%s' % (panel, direction)] = {
                'rows': len(subset), 'screen': sum(row['screen'] for row in subset),
                'families': dict(sorted(Counter(row.get('semantic_family', 'reviewed') for row in subset).items()))}
    return {'rows': len(rows), 'groups': groups,
            'screen_rows': sum(row['screen'] for row in rows),
            'source_unique': len({row['source_sha256'] for row in rows}),
            'training_rows': 0, 'evaluation_roles_read': ['calibration', 'selection', 'historical_R4_development'],
            'not_read': ['fresh', 'retention', 'native200', 'FINAL_NEW', 'ISSUE_13']}


def validate(rows):
    if not rows or any(row['panel'] not in ('dev-k', 'dev-c', 'dev-r') for row in rows):
        raise ValueError('development panel roles')
    if len({row['group'] for row in rows}) != len(rows):
        raise ValueError('a group is present twice')
    for row in rows:
        if row['direction'] not in DIRECTIONS or not row['ids'] or row['start'] != len(row['ids']):
            raise ValueError('row geometry')
        first, last = row['source_span']
        if not 0 <= first < last < row['start']:
            raise ValueError('source span outside prompt')
        if row['token_record_sha256'] != hashlib.sha256(canon(row['ids'])).hexdigest():
            raise ValueError('row identity')
        if row.get('train_allowed', False):
            raise ValueError('a development row became trainable')
    counts = Counter(row['panel'] for row in rows)
    if counts['dev-k'] != 16 or counts['dev-r'] != 16 or not counts['dev-c']:
        raise ValueError('not the expected development panels')
    return summarize(rows)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('panel',))
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--version', type=int, default=1)
    parser.add_argument('--r5-review', default='/home/cc/mt-ops/judgments-s128.json')
    args = parser.parse_args()
    # The actual tokenizer/prompt binding is imported only for the V100 panel job.
    import transformers
    panel, r5_preflight = b01_worker.load_panel()
    contract_path = SOURCE / eval_rows.CONTRACT[0]
    if b01_worker.sha256_file(contract_path) != eval_rows.CONTRACT[1]:
        raise RuntimeError('research contract drift')
    contract = json.loads(contract_path.read_bytes())
    entries = {row['group']: row for row in contract['rows']}
    lines = eval_rows.csv_lines(eval_worker_pinned(eval_rows.CSV))
    projection = json.loads((ROOT / eval_rows.PROJECTION).read_bytes())
    tokenizer_path = Path(r5_preflight['evidence']['tokenizer_host_path'])
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True,
                                                           trust_remote_code=False)
    sys.path.insert(0, str(Path.home() / 'mt-pruning-platform'))
    from mtpruning.corpus import build_prompt

    def prompt_row(direction, source, reference):
        first, second = direction.split('-')
        prompt, _ = build_prompt(first, second, source)
        messages = [{'role': 'user', 'content': prompt}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded['input_ids']
        direct = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
                                               return_tensors='pt')['input_ids'][0].tolist()
        if ids != direct:
            raise RuntimeError('offset and direct chat tokenization differ')
        span = locate_span(rendered, source, encoded['offset_mapping'])
        reference_ids = tokenizer.encode(reference, add_special_tokens=False) + [b01_worker.EOS]
        return {'ids': ids, 'response_ids': reference_ids, 'start': len(ids), 'source_span': span,
                'source': source, 'reference': reference, 'reference_tokens': len(reference_ids),
                'generation_cap': min(192, max(64, len(reference_ids) + 48)),
                'token_record_sha256': hashlib.sha256(canon(ids)).hexdigest(),
                'source_sha256': sha_text(source), 'reference_sha256': sha_text(reference),
                'prompt_token_sha256': hashlib.sha256(canon(ids)).hexdigest()}

    review = review_map(json.loads(Path(args.r5_review).read_bytes()))
    rows = []
    generation = panel['rows']['generation']
    generation_groups = {row['group'] for row in generation}
    for role, source_rows in (('dev-k', generation),
                              ('dev-r', [row for row in panel['rows']['probe']
                                         if row['group'] not in generation_groups])):
        for row in source_rows:
            entry = entries[row['group']]
            source, reference = eval_rows.texts(entry, lines, projection)
            if reference != row['reference']:
                raise RuntimeError('R5 reference mismatch')
            built = prompt_row(row['direction'], source, reference)
            prompt_ids = row['ids'][:row['start']]
            if built['ids'] != prompt_ids:
                raise RuntimeError('R5 prompt mismatch')
            index = len([r for r in rows if r['panel'] == role and r['direction'] == row['direction']])
            # DEV-R has its own ordering; the authored review follows the fixed 16 generation rows.
            reviewed = review.get((row['direction'], index)) if role == 'dev-k' else None
            rows.append(dict(built, panel=role, group=row['group'], direction=row['direction'],
                             semantic_family='reviewed', role=entry['role'],
                             diagnosis=development_diagnosis(role, row, reviewed),
                             train_allowed=False, screen=role == 'dev-k'))
    for case in deduplicate(parse_r4_cases()):
        built = prompt_row(case['direction'], case['source'], case['reference'])
        group = ('R4CONTRAST:' + case['direction'] + ':' + built['source_sha256'][:16]
                 + ':' + built['reference_sha256'][:8])
        rows.append(dict(built, panel='dev-c', group=group, direction=case['direction'],
                         semantic_family=case['semantic_family'], role='historical_R4_development',
                         provenance=case['provenance'],
                         diagnosis=development_diagnosis('dev-c', case), train_allowed=False, screen=False))
    fit_sources = {row['source_sha256'] for row in contract['rows'] if row['role'] == 'fit'}
    overlap = sorted({row['source_sha256'] for row in rows} & fit_sources)
    if overlap:
        raise RuntimeError('a development source is also an admitted training source')
    rows = screening_rows(rows)
    summary = validate(rows)
    summary['source_overlap_with_ALT110'] = 0
    out = ROOT / (PANEL_BATCH % args.version)
    out.mkdir(mode=0o700, exist_ok=False)
    b01_worker.write_new(out / 'panel.json', {'rows': rows, 'r61': {
        'scope': 'DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY',
        'r5_panel_sha256': r5_preflight['panel_sha256'],
        'contract_sha256': eval_rows.CONTRACT[1],
        'r4_drivers': list(R4_DRIVERS), 'summary': summary}})
    preflight = {'status': PANEL_STATUS, 'source_commit': args.source_commit,
                 'panel_sha256': b01_worker.sha256_file(out / 'panel.json'),
                 'source_hashes': {name: b01_worker.sha256_file(HERE / name)
                                   for name in ('dev_panel.py', 'memory_policy.py')},
                 'summary': summary, 'optimizer_updates': 0, 'generation_requests': 0,
                 'promotion_eligible': False}
    b01_worker.write_new(out / 'preflight.json', preflight)
    print(json.dumps(preflight, sort_keys=True))


def eval_worker_pinned(entry):
    path = ROOT / entry[0]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry[1]:
        raise RuntimeError('pin drift: ' + entry[0])
    return raw


if __name__ == '__main__':
    main()
