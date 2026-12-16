"""R38-R6.1 N03 prompt-side source-term hint control.

The table is the N03 occurrence-qualified ALT grapheme memory, not an admitted POI dictionary
and never an evaluation reference. The recovered start and cached decoder are unchanged.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'r38_r6' / 'f01', HERE.parent / 'r38_r6' / 'b01',
           HERE.parent / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b01_worker
import dev_panel
import eval_worker
import grapheme_memory
import l02_worker
import memory_runtime
import memory_worker
import stage2_worker


def load_n03_lexicon(version):
    """The frozen N03 occurrence-qualified table, bound to its result and raw hash."""
    source = ROOT / (grapheme_memory.BATCH % version)
    result = json.loads((source / 'result.json').read_bytes())
    if result['status'] != 'N03_LEXICAL_CANDIDATE_FOR_BOUNDED_GENERATION' or not result['eligible_for_generation']:
        raise RuntimeError('N03 has no generation-eligible lexical memory')
    raw_path = source / 'lexicon-v100-only.json'
    if l02_worker.sha256_file(raw_path) != result['raw_sha256']:
        raise RuntimeError('N03 lexical table drift')
    raw = json.loads(raw_path.read_bytes())
    tables = {direction: {} for direction in dev_panel.DIRECTIONS}
    for entry in raw['entries']:
        tables[entry['translation_direction']][tuple(entry['source_pattern'])] = entry
    return tables, {'batch': source.name, 'raw_sha256': result['raw_sha256'],
                    'entries': len(raw['entries'])}


def n03_prompt_rows(rows, tables):
    """Original and hint prompts with one shared base identity and actual request hashes."""
    import transformers
    _, preflight = b01_worker.load_panel()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        preflight['evidence']['tokenizer_host_path'], local_files_only=True, trust_remote_code=False)
    sys.path.insert(0, str(Path.home() / 'mt-pruning-platform'))
    from mtpruning.corpus import build_prompt

    def ids_for(user):
        return tokenizer.apply_chat_template([{'role': 'user', 'content': user}], add_generation_prompt=True,
                                             return_dict=True, return_tensors='pt')['input_ids'][0].tolist()

    original, hinted, decisions = [], [], {'N0': {}, 'N1': {}}
    for row in rows:
        first, second = row['direction'].split('-')
        user, _ = build_prompt(first, second, row['source'])
        base_ids = ids_for(user)
        if base_ids != row['ids']:
            raise RuntimeError('the reconstructed N03 base prompt differs from the panel')
        matches = [] if row['direction'] != 'zh-my' else grapheme_memory.select_matches(
            grapheme_memory.units(row['source']), tables[row['direction']])
        block, count, omitted = grapheme_memory.hint_block(matches)
        hint_ids = base_ids if not count else ids_for(
            user + '\n\n<retrieval_data>\n' + block + '\n</retrieval_data>')
        key = row['token_record_sha256']
        original.append(dict(row, ids=base_ids, start=len(base_ids)))
        hinted.append(dict(row, ids=hint_ids, start=len(hint_ids)))
        decisions['N0'][key] = {
            'enabled': False, 'reason': 'no_hint_control',
            'prompt_sha256': hashlib.sha256(json.dumps(base_ids, separators=(',', ':')).encode()).hexdigest(),
            'prompt_tokens': len(base_ids)}
        decisions['N1'][key] = {
            'enabled': count > 0,
            'reason': 'lexical_hints' if count else ('direction_gate_my_zh_research_off'
                       if row['direction'] == 'my-zh' else 'no_qualified_source_match'),
            'hint_count': count, 'omitted': omitted,
            'prompt_sha256': hashlib.sha256(json.dumps(hint_ids, separators=(',', ':')).encode()).hexdigest(),
            'prompt_tokens': len(hint_ids), 'source_span': row['source_span']}
    return original, hinted, decisions


def worker_n03_generate(args, out):
    """GPU: the recovered start with and without ALT-derived source-term hints."""
    import torch
    import b01_driver
    panel, panel_report = memory_worker.load_panel(args.panel_version)
    state, start = eval_worker.load_checkpoint(args.start_batch, args.start_step)
    recovered = eval_worker.loaded_adapter(state)
    model = stage2_worker.build_model(args.grouped)
    score = b01_worker.score_factory(b01_worker.load_tokenizer(b01_worker.load_panel()[1]))
    check_pass = memory_worker.validated_off_check(
        args.check_version, panel_report['panel_sha256'], start['sha256'])

    def check():
        stage2_worker.guard(args.batch)()

    rows = [row for row in panel['rows'] if row['screen']]
    tables, lexicon = load_n03_lexicon(args.n03_version)
    original, hinted, all_decisions = n03_prompt_rows(rows, tables)
    summary = {}
    for arm_name, generation_rows in zip(memory_worker.N03_ARMS, (original, hinted)):
        decoder = memory_runtime.decoder_factory(model['model'], b01_worker.LAYERS, None)
        started = time.monotonic()
        records = b01_driver.generate_panel(
            generation_rows, recovered, model['hidden'], model['logits'], score, check=check,
            frozen_identity=model['frozen_identity'], eos=b01_worker.EOS, device='cuda',
            target=out / arm_name, name=arm_name, cache=decoder)
        summary[arm_name] = dict(
            memory_worker.summarize_generation(records), seconds=time.monotonic() - started,
            arm_meaning='recovered_without_hints' if arm_name == 'N0'
            else 'recovered_with_ALT_grapheme_source_hints',
            enabled_rows=sum(d['enabled'] for d in all_decisions[arm_name].values()))
    memory_worker.write_new(out / 'decisions.json', {'experiment': 'n03', 'arms': all_decisions})
    receipt = {
        'batch': args.batch, 'phase': 'generate', 'experiment': 'n03',
        'source_commit': args.source_commit, 'model_sha256': l02_worker.MODEL_SHA256,
        'panel_sha256': panel_report['panel_sha256'], 'start_checkpoint': start,
        'ngram_sha256': None, 'memory_index_sha256': None, 'lexicon': lexicon,
        'runtime_check': check_pass, 'rows': len(rows), 'arms': summary,
        'decisions_sha256': l02_worker.sha256_file(out / 'decisions.json'),
        'decoder': 'kv_cache', 'kv_generate_sha256': l02_worker.sha256_file(memory_worker.R5 / 'kv_generate.py'),
        'grouped_experts': args.grouped, 'scope': memory_worker.SCOPE,
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False}
    memory_worker.write_new(out / 'worker_receipt.json', receipt)
    return receipt
