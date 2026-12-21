"""K02: the plan of the distillation and its control, fixed before any training. CPU; the tokenizer step needs
transformers (the venv of the V100).

  python -I -B scripts/r39_specialization/k02_distill/k02_plan.py --set FILE [--set FILE ..] --name NAME
                                                  [--epochs N] [--recipe KEY=VALUE ..] [--after TEXT]

Writes results/K02/plan-<name>.json once: the teacher sets and their hashes under the K01 receipt that admitted
them, the rows of each arm by direction, the tokens, every number of the recipe, the steps, the rule of the node
and the gate of F01 word for word. Nothing here lowers or raises the gate.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', NODES / 'k01_teacher', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_plan  # noqa: E402
import f01_train  # noqa: E402
import k02_common  # noqa: E402
import k02_rows  # noqa: E402
import p01_budget  # noqa: E402

NODE = k02_common.NODE
READINGS = {
    'severe_errors': 'the major class of each answer on its own, by arm and direction, with the rows that turned '
                     'major against the base: read before the score of a direction',
    'naturalness': 'the Burmese fluency of each zh-my answer, natural, awkward or broken, read by the reader of the classes',
    'fact_fidelity': 'the rows whose class changed against the base, by direction: the repaired and the broken, named '
                     'by row hash in the marks file',
}


def vocabulary(model):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(p01_budget.HF[model], local_files_only=True)
    return {'length': len(tokenizer), 'eos_token_id': tokenizer.eos_token_id, 'class': type(tokenizer).__name__}


def build(sets, name, data_root=k02_rows.DATA_ROOT, changes=None, after=None):
    """The plan over the bound teacher sets, under the K01 receipt recorded last; a replaced number of the recipe
    needs its reason in `after`."""
    k01, k01_path, k01_digest = common.current_receipt('K01')
    if not k01 or k01['status'] != 'PASS' or not k01.get('training_admitted'):
        raise RuntimeError('K01 has not passed: no teacher set is admitted for training')
    arms, _, facts = k02_rows.build(sets, data_root)
    base = common.read_json(common.RESULTS / 'P01' / (k02_common.ARM + '.worker_receipt.json'))
    identity = common.read_json(common.RESULTS / 'P01' / 'identity.json')['models'][k02_common.TEACHER]
    recipe = dict(k02_common.RECIPE)
    # the rule of F01: only a number of the recipe, and a replaced number needs its reason
    recipe.update({k: f01_plan.number(v) for k, v in f01_plan.changes(['%s=%s' % item for item in sorted((changes or {}).items())], after).items()})
    size = recipe['rows_per_direction_per_step']
    per_epoch = min(facts['rows']['distill'].values()) // size
    total = per_epoch * recipe['epochs']
    first, second = k02_common.steps_of(arms['distill'], arms['reference'], recipe)
    if total < 1 or len(first) != total or [[r['id'] for r in s] for s in first] != [[r['id'] for r in s] for s in second]:
        raise RuntimeError('the steps of the two arms are not the same rows in the same order')
    tokenizers = {model: vocabulary(model) for model in (k02_common.TEACHER, k02_common.MODEL)}
    value = {
        'node': NODE, 'part': 'distillation_plan', 'status': 'REGISTERED_BEFORE_TRAINING', 'name': name,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(k02_common.CODE), 'host': common.host_facts(),
        'model': k02_common.MODEL, 'runtime_arm': k02_common.ARM,
        'base': {'arm': k02_common.ARM, 'meaning': 'Hy-MT3-1.8B HF weights in float16, the baseline of P01',
                 'hf_directory': p01_budget.HF[k02_common.MODEL],
                 'baseline_records': base['records']['location'] + '/records.json',
                 'baseline_records_sha256': base['records']['sha256'], 'baseline_budget_sha256': base['budget']['sha256']},
        'teacher': {'model': 'Hy-MT3-7B', 'runtime_arm': 'hf7-nf4', 'revision': identity['revision'],
                    'weights': {filename: info['sha256'] for filename, info in identity['weights'].items()},
                    'k01_receipt': {'file': k01_path.name, 'sha256': k01_digest},
                    'sets': facts['sets'],
                    'per_direction': {d: {k: v for k, v in k01['per_direction'][d].items()
                                          if k in ('candidates', 'accepted', 'acceptance_rate', 'standing')} for d in common.DIRECTIONS},
                    'meaning': 'sequence distillation: the student is trained on the sequences the teacher generated for '
                               'the source sentences and the readers accepted; hard targets, the cross-entropy of the '
                               'translation and the end token; no token-level KL across the two models',
                    'tokenizers': tokenizers,
                    'same_vocabulary': tokenizers[k02_common.TEACHER]['length'] == tokenizers[k02_common.MODEL]['length']
                    and tokenizers[k02_common.TEACHER]['eos_token_id'] == tokenizers[k02_common.MODEL]['eos_token_id'],
                    'not_used': 'the failed adapter of F02 is not a teacher; the teacher never saw a reference or an evaluation row'},
        'arms': k02_common.ARMS, 'control': k02_common.RULE['control'],
        'data': {'dataset': 'the SFT pool fit pairs (FT, B2, B6) whose reference the readers admitted as a teacher_source '
                            'unit and whose teacher candidate they accepted; the cal rows of the pool are read for '
                            'diagnosis only and dev_probe by nobody',
                 'inputs': {k: facts[k] for k in ('rows.jsonl', 'tokens-%s.jsonl' % k02_common.MODEL, 'sets', 'token_sha256',
                                                  'accepted_candidates', 'reference_tokens_reproduced')},
                 'rows': facts['rows'], 'supervised_tokens': facts['supervised_tokens'],
                 'cal_rows': facts['cal_rows'], 'rows_excluded_over_max_sequence': facts['rows_excluded_over_max_sequence'],
                 'max_sequence': recipe['max_sequence']},
        'recipe': recipe,
        'steps': {'per_epoch': per_epoch, 'total': total, 'warmup': max(1, int(recipe['warmup_share'] * total)),
                  'checkpoints': [total]},
        'selection': k02_common.RULE['selection'], 'rule': k02_common.RULE,
        'gate': dict(k02_common.GATE, **READINGS),
        'registered_after': after or 'the first plan of the node: the teacher sets of K01 as they were bound',
        'scope': 'R39_DENSE_R1_%s_DISTILLATION_PLAN_REGISTERED_BEFORE_TRAINING' % NODE,
    }
    return value


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--set', action='append', required=True, type=Path, help='a teacher set k01_review.py bound')
    cli.add_argument('--name', required=True)
    cli.add_argument('--data-root', default=k02_rows.DATA_ROOT)
    cli.add_argument('--epochs', type=int, help='passes over the accepted rows (default %d); needs --after' % k02_common.EPOCHS)
    cli.add_argument('--recipe', action='append', default=[], metavar='KEY=VALUE')
    cli.add_argument('--after', help='why this plan was registered after the ones before it')
    args = cli.parse_args()
    changes = dict(item.split('=', 1) for item in f01_plan.changes(
        list(args.recipe) + (['epochs=%d' % args.epochs] if args.epochs else []), args.after))
    value = build(args.set, args.name, args.data_root, changes, args.after)
    digest = common.write_new(common.RESULTS / NODE / ('plan-%s.json' % value['name']), value)
    print(json.dumps({'node': NODE, 'plan': value['name'], 'steps': value['steps'], 'rows': value['data']['rows'],
                      'supervised_tokens': value['data']['supervised_tokens'], 'cal_rows': value['data']['cal_rows'],
                      'same_vocabulary': value['teacher']['same_vocabulary'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
