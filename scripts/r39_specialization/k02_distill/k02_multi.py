"""K02A to K02E: the distillation arms of the multi-teacher increment over the common sources of K01E: the plan,
the training, the receipt. CPU, torch-free (the tokenizer step and the training need the venv of the V100).

  python -I -B scripts/r39_specialization/k02_distill/k02_multi.py plan  --node K02B --name NAME --common FILE
                                                 [--epochs N] [--recipe KEY=VALUE ..] [--after TEXT]
  python -I -B scripts/r39_specialization/k02_distill/k02_multi.py train --node K02B --plan NAME --out DIR [--arm ARM]
  python -I -B scripts/r39_specialization/k02_distill/k02_multi.py node  --node K02B --plan NAME --run ARM=DIR [..]
                               [--marks ARM=FILE ..] [--batch NAME=MINUTES ..] [--note TEXT ..] --out NAME

The recipe, the budget, the rule and the gate are those of K02 (k02_common), word for word: the same trainable
size, the same steps over the same source rows in the same order, the same seed; only the supervised text differs
between the arms and between the nodes. The rows are the common sources the selection of K01E names (--common,
read by hash), so that every teacher arm and the reference control train on the same sources under the same number
of updates; the supervised tokens of each arm are recorded and never equalised. The steps are drawn over the reference
rows, so that every node over the same common sources trains on the same steps in the same order (K02 drew them
over the teacher rows, whose lengths differ from the references): the reference control is one training, K02D,
and every teacher arm faces it on the steps it was trained on. The plan registers the hash of the steps of each
arm, and a run is read only when its training receipt carries that hash.
  K02D  the verified references of the common sources: the reference arm alone, the candidate of its node under
        the frozen gate of F01; its run is the control of the other nodes
  K02A  the candidates of Gemini, K02B those of the K128 (Hy-MT3-30B-A3B), K02E those of the 7B: the distillation
        arm against the reference arm on the same rows
  K02C  the texts the rule of K01E selected row by row, the reference among them
A distillation node passes when its distillation arm passes the frozen gate against the base and is not weaker
than the reference arm (RULE of k02_common). Resumable across leases: an arm with its training receipt is not
trained again; a run directory that exists is not repeated. Raw text and token ids stay on the V100.
A node may hold a second plan over another selection of K01E (one teacher alone against the reference: every
accepted sequence of that teacher, both arms of the plan trained in the node), read beside the first: the plan is
read by the hash of its selection, its receipt (node --supplementary) carries primary false and never becomes the
receipt of the node.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', NODES / 'k01_teacher', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_gate  # noqa: E402
import f01_node  # noqa: E402
import f01_plan  # noqa: E402
import f01_train  # noqa: E402
import k02_common  # noqa: E402
import k02_node  # noqa: E402
import k02_plan  # noqa: E402
import k02_rows  # noqa: E402
import k02_train  # noqa: E402
import p01_budget  # noqa: E402

TEACHER_OF = {'K02A': 'gemini', 'K02B': 'k128', 'K02C': 'multi', 'K02D': 'reference', 'K02E': 'hy-mt3-7b'}
SET_NODE = {'gemini': 'K01B', 'k128': 'K01C', 'hy-mt3-7b': 'K01D'}
NAME_OF = {'gemini': 'Gemini (%s)' % common.node('K01B')['title'],
           'k128': 'the original Hy-MT3-30B-A3B, K128 at Q4_K_M (%s)' % common.node('K01C')['title'],
           'multi': 'the selection of K01E, row by row', 'reference': 'the verified references of the common sources',
           'hy-mt3-7b': 'Hy-MT3-7B, the control teacher'}
CODE = sorted(set(k02_common.CODE) | {'k02_distill/k02_multi.py', 'f01_sft/f01_plan.py'})
ARMS_OF = {'distill': 'the teacher sequences the readers accepted for the common sources, as the targets',
           'reference': 'the references of exactly the same rows as the targets'}
CAPACITY = dict(f01_node.CAPACITY)


def steps_of(distill, reference, recipe):
    """The steps of both arms from one draw over the reference rows; the distillation rows follow by id."""
    second = f01_train.steps_of(reference, recipe)
    by_id = {row['id']: row for row in distill}
    return [[by_id[row['id']] for row in step] for step in second], second


def set_files(k01e):
    """The bound sets the receipt of K01E read, teacher by teacher, each checked against the hash it recorded."""
    sets = {}
    for name, items in k01e['sets'].items():
        sets[name] = []
        for item in items:
            if common.sha256_file(item['file']) != item['sha256']:
                raise RuntimeError('the set %s of %s changed since K01E read it' % (item['file'], name))
            sets[name].append(item['file'])
    return sets


def reference_rows(direction_of, selection_file):
    """The accepted mapping of the references: no candidates directory, no teacher sequence."""
    return {row_id: {'direction': direction, 'set': str(selection_file), 'candidates_directory': None, 'plan_sha256': None}
            for row_id, direction in direction_of.items()}


def comparison(selection_sha):
    """Of the receipts of K01E, the one recorded last over the selection a plan names by its hash: a node may hold
    more than one comparison (every teacher on their common sources; one teacher alone against the reference), each
    with its own selection, and a comparison that ran again is read by its newest receipt. (value, name, sha256),
    or three Nones."""
    newest = None
    for path in sorted((common.RESULTS / 'K01E').glob('receipt*.json')):
        value = common.read_json(path)
        if value.get('node') != 'K01E':
            raise RuntimeError('receipt node mismatch: %s' % path)
        if (value.get('selection') or {}).get('sha256') != selection_sha:
            continue
        if newest is None or (value.get('recorded_at', ''), path.name) > (newest[0].get('recorded_at', ''), newest[1].name):
            newest = (value, path)
    return (newest[0], newest[1].name, common.sha256_file(newest[1])) if newest else (None, None, None)


def selected_by(k01e, selection):
    """How many rows of the selection each teacher keeps: the count the receipt of K01E wrote, or counted again from
    the rows of the selection when the receipt does not carry it (the selection file itself does not)."""
    said = (k01e.get('readings') or {}).get('selected_by_teacher')
    if said:
        return dict(said)
    count = Counter(row['teacher'] for row in selection['selection'])
    order = ['reference', 'gemini', 'hy-mt3-7b', 'k128']
    return {name: count[name] for name in sorted(count, key=lambda n: (order.index(n) if n in order else len(order), n))}


def provenance(node, selection_file):
    """What the plan of the node may rely on, each piece read from the receipt that admitted it: the selection of
    K01E and its bound sets, the receipt that admitted the teacher of the node (K01B, K01C or K01D), the pack of
    K01A. Returns the sets or the chosen mapping the rows are built from, and what the plan records of the teacher."""
    teacher = TEACHER_OF[node]
    selection = common.read_json(selection_file)
    selection_sha = common.sha256_file(selection_file)
    if selection.get('node') != 'K01E':
        raise RuntimeError('not a selection of K01E')
    k01e, k01e_name, k01e_sha = comparison(selection_sha)
    if not k01e or k01e['status'] != 'PASS':
        raise RuntimeError('K01E did not pass over this selection, or the selection file is not one a receipt of K01E names')
    k01e_path = common.RESULTS / 'K01E' / k01e_name
    sets = set_files(k01e)
    direction_of = {row['id']: row['direction'] for row in selection['selection']}
    if set(direction_of) != {r['id'] for r in selection['arms']['reference']}:
        raise RuntimeError('the selection and its reference arm do not name the same common sources')
    if teacher not in ('reference', 'multi') and teacher not in sets:
        raise RuntimeError('the selection compares no %s teacher: an interim comparison without it trains nothing of %s'
                           % (teacher, node))
    facts = {'selection': {'file': Path(selection_file).name, 'sha256': selection_sha, 'common_rows': selection['common_rows'],
                           'teachers_compared': selection['teachers_compared'], 'interim_without_gemini': selection['interim_without_gemini'],
                           'best_teacher': selection['best_teacher']},
             'k01e_receipt': {'file': k01e_name, 'sha256': k01e_sha}, 'rule': k01e['rule']}
    read = k01e['readings']['teachers'].get(teacher, {})
    per_direction = {d: {k: v for k, v in reading.items() if k in ('candidates', 'accepted', 'acceptance_rate', 'common', 'standing')}
                     for d, reading in read.items()}
    if teacher == 'reference':
        receipt, path, digest = common.current_receipt('K01A')
        if not receipt or receipt['status'] != 'PASS':
            raise RuntimeError('K01A has not passed: there is no pack of sources')
        return dict(facts, sets=[], chosen=reference_rows(direction_of, selection_file), interim=False,
                    teacher={'model': NAME_OF[teacher], 'meaning': 'the verified references of the common sources: the '
                              'same-source SFT control of the multi-teacher comparison',
                             'k01a_receipt': {'file': path.name, 'sha256': digest}, 'sets': [], 'per_direction': {}})
    if teacher == 'multi':
        accepted = {name: k02_rows.accepted([Path(f) for f in files]) for name, files in sets.items()}
        chosen = {}
        for row in selection['selection']:
            if row['teacher'] == 'reference':
                chosen[row['id']] = dict(reference_rows({row['id']: row['direction']}, selection_file)[row['id']], distill_is_reference=True)
            else:
                chosen[row['id']] = dict(accepted[row['teacher']][row['id']], distill_is_reference=False)
        return dict(facts, sets=[], chosen=chosen, interim=selection['interim_without_gemini'],
                    teacher={'model': NAME_OF[teacher],
                             'meaning': 'sequence distillation with hard targets over the texts the registered rule of K01E '
                                        'kept row by row: a teacher sequence where one stands teacher_better against the '
                                        'reference, the reference otherwise; the cross-entropy of the translation and the end token',
                             'selected_by_teacher': selected_by(k01e, selection), 'best_teacher': selection['best_teacher'],
                             'per_direction': per_direction, 'sets': [item for name in sorted(sets) for item in k01e['sets'][name]],
                             'rows_kept_the_reference': sum(item['distill_is_reference'] for item in chosen.values())})
    receipt, path, digest = common.current_receipt(SET_NODE[teacher])
    # the receipt of K01D registers the bound sets of the control teacher as they were admitted and carries no flag;
    # K01B and K01C say training_admitted in so many words
    admitted = bool(receipt) and receipt['status'] == 'PASS' and (teacher == 'hy-mt3-7b' or receipt.get('training_admitted'))
    if not admitted:
        raise RuntimeError('%s has not passed: no teacher set of %s is admitted for training' % (SET_NODE[teacher], teacher))
    files = sets[teacher]
    k02_rows.accepted([Path(f) for f in files])                        # bound, without disputes, every row once
    return dict(facts, sets=files, only=[r['id'] for r in selection['arms'][teacher]],
                interim=selection['interim_without_gemini'],
                teacher={'model': NAME_OF[teacher], 'admitted_by': {'node': SET_NODE[teacher], 'file': path.name, 'sha256': digest},
                         'sets': list(k01e['sets'][teacher]), 'per_direction': per_direction,
                         'meaning': 'sequence distillation with hard targets: the sequences the teacher wrote for the sources '
                                    'and the readers accepted; the cross-entropy of the translation and the end token; no logits, '
                                    'no hidden states, no token-level comparison across the models'})


def build_plan(node, name, selection_file, data_root=k02_rows.DATA_ROOT, changes=None, after=None):
    """The plan of a node of the increment, written once under results/<node>/plan-<name>.json."""
    if node not in TEACHER_OF:
        raise ValueError('%s is not a node of the multi-teacher increment' % node)
    prov = provenance(node, selection_file)
    arms, _, facts = k02_rows.build(prov['sets'], data_root, only=prov.get('only'), chosen=prov.get('chosen'))
    base = common.read_json(common.RESULTS / 'P01' / (k02_common.ARM + '.worker_receipt.json'))
    recipe = dict(k02_common.RECIPE)
    recipe.update({k: f01_plan.number(v) for k, v in (changes or {}).items()})
    size = recipe['rows_per_direction_per_step']
    per_epoch = min(min(facts['rows'][arm].values()) for arm in arms if arms[arm]) // size
    total = per_epoch * recipe['epochs']
    if 'distill' in arms and arms['distill']:
        first, second = steps_of(arms['distill'], arms['reference'], recipe)
    else:
        first, second = [], f01_train.steps_of(arms['reference'], recipe)
    if total < 1 or len(second) != total or (first and k02_train.steps_digest(first) != k02_train.steps_digest(second)):
        raise RuntimeError('the steps of the arms are not the same rows in the same order')
    steps = {arm: value for arm, value in (('distill', first), ('reference', second)) if arms[arm]}
    value = {
        'node': node, 'part': 'distillation_plan', 'status': 'REGISTERED_BEFORE_TRAINING', 'name': name,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(),
        'model': k02_common.MODEL, 'runtime_arm': k02_common.ARM,
        'base': {'arm': k02_common.ARM, 'meaning': 'Hy-MT3-1.8B HF weights in float16, the baseline of P01',
                 'hf_directory': p01_budget.HF[k02_common.MODEL],
                 'baseline_records': base['records']['location'] + '/records.json',
                 'baseline_records_sha256': base['records']['sha256'], 'baseline_budget_sha256': base['budget']['sha256']},
        'teacher': prov['teacher'], 'common': prov['selection'], 'rule_of_selection': prov['rule'],
        'interim_without_gemini': prov['interim'],
        'arms': {arm: text for arm, text in ARMS_OF.items() if arms[arm]}, 'control': k02_common.RULE['control'],
        'data': {'dataset': 'the SFT pool fit pairs (FT, B2, B6) of the common sources of the K01E selection; the cal rows '
                            'of the pool are read for diagnosis only and dev_probe by nobody',
                 'inputs': {k: facts[k] for k in ('rows.jsonl', 'tokens-%s.jsonl' % k02_common.MODEL, 'sets', 'token_sha256',
                                                  'accepted_candidates', 'accepted_candidates_before_restriction', 'restricted_to',
                                                  'reference_tokens_reproduced')},
                 'rows': facts['rows'], 'supervised_tokens': facts['supervised_tokens'],
                 'supervised_tokens_differ_between_arms': 'recorded, never equalised: the rows and the steps are the same',
                 'cal_rows': facts['cal_rows'], 'rows_excluded_over_max_sequence': facts['rows_excluded_over_max_sequence'],
                 'max_sequence': recipe['max_sequence']},
        'recipe': recipe,
        'steps': {'per_epoch': per_epoch, 'total': total, 'warmup': max(1, int(recipe['warmup_share'] * total)),
                  'checkpoints': [total], 'sha256_by_arm': {arm: k02_train.steps_digest(value) for arm, value in steps.items()}},
        'selection': k02_common.RULE['selection'], 'rule': k02_common.RULE, 'gate': dict(k02_common.GATE, **k02_plan.READINGS),
        'registered_after': after or 'the first plan of the node over the common sources of the K01E selection',
        'scope': 'R39_DENSE_R1_%s_DISTILLATION_PLAN_REGISTERED_BEFORE_TRAINING' % node,
    }
    return value, common.write_new(common.RESULTS / node / ('plan-%s.json' % name), value)


def rebuild(node, plan, data_root=k02_rows.DATA_ROOT):
    """The rows, the steps and the facts of a registered plan, built again and checked against what it registered."""
    selection_file = common.RESULTS / 'K01E' / plan['common']['file']
    if common.sha256_file(selection_file) != plan['common']['sha256']:
        raise RuntimeError('the selection changed since the plan was registered')
    prov = provenance(node, selection_file)
    arms, cal, facts = k02_rows.build(prov['sets'], data_root, only=prov.get('only'), chosen=prov.get('chosen'))
    if {k: facts[k] for k in plan['data']['inputs']} != plan['data']['inputs']:
        raise RuntimeError('the data is not the one the plan registered')
    if 'distill' in arms and arms['distill']:
        first, second = steps_of(arms['distill'], arms['reference'], plan['recipe'])
    else:
        first, second = [], f01_train.steps_of(arms['reference'], plan['recipe'])
    steps = {arm: value for arm, value in (('distill', first), ('reference', second)) if arms[arm]}
    if sorted(steps) != sorted(plan['arms']) or any(k02_train.steps_digest(steps[arm]) != plan['steps']['sha256_by_arm'][arm] for arm in steps):
        raise RuntimeError('the steps are not those of the plan')
    return steps, arms, cal


def train(node, plan_name, out, data_root=k02_rows.DATA_ROOT, wanted=(), device=None):
    """The arms of the plan that have no training receipt yet, each from the base to its saved adapters."""
    plan = common.read_json(common.RESULTS / node / ('plan-%s.json' % plan_name))
    if plan['status'] != 'REGISTERED_BEFORE_TRAINING' or plan['node'] != node:
        raise RuntimeError('the plan is not registered for %s' % node)
    if common.code_sha256(CODE) != plan['code_sha256']:
        raise RuntimeError('the code changed since the plan was registered: register another plan with its reason')
    steps, arms, cal = rebuild(node, plan, data_root)
    for arm in wanted or [arm for arm in arms if arms[arm]]:      # K02D has no distillation rows: its reference arm alone
        if (Path(out) / arm / 'train_receipt.json').is_file():
            print(json.dumps({'node': node, 'arm': arm, 'status': 'TRAINED_ALREADY', 'at': common.now()}), flush=True)
            continue
        value = k02_train.train(arm, arms[arm], steps[arm], cal, plan, Path(out) / arm, device=device, node=node, targets=plan['arms'])
        print(json.dumps({'node': node, 'arm': arm, 'status': value['status'], 'checks': value['checks'],
                          'training_quality': value['training_quality'], 'actual_training_tokens': value['actual_training_tokens'],
                          'wall_seconds': value['wall_seconds']}), flush=True)
    return 0


def decided_alone(reference):
    """K02D: the reference arm is the candidate; it passes when it passes the frozen gate."""
    return reference['status'], reference['status'] == 'PASS'


def build_receipt(node, plan_name, runs, marks, batches=(), notes=(), out_name='receipt', supplementary=False):
    """The receipt of the node from the runs of its arms on dev192; the reference arm may be the run K02D trained
    over the same steps (the control of every node of the increment), read under the plan it was trained with.
    A supplementary receipt (a second plan of the node, read beside the first: both arms of that plan trained in the
    node) carries primary false and never becomes the receipt of the node."""
    plan_path = common.RESULTS / node / ('plan-%s.json' % plan_name)
    plan = common.read_json(plan_path)
    arms = [arm for arm in ('distill', 'reference') if arm in plan['arms']]
    missing = [arm for arm in arms if arm not in runs]
    if missing:
        raise RuntimeError('arms without a run on dev192: %s' % ', '.join(missing))
    trained = {arm: common.read_json(Path(runs[arm]) / 'train_receipt.json') for arm in arms}
    for arm in arms:
        if trained[arm]['data']['steps_sha256'] != plan['steps']['sha256_by_arm'][arm] or len(trained[arm]['log']) != plan['steps']['total']:
            raise RuntimeError('the run of the %s arm was not trained on the steps the plan registered' % arm)
    results = {arm: f01_node.candidate(runs[arm], runs[arm], marks.get(arm), node=node, plan_node=trained[arm]['node']) for arm in arms}
    now = common.code_sha256(CODE)
    if 'distill' in arms:
        distill, reference = results['distill'], results['reference']
        comparison = {'distill_against_reference': k02_node.against(
            f01_gate.records(Path(runs['distill']) / 'records.json'), f01_gate.records(Path(runs['reference']) / 'records.json'))}
        comparison['not_weaker'] = k02_node.not_weaker(
            comparison['distill_against_reference'], common.read_json(marks['distill'])['marks'] if 'distill' in marks else [],
            common.read_json(marks['reference'])['marks'] if 'reference' in marks else [])
        comparison['bootstrap'] = 'families resampled as the gate does; the two arms, not an arm against the base'
        status, new = k02_node.decided(distill, reference, comparison['not_weaker'])
        candidate = distill
    else:
        reference, comparison, candidate = results['reference'], None, results['reference']
        status, new = decided_alone(results['reference'])
    value = {
        'node': node, 'title': common.node(node)['title'], 'status': status,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': now, 'host': common.host_facts(),
        'plan': {'file': plan_path.name, 'sha256': common.sha256_file(plan_path), 'rule': plan['rule'], 'gate': plan['gate'],
                 'recipe': plan['recipe'], 'steps': plan['steps'], 'registered_after': plan.get('registered_after')},
        'code_against_the_plan': {'at_the_plan': plan['code_sha256'], 'now': now,
                                  'changed': sorted(name for name in plan['code_sha256'] if plan['code_sha256'].get(name) != now.get(name))},
        'base': {'arm': k02_common.ARM, 'meaning': 'Hy-MT3-1.8B HF weights in float16, the baseline of P01', 'records': candidate['gate']['base']},
        'teacher': plan['teacher'], 'common': plan['common'], 'interim_without_gemini': plan['interim_without_gemini'],
        'supervised_tokens': plan['data']['supervised_tokens'],
        'arms': results,
        'same_steps_in_both_arms': trained['distill']['data']['steps_sha256'] == trained['reference']['data']['steps_sha256'] if len(arms) == 2 else None,
        'control': {'arm': 'reference', 'run': str(runs['reference']) if 'reference' in runs else None,
                    'trained_by': trained['reference']['node'] if 'reference' in trained else None,
                    'shared_from_another_node': bool('reference' in trained and trained['reference']['node'] != node),
                    'meaning': 'the reference arm is a control: its gate is read and recorded, and it is the candidate of K02D only'},
        'comparison': comparison,
        'usable_start': {'model': CAPACITY['name'], 'candidate': candidate['name'] if new else None,
                         'adapter': candidate['candidate_run']['adapter'] if new else None,
                         'meaning': ('the LoRA adapters of %s on the HF weights' % candidate['name']) if new else
                                    'the original %s: the candidate arm did not pass the frozen gate above its control; the adapters '
                                    'are kept as evidence only' % CAPACITY['name']},
        CAPACITY['usable_key']: True,
        'new_candidate': new,
        'control_passed_the_gate': results['reference']['status'] == 'PASS' if 'distill' in arms else None,
        'readings': f01_node.separate(list(results.values())),
        'resources': {'lease_batches': [{'batch': name, 'max_minutes': minutes} for name, minutes in batches]},
        'failures_and_resume_points': list(notes),
        'not_proven': [
            'anything as an independent qualification: dev192 is exposed development and SCREEN-64 is inside it',
            'that the classes read here would be the classes of an author independent of the builder',
            'that the common sources are a fair sample of the pack: the coverage and the bias are those of the selection of K01E',
            'that the supervised tokens of the arms being different changes nothing: they are recorded, not equalised',
            'that the teacher translates better than the references: the standing is read from acceptance rates and two readers',
        ] + (['that the comparison would hold with Gemini among the teachers: this selection is interim without it'] if plan['interim_without_gemini'] else [])
          + ['%s: its classes were not read' % arm for arm, c in results.items() if not c['semantic']['read']],
        'scope': 'R39_DENSE_R1_%s_DISTILLATION_DEVELOPMENT_GATE_NOT_AN_INDEPENDENT_QUALIFICATION' % node,
    }
    if supplementary:
        value['primary'] = False
        value['read_beside'] = ('the receipt of the first plan of %s over the common sources of every teacher of K01E: '
                                'that receipt alone gives the node its status; this one is a second plan over another '
                                'selection of K01E, with both arms trained here, and is read beside it' % node)
    return value, common.write_new(common.RESULTS / node / ('receipt-%s.json' % out_name), value)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = cli.add_subparsers(dest='step', required=True)
    p = action.add_parser('plan')
    p.add_argument('--node', choices=sorted(TEACHER_OF), required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--common', type=Path, required=True, help='the selection file of K01E')
    p.add_argument('--data-root', default=k02_rows.DATA_ROOT)
    p.add_argument('--epochs', type=int)
    p.add_argument('--recipe', action='append', default=[], metavar='KEY=VALUE')
    p.add_argument('--after')
    p = action.add_parser('train')
    p.add_argument('--node', choices=sorted(TEACHER_OF), required=True)
    p.add_argument('--plan', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--arm', action='append', choices=sorted(ARMS_OF))
    p.add_argument('--data-root', default=k02_rows.DATA_ROOT)
    p.add_argument('--device')
    p = action.add_parser('node')
    p.add_argument('--node', choices=sorted(TEACHER_OF), required=True)
    p.add_argument('--plan', required=True)
    p.add_argument('--run', action='append', default=[], metavar='ARM=DIR')
    p.add_argument('--marks', action='append', default=[], metavar='ARM=FILE', help='under results/')
    p.add_argument('--batch', action='append', default=[], metavar='NAME=MINUTES')
    p.add_argument('--note', action='append', default=[])
    p.add_argument('--out', default='receipt')
    p.add_argument('--supplementary', action='store_true',
                   help='the receipt of a second plan of the node, read beside the first: it never becomes the receipt of the node')
    args = cli.parse_args()
    if args.step == 'node' and args.supplementary and args.out == 'receipt':
        raise SystemExit('--supplementary names its receipt with --out: receipt-<name>.json')
    split = lambda items: dict(item.split('=', 1) for item in items)  # noqa: E731
    if args.step == 'plan':
        changes = dict(f01_plan.changes(list(args.recipe) + (['epochs=%d' % args.epochs] if args.epochs else []), args.after))
        value, digest = build_plan(args.node, args.name, args.common, args.data_root, changes, args.after)
        print(json.dumps({'node': args.node, 'plan': args.name, 'steps': value['steps'], 'rows': value['data']['rows'],
                          'supervised_tokens': value['data']['supervised_tokens'], 'cal_rows': value['data']['cal_rows'],
                          'interim_without_gemini': value['interim_without_gemini'], 'sha256': digest}, ensure_ascii=False))
        return 0
    if args.step == 'train':
        return train(args.node, args.plan, args.out, args.data_root, args.arm, args.device)
    batches = [(item.split('=', 1)[0], int(item.split('=', 1)[1])) for item in args.batch]
    value, digest = build_receipt(args.node, args.plan, split(args.run), {arm: common.RESULTS / name for arm, name in split(args.marks).items()},
                                  batches, args.note, args.out, args.supplementary)
    print(json.dumps({'node': args.node, 'status': value['status'], 'new_candidate': value['new_candidate'],
                      'arms': {arm: {'status': c['status'], 'steps': c['gate']['steps']} for arm, c in value['arms'].items()},
                      'not_weaker': (value['comparison'] or {}).get('not_weaker'), 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
