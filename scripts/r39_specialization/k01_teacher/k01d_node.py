"""K01D: the 7B as a control teacher. CPU, torch-free.

  python -I -B scripts/r39_specialization/k01_teacher/k01d_node.py

The teacher sets the 7B already has, as they were admitted, registered from the receipts that hold them: the four
waves of K01 (the resume receipt) and the set over the loop rows that the distillation arms of L02 were trained on
(the distillation plan of L02). Nothing is generated: the 7B stands weaker than the reference in both directions
(K01) and the distillation on it is COMPLETE_NEGATIVE (K02), so it is a control from here on and what was admitted
stays as it is. The node is no prerequisite of any other: it only registers.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'K01D'
CODE = ['k01_teacher/k01d_node.py']


def build():
    k01, k01_path, k01_sha = common.current_receipt('K01')
    if k01.get('status') != 'PASS' or not k01.get('sets'):
        raise RuntimeError('K01 holds no admitted teacher set')
    l02 = common.read_json(common.RESULTS / 'L02' / 'plan-distill.json')
    loop = l02['teacher']['sets'][0]
    waves = [{'name': 'K01 wave %02d' % (n + 1), 'file': s['file'], 'sha256': s['sha256'], 'candidates': s['units'],
              'accepted': s['accepted'], 'adjudicated': s['adjudicated'], 'by_direction': s['by_direction'],
              'plan': s['plan'], 'candidates_directory': s['candidates_directory']} for n, s in enumerate(k01['sets'])]
    waves.append({'name': 'K01L-01 (the loop rows)', 'file': loop['file'], 'sha256': loop['sha256'],
                  'by_direction': dict(l02['teacher']['rows']), 'candidates_directory': None,
                  'meaning': 'the teacher candidates of the complete control groups of the loop pool; the distillation arms '
                             'of L02 were trained on the accepted ones'})
    node = common.node(NODE)
    value = {
        'node': NODE, 'title': node['title'], 'work': node['work'], 'acceptance': node['acceptance'],
        'status': 'PASS', 'run': True, 'recorded_at': common.now(), 'operator': p01_budget.OPERATOR,
        'code_commit': common.git('rev-parse', 'HEAD'), 'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(),
        'role': 'control teacher (P1): no longer the only prerequisite of K02, L01 or L02; no further generation',
        'teacher': k01['teacher'],
        'standing_of_the_four_waves': k01['per_direction'],
        'readers_standing': k01['readers_standing'],
        'sets': waves,
        'accepted_by_direction': {
            d: sum((s.get('by_direction', {}).get(d) or {}).get('accepted', 0) for s in k01['sets']) for d in common.DIRECTIONS},
        'sources': {'k01_receipt': {'file': k01_path.name, 'sha256': k01_sha},
                    'l02_distill_plan': {'file': 'plan-distill.json', 'sha256': common.sha256_file(common.RESULTS / 'L02' / 'plan-distill.json')}},
        'generation_stops': 'the 7B stands weaker than the reference in both directions (K01) and the distillation on its set '
                            'is COMPLETE_NEGATIVE (K02 receipt-waves01-04); a larger 7B generation would add control rows only',
        'new_candidate': False, 'not_a_prerequisite': True,
        'not_proven': ['that these rows are a fair sample of what the 7B would do on the pack: the waves were drawn by the '
                       'K01 rule over the same admitted teacher_source rows, before the pack had its pilot'],
        'scope': 'R39_DENSE_R1_K01D_CONTROL_TEACHER_REGISTERED_NOT_A_QUALIFICATION',
    }
    return value, common.write_receipt(NODE, value, 'register')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    value, digest = build()
    print(json.dumps({'node': NODE, 'status': value['status'], 'sets': [(s['name'], s['sha256'][:12]) for s in value['sets']],
                      'accepted_by_direction': value['accepted_by_direction'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
