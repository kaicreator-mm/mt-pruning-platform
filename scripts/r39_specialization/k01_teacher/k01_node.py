"""K01: the teacher candidates of this round, read from what the repository records. CPU, torch-free.

  python -I -B scripts/r39_specialization/k01_teacher/k01_node.py [--after-f02 RECEIPT]

Writes results/K01/receipt.json once. The node asks for the identity of the teachers, their source
sentences, the filtering basis and the usable training set, with a same-source control, and says to
close the distillation line when no teacher is qualified. Nothing here reads a protected text or a
candidate translation: the inventory, the holds R00 bound and the speeds of earlier runs are read.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
REPO = NODES.parents[1]
for _p in (NODES, NODES / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'K01'
INVENTORY = REPO / 'docs' / 'research' / 'r39-data' / 'inventory.json'
K128_RUN = REPO / 'docs' / 'research' / 'r38-r7' / 'a03' / 'r38-r7-a03-native-t0-v3.chain_receipt.json'
K128 = {'name': 'the original K128', 'gguf_sha256': '5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619',
        'bytes': 18236702240, 'identity_from': 'docs/research/r39-data/README.md'}
CODE = ['k01_teacher/k01_node.py']


def build(f02=None):
    inventory = common.read_json(INVENTORY)
    distillation, holds = inventory['distillation'], common.read_json(common.RESULTS / 'R00' / 'receipt.json')['authority']['data_holds']
    d03 = common.read_json(common.RESULTS / 'D03' / 'receipt.json')
    seven = common.read_json(common.RESULTS / 'P01' / 'hf7-nf4.worker_receipt.json')
    k128 = common.read_json(K128_RUN)['release']
    sources = {d: d03['sft_fit'][d]['pairs'] for d in common.DIRECTIONS}
    rows = sum(sources.values())
    seconds_7b = seven['speed']['wall_seconds'] / seven['panel']['rows']
    seconds_k128 = k128['wall_ms'] / 1000 / 192
    teacher = {
        'inventory': {'file': 'docs/research/r39-data/inventory.json', 'sha256': common.sha256_file(INVENTORY),
                      'as_of': inventory.get('as_of')},
        'folder': distillation['folders']['wave01-four-teacher-acceptance-v1'],
        'candidates': distillation['candidate_counts'], 'source_rows': distillation['available_source_rows'],
        'status': distillation['status'], 'verdict': distillation['teacher_verdict'],
        'admitted_for_training': False,
        'hold': holds['a02_95'],
        'read_by_this_node': 'the inventory only: no candidate translation and no source sentence was opened',
    }
    others = {
        'alt_candidates': {'counts': distillation['alt_candidates_counts'], 'excluded': holds['alt110']},
        'k128': dict(K128, speed={'rows': 192, 'wall_ms': k128['wall_ms'], 'seconds_a_row': round(seconds_k128, 2),
                                  'from': 'docs/research/r38-r7/a03/r38-r7-a03-native-t0-v3.chain_receipt.json '
                                          '(sha256 %s)' % common.sha256_file(K128_RUN)},
                     hours_for_the_fit_sources=round(rows * seconds_k128 / 3600, 1), run=False),
        'dense_7b': {'model': 'Hy-MT3-7B in NF4, the runtime P01 qualified',
                     'speed': {'rows': seven['panel']['rows'], 'wall_seconds': seven['speed']['wall_seconds'],
                               'seconds_a_row': round(seconds_7b, 2), 'from': 'results/P01/hf7-nf4.worker_receipt.json '
                                         '(sha256 %s)' % common.sha256_file(common.RESULTS / 'P01' / 'hf7-nf4.worker_receipt.json')},
                     'hours_for_the_fit_sources': round(rows * seconds_7b / 3600, 1), 'run': False},
    }
    return {
        'node': NODE, 'title': common.node(NODE)['title'], 'status': 'BLOCKED',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(),
        'teachers': {'historical_four_teacher': teacher, **others},
        'fit_sources': {'by_direction': sources, 'rows': rows, 'from': 'the SFT fit pairs of D03 (receipt %s)'
                        % common.sha256_file(common.RESULTS / 'D03' / 'receipt.json')[:12]},
        'filtering': 'not run: no candidate set is admitted for training, so there was nothing to filter with the '
                     'reference facts and the unified score; no evaluation row was read',
        'usable_training_set': None, 'same_source_control': None,
        'distillation_line': 'closed for this round',
        'missing_condition': ('a teacher set admitted for training: the historical candidates are on a delivery hold '
                              '(#95, R38-R2-A02, no teacher authority by migration), and no new set was generated'),
        'not_done_by_choice': ('generating a teacher set with the qualified 7B (about %.1f hours of lease for the %d fit '
                               'sources) or with the original K128 (about %.1f hours) was not affordable in this batch '
                               'after F02 took the lease; that is a choice of this batch, not a rule'
                               % (rows * seconds_7b / 3600, rows, rows * seconds_k128 / 3600)),
        'resume_point': ('to open the line: a resumable generation of the %d fit sources with the 7B base on the V100 under '
                        'the lease (about %.1f hours, in batches of at most 180 minutes; the generation path is the one of '
                        'the P01 worker and of the F02 candidate module, the driver over the fit sources is not written), '
                        'then the filtering with the reference facts and the unified score, the same-source control, '
                        'and K02 and K03' % (rows, rows * seconds_7b / 3600)),
        'after_f02': f02 or ({'receipt_sha256': common.sha256_file(common.RESULTS / 'F02' / 'receipt.json'),
                              'status': common.read_json(common.RESULTS / 'F02' / 'receipt.json')['status']}
                             if (common.RESULTS / 'F02' / 'receipt.json').is_file() else
                             {'receipt_sha256': None, 'status': 'NOT_RUN'}),
        'route': {'K02': 'not run: kd18 needs K01 PASS', 'K03': 'not run: kd7 needs K01 PASS'},
        'not_proven': ['anything about the quality of the historical candidates: they were not opened',
                       'that the 7B would be a better teacher than the references of the fit pairs'],
        'scope': 'R39_DENSE_R1_K01_TEACHER_CANDIDATES_BLOCKED_NOT_A_TRAINING_ADMISSION',
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='receipt.json')
    args = parser.parse_args()
    value = build()
    digest = common.write_new(common.RESULTS / NODE / args.out, value)
    print(json.dumps({'node': NODE, 'status': value['status'], 'hours_7b': value['teachers']['dense_7b']['hours_for_the_fit_sources'],
                      'hours_k128': value['teachers']['k128']['hours_for_the_fit_sources'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
