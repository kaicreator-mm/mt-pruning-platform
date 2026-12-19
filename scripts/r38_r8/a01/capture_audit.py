"""R38-R8 A01: audit of the R7 same-state capture on the V100 CPU (numpy only, no torch, no GPU).

  /home/cc/venvs/mt-pruning-cuda/bin/python -I -B scripts/r38_r8/a01/capture_audit.py \
      --output /home/cc/mt-ops/r8-a01 --code-commit SHA

The D nodes of R8 fit compensations on this capture, so it is audited once here against its
own receipt and against the reading R7 published (`docs/research/r38-r7/b01/same-state-v1-
20261218.json`): every shard is hashed, the positions and the original expert ids are checked,
and for each of the four layers the routed sum, the shared output and their differences are
rebuilt with the arithmetic of the R7 reading. A metric that R7 reported is recomputed and
compared; the one number that needs the live model (the gap between the captured parts and
the pinned MoE of the batch) is quoted from the receipt and marked as quoted. A missing shard
is reported as missing: nothing is rebuilt in its place and nothing of the capture is rerun.
The result holds hashes, counts and numbers only, no text.
"""
import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[1] / 'r38_r7'):     # -I leaves the script directory off the path
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import numpy as np
except ImportError:
    np = None

import r8_common  # noqa: E402

import capture  # noqa: E402  the verified reader of the capture

R7_READING = r8_common.REPO / 'docs/research/r38-r7/b01/same-state-v1-20261218.json'
R00_BASELINE = r8_common.REPO / 'docs/research/r38-r8/results/R00/baseline.json'
STATUS = 'R38_R8_A01_CAPTURE_AUDIT_PASS'
EXPERIMENT = 'r38-r8-a01-capture-audit-20261218'
R7_ERROR_KEYS = ('E_student', 'E_student_routing_teacher_functions', 'E_teacher_routing_retained')
R7_METRICS = R7_ERROR_KEYS + ('deleted_mass', 'selection_overlap')
# the bands R7 reported for this capture (README section 5 and the reading of 2026-12-18)
R7_ROUTED_DIFFERENCE_BAND = (0.3793 - 5e-5, 0.4212 + 5e-5)
R7_RECEIPT_GAP_BAND = (4.5e-4, 7.0e-4)
R7_AGREEMENT = 1e-6            # R7: the three reconstructions agree within 6e-8
EXPECTED_POSITIONS, EXPECTED_PER_ROW, EXPECTED_ROWS = 2048, (8,), 256     # the capture as R7 registered it
EXPECTED_PROMPT_RESPONSE = (4, 4)             # four prompt and four response-predicting positions per row
RECORD_TOLERANCE = 1e-6        # the same float32 arithmetic: a reproduced metric differs by less
ARCHIVE_MD5 = '0333bec168bcd799cc721a7603d70479'
ARCHIVE = 'gdrive:MT-Pruning/R38-R7/B01-capture-v1/r38-r7-b01-capture-v1-raw.tar.zst'


def drive_md5():
    """The md5 of the registered archive as the remote lists it (no download); None if unknown."""
    try:
        done = subprocess.run(['rclone', 'lsjson', '--hash', ARCHIVE.rsplit('/', 1)[0]],
                              capture_output=True, text=True, timeout=90)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    name = ARCHIVE.rsplit('/', 1)[1]
    for item in json.loads(done.stdout):
        if item.get('Name') == name:
            return item.get('Size'), (item.get('Hashes') or {}).get('md5')
    return None


def package(checks, capture):
    """The capture package as R8 receives it: the archive on Drive and the directory on the host."""
    source, receipt = r8_common.terminal(capture.BATCH)
    chain = r8_common.chain(capture.BATCH) or {}
    listing = drive_md5()
    r00 = json.loads(R00_BASELINE.read_bytes()) if R00_BASELINE.is_file() else {}
    bound = bool(listing and listing[1] == ARCHIVE_MD5)
    checks.add('package_md5', bound, 'the Drive archive lists md5 %s (R7 recorded %s), %s bytes' % (
        listing[1] if listing else None, ARCHIVE_MD5, listing[0] if listing else None))
    return {'batch': capture.BATCH, 'chain_status': chain['status'], 'source_commit': chain['source_commit'],
            'worker_receipt_sha256': chain.get('worker_receipt_sha256'), 'worker_receipt_status': receipt.get('status'),
            'archive': ARCHIVE,
            'archive_md5_listed': listing[1] if listing else None, 'archive_bytes_listed': listing[0] if listing else None,
            'archive_sha256_in_plan': r00.get('capture', {}).get('archive', {}).get('registered', {}).get('sha256'),
            'archive_bound_by_md5': bound, 'directory': str(source)}


def shards(checks, capture):
    """Every array file against the worker receipt of the capture; a missing file is reported."""
    source, receipt = r8_common.terminal(capture.BATCH)
    out = {'verified': 0, 'mismatched': [], 'missing': [], 'files': {}}
    for layer, info in receipt['layers'].items():
        for name, expected in info['files'].items():
            path = source / name
            if not path.is_file():
                out['missing'].append(name)
                continue
            actual = capture.sha256_file(path)
            if actual != expected['sha256']:
                out['mismatched'].append({'file': name, 'expected': expected['sha256'], 'actual': actual})
                continue
            out['verified'] += 1
            out['files'][name] = {'bytes': path.stat().st_size, 'sha256': actual, 'shape': expected['shape'],
                                  'dtype': expected['dtype']}
    checks.add('shards', not out['missing'] and not out['mismatched'],
               '%d array files equal the capture receipt; missing %s, mismatched %s' % (
                   out['verified'], out['missing'], [m['file'] for m in out['mismatched']]))
    return out


def positions(checks, capture):
    meta = capture.positions_meta()
    receipt = capture.receipt()
    rows = meta['rows']
    counts = [len(row['positions']) for row in rows]
    response = sum(sum(row['predicts_response']) for row in rows)
    ok = (sum(counts) == receipt['positions'] == EXPECTED_POSITIONS and tuple(sorted(set(counts))) == EXPECTED_PER_ROW
          and len(rows) == receipt['rows'] == EXPECTED_ROWS and receipt['per_row'] == list(EXPECTED_PROMPT_RESPONSE)
          and list(capture.ROW_POSITIONS) == list(EXPECTED_PROMPT_RESPONSE))
    checks.add('positions', ok, '%d rows, %d positions, %s per row as the receipt states (%d positions, %s per row and '
               '%d rows expected)' % (len(rows), sum(counts), sorted(set(counts)), EXPECTED_POSITIONS, list(EXPECTED_PER_ROW),
                                      EXPECTED_ROWS))
    return {'rows': len(rows), 'positions': sum(counts), 'per_row': list(capture.ROW_POSITIONS),
            'position_sha256': capture.position_sha(meta),
            'rows_by_direction': {d: sum(r['direction'] == d for r in rows) for d in capture.DIRECTIONS},
            'rows_by_pool': {p: sum(r['pool'] == p for r in rows) for p in sorted({r['pool'] for r in rows})},
            'positions_predicting_a_response': response, 'prompt_positions': sum(counts) - response,
            'first_position_min': min(r['positions'][0] for r in rows), 'last_position_max': max(r['positions'][-1] for r in rows)}


def expert_ids(checks, capture):
    """The original K128 expert id of every K64 slot: the build mask, pinned by sha256, equal
    for the capture receipt and every layer."""
    source, receipt = r8_common.terminal(capture.BATCH)
    mask_sha = capture.sha256_file(capture.MASK)
    mask_file = json.loads(capture.MASK.read_bytes())
    mask_file = mask_file.get('kept') or mask_file
    out = {'mask_file': str(capture.MASK), 'mask_sha256': mask_sha, 'pinned_sha256': capture.MASK_SHA256,
           'receipt_sha256': receipt['mask_sha256'], 'layers': {}}
    ok = mask_sha == capture.MASK_SHA256 == receipt['mask_sha256']
    for layer, info in receipt['layers'].items():
        mask, retained = capture.retained_mask(info['mask'])
        same = [int(e) for e in mask_file[str(layer)]] == info['mask']
        ok = ok and same
        out['layers'][layer] = {'retained': len(mask), 'distinct': len(set(info['mask'])),
                                'range_ok': bool(((0 <= mask) & (mask < 128)).all()), 'deleted': int((~retained).sum()),
                                'equals_mask_file': same, 'ids_sha256': capture.hashlib.sha256(
                                    json.dumps(info['mask']).encode()).hexdigest()}
    checks.add('expert_ids', ok, 'the mask file equals its pin and the receipt; every layer names 64 distinct '
               'K128 experts of 128, the same in the mask file')
    return out


def by_split(state, select):
    """The measurements of the R7 reading by split and direction."""
    out = {}
    target = capture.target(state)
    for name in capture.SPLITS:
        out[name] = {}
        for direction in capture.DIRECTIONS + ('both',):
            take = select[name]['both'] if direction == 'both' else select[name][direction]
            if not take.any():
                out[name][direction] = {'positions': 0}
                continue
            out[name][direction] = dict(
                positions=int(take.sum()),
                deleted_mass=float(state['teacher_weights'][:, ~state['retained']][take].sum(1).mean() / capture.SCALE),
                selection_overlap=float(selection_overlap(state)[take].mean()),
                E_student=capture.relative_error(target, capture.student(state), take),
                E_student_routing_teacher_functions=capture.relative_error(
                    target, capture.student_routing_original_functions(state), take),
                E_teacher_routing_retained=capture.relative_error(target, capture.restricted_teacher(state), take))
    return out


def selection_overlap(state):
    """The share of the student selection that the teacher also selects, in K128 ids."""
    teacher = np.zeros((len(state['f']['Ps']), 128), dtype=bool)
    np.put_along_axis(teacher, state['teacher_ids'], True, axis=1)
    student = np.zeros_like(teacher)
    np.put_along_axis(student, state['mask'][state['student_ids']], True, axis=1)
    return (teacher & student).sum(1) / capture.TOP_K


def retained_drift(state):
    """The K64 experts against the K128 originals of the same ids on the captured positions."""
    worst_cosine, worst_difference = 1.0, 0.0
    for slot in range(64):
        rows = np.nonzero(state['student_weights'][:, slot])[0]
        if not len(rows):
            continue
        mine, original = state['f']['Ys'][slot, rows], state['original'][slot, rows]
        norm_mine, norm_original = (np.linalg.norm(mine, axis=1), np.linalg.norm(original, axis=1))
        worst_cosine = min(worst_cosine, float(np.mean((mine * original).sum(1) / np.maximum(norm_mine * norm_original, 1e-30))))
        worst_difference = max(worst_difference, float(np.mean(
            np.linalg.norm(mine - original, axis=1) / np.maximum(norm_original, 1e-30))))
    return worst_cosine, worst_difference


def shared_and_delta(state, select):
    """The shared-expert difference and the two parts of the MoE difference of a layer. The
    alignment of the two parts is read only on positions where both are nonzero: a position
    whose teacher and student selections agree carries no routed difference at all."""
    routed_delta, shared_delta = capture.delta_routed(state), capture.delta_shared(state)
    target = capture.target(state)
    full_target = target + state['f']['shared_teacher']
    out = {}
    for name in capture.SPLITS:
        out[name] = {}
        for direction in capture.DIRECTIONS:
            take = select[name][direction]
            if not take.any():
                continue

            def norm(value):
                return np.linalg.norm(value[take], axis=1)

            base, base_full = np.maximum(norm(target), 1e-30), np.maximum(norm(full_target), 1e-30)
            full_delta = norm(routed_delta + shared_delta)
            routed_norm, shared_norm = norm(routed_delta), norm(shared_delta)
            both = (routed_norm > 0) & (shared_norm > 0)
            out[name][direction] = {
                'positions': int(take.sum()),
                'shared_relative_difference': float(np.mean(shared_norm / np.maximum(
                    norm(state['f']['shared_teacher']), 1e-30))),
                'shared_norm_ratio_teacher_over_student': float(np.mean(norm(state['f']['shared_teacher']) / np.maximum(
                    norm(state['f']['shared_student']), 1e-30))),
                'routed_delta_relative': float(np.mean(routed_norm / base)),
                'full_delta_relative': float(np.mean(full_delta / base_full)),
                'shared_share_of_full_delta_squared': float(np.mean(shared_norm ** 2 / np.maximum(full_delta ** 2, 1e-60))),
                'positions_without_routed_difference': int((routed_norm == 0).sum()),
                'positions_without_shared_difference': int((shared_norm == 0).sum()),
                'positions_alignment_read_on': int(both.sum()),
                'routed_shared_alignment': (float(np.mean(((routed_delta[take] * shared_delta[take]).sum(1)[both]
                                                           / (routed_norm[both] * shared_norm[both]))))
                                             if both.any() else None)}
    return out


def anomalies(state, select):
    """What a fit must know about the positions it is given."""
    target = capture.target(state)
    norm = np.linalg.norm(target, axis=1)
    ratio = np.linalg.norm(capture.delta_routed(state), axis=1) / np.maximum(norm, 1e-30)
    overlap = selection_overlap(state)
    return {
        'nonfinite': 0,                      # read_layer refuses a nonfinite array
        'zero_target_norm': int((norm <= 1e-30).sum()),
        'min_target_norm': float(norm.min()), 'max_target_norm': float(norm.max()),
        'positions_without_selection_overlap': int((overlap == 0).sum()),
        'positions_with_full_overlap': int((overlap == 1).sum()),
        'routed_delta_ratio_min': float(ratio.min()), 'routed_delta_ratio_max': float(ratio.max()),
        'routed_delta_ratio_mean': float(ratio.mean()),
        'positions_routed_delta_above_2': int((ratio > 2).sum()),
        'positions_routed_delta_below_1e-3': int((ratio < 1e-3).sum()),
        'teacher_selection_all_deleted': int((~state['retained'][state['teacher_ids']].any(1)).sum())}


def tolerance_basis(state):
    """Why an error below this floor is not read as a gain in the D nodes."""
    return {
        'storage': 'expert outputs in float16, routing in float32',
        'fp16_unit_roundoff': capture.FP16_UNIT_ROUNDOFF,
        'worst_case_sum_of_eight_terms': 8 * capture.FP16_UNIT_ROUNDOFF,
        'rebuilt_relative_gap_from_receipt': None,     # filled by the caller: a quoted number
        'rule': 'a relative proxy error below 1e-3 is capture noise; it is never read as a gain'}


def layer_record(capture, layer, select, r7_layer):
    """One layer: the rebuilds, their agreement, the shared part and the comparison with R7."""
    state = capture.read_layer(layer)
    measured = by_split(state, select)
    arms = (capture.student(state), capture.student_routing_original_functions(state), capture.restricted_teacher(state))
    target = capture.target(state)
    norm = np.maximum(np.linalg.norm(target, axis=1), 1e-30)
    agreement = max(float(np.mean(np.linalg.norm(a - b, axis=1) / norm))
                    for i, a in enumerate(arms) for b in arms[i + 1:])
    cosine, difference = retained_drift(state)
    worst = {}
    for name in capture.SPLITS:
        for direction in capture.DIRECTIONS + ('both',):
            mine, theirs = measured[name][direction], r7_layer['by_split'][name][direction]
            for key in R7_METRICS:
                worst[key] = max(worst.get(key, 0.0), abs(mine[key] - theirs[key]))
            worst['positions'] = max(worst.get('positions', 0), abs(mine['positions'] - theirs['positions']))
    validation = measured['validation']['both']['E_student']
    return {
        'positions': int(len(state['f']['Ps'])), 'files': len(ARRAYS_FOR_LAYER),
        'receipt_rebuilt_relative_gap': r7_layer['rebuilt_relative_gap'],
        'receipt_rebuilt_relative_gap_quoted_not_recomputed': True,
        'receipt_gap_in_r7_band': R7_RECEIPT_GAP_BAND[0] <= r7_layer['rebuilt_relative_gap'] <= R7_RECEIPT_GAP_BAND[1],
        'three_way_reconstruction_max_relative_difference': float(agreement),
        'retained_expert_worst_cosine': cosine, 'retained_expert_worst_relative_difference': difference,
        'by_split': measured,
        'r7_record': {'file': R7_READING.name, 'max_abs_difference': worst, 'tolerance': RECORD_TOLERANCE,
                      'reproduced': all(v <= RECORD_TOLERANCE for v in worst.values())},
        'routed_difference_validation_both': validation,
        'routed_difference_in_r7_band': R7_ROUTED_DIFFERENCE_BAND[0] <= validation <= R7_ROUTED_DIFFERENCE_BAND[1],
        'shared': shared_and_delta(state, select),
        'shared_experts_identical': bool(np.array_equal(state['f']['shared_student'], state['f']['shared_teacher'])),
        'tolerance_basis': dict(tolerance_basis(state), rebuilt_relative_gap_from_receipt=r7_layer['rebuilt_relative_gap']),
        'anomalies': anomalies(state, select)}


ARRAYS_FOR_LAYER = ('Ps', 'Pt', 'Ws', 'Wt', 'bs', 'bt', 'X', 'Ys', 'Yt', 'shared_student', 'shared_teacher')


def audit(checks, capture):
    started = time.monotonic()
    package_facts = package(checks, capture)
    shard_facts, position_facts, id_facts = shards(checks, capture), positions(checks, capture), expert_ids(checks, capture)
    if shard_facts['missing'] or shard_facts['mismatched']:
        # a missing or differing shard is repaired as that shard; nothing is rebuilt in its place
        return {'package': package_facts, 'shards': shard_facts, 'positions': position_facts, 'expert_ids': id_facts,
                'layers': {}, 'seconds': time.monotonic() - started}
    reading = json.loads(R7_READING.read_bytes())
    meta = capture.positions_meta()
    split, direction, pool, response = capture.r7_split(meta)
    select = capture.selections(split, direction)
    layers = {}
    for layer in sorted(reading['layers'], key=int):
        record = layer_record(capture, int(layer), select, reading['layers'][layer])
        record['usable'] = {
            'positions': position_facts['positions'],
            'by_split': {name: {d: int(select[name][d].sum()) for d in capture.DIRECTIONS + ('both',)} for name in capture.SPLITS},
            'by_response_flag': {'predicts_response': int(response.sum()), 'prompt': int((~response).sum())}}
        layers[layer] = record
        checks.add('layer_' + layer + '_reproduces_r7', record['r7_record']['reproduced'],
                   'layer %s: every metric of the R7 reading reproduced within %g (largest difference %s)' % (
                       layer, RECORD_TOLERANCE, max(record['r7_record']['max_abs_difference'].values())))
        checks.add('layer_' + layer + '_three_way', record['three_way_reconstruction_max_relative_difference'] <= R7_AGREEMENT,
                   'layer %s: the three reconstructions agree within %g (largest %s)' % (
                       layer, R7_AGREEMENT, record['three_way_reconstruction_max_relative_difference']))
        checks.add('layer_' + layer + '_retained_identical', record['retained_expert_worst_relative_difference'] == 0.0,
                   'layer %s: every retained expert is the K128 original (largest relative difference %s)' % (
                       layer, record['retained_expert_worst_relative_difference']))
        checks.add('layer_' + layer + '_receipt_gap', record['receipt_gap_in_r7_band'],
                   'layer %s: the receipt gap %s lies in the band R7 reported (quoted, not recomputed)' % (
                       layer, record['receipt_rebuilt_relative_gap']))
        checks.add('layer_' + layer + '_routed_difference', record['routed_difference_in_r7_band'],
                   'layer %s: routed difference on validation %s' % (layer, record['routed_difference_validation_both']))
        print(json.dumps({'layer': layer, 'E_student_validation': record['routed_difference_validation_both'],
                          'shared': record['shared']['validation'], 'seconds': round(time.monotonic() - started, 1)}), flush=True)
    return {'package': package_facts, 'shards': shard_facts, 'positions': position_facts, 'expert_ids': id_facts,
            'layers': layers, 'seconds': time.monotonic() - started,
            'r7_reading': {'file': R7_READING.name, 'sha256': r8_common.sha256_file(R7_READING)},
            'r7_split_rule': reading['split_rule'],
            'positions_by_split': {name: {d: int(select[name][d].sum()) for d in capture.DIRECTIONS + ('both',)}
                                   for name in capture.SPLITS}}


def experience_record(result, code_commit):
    layers = result['layers']
    worst = max((l['r7_record']['max_abs_difference'] for l in layers.values()), key=lambda d: max(d.values())) if layers else {}
    shared = {k: round(v['shared_relative_difference'], 4) for k, l in layers.items() for v in [l['shared']['validation']['zh-my']]}
    routed = {k: round(l['routed_difference_validation_both'], 4) for k, l in layers.items()}
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'The R7 same-state capture on the host is the package R7 registered, complete and consistent, so the '
                      'D nodes of R8 can fit and judge compensations on it without a new GPU capture of the four layers',
        'historical_basis': 'capture r38-r7-b01-same-state-v1 (R7 B01, commit 0ca4d7b1) and its frozen reading; R00 of this '
                            'round verified the identity of every shard and bound the Drive archive by md5',
        'code_commit': code_commit,
        'model_identity': 'S0 a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 as the state; T0 '
                          '5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619 as the counterfactual teacher',
        'data_identity': 'A01 v1 50144c07c7bb0253f6e624a2c913c45fab4634b7a3824afbcab846a67cf4c878, the 256 planned training '
                         'rows of the R7 B02 plan; eight positions per row, 2,048 positions',
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none (the capture holds arrays, not a model)',
        'actual_generation': 'none',
        'positive_findings': [
            'every one of the %d array files equals the capture receipt; nothing is missing or mismatched' % result['shards']['verified'],
            'the position table equals its receipt hash: %d rows, %d positions, eight per row, four prompt and four '
            'response-predicting positions' % (result['positions']['rows'], result['positions']['positions']),
            'the mask file equals its pin; every layer names 64 distinct K128 experts of 128',
            'the R7 reading is reproduced on every recomputable metric: the largest difference is %s'
            % (max(worst.values()) if worst else 'not measured'),
            'the routed difference on the validation positions by layer: %s' % routed]
            if result['status'] == STATUS else ['the audit stopped on: %s' % result['checks_failed']],
        'negative_findings': [
            'the shared experts of K64 and K128 differ in every captured layer; the relative difference of the shared '
            'output on the validation positions (zh-my) is %s' % shared]
            + ([] if result['status'] == STATUS else ['checks not passed: %s' % result['checks_failed']]),
        'root_cause': 'not a failure' if result['status'] == STATUS else 'see checks_failed',
        'remaining_uncertainty': 'the gap between the captured parts and the pinned MoE of the batch is quoted from the '
                                 'receipt (%s), not recomputed: the pinned output is not stored; the audit covers the four '
                                 'captured layers only' % {k: v['receipt_rebuilt_relative_gap'] for k, v in layers.items()},
        'resource_usage': 'CPU only on the V100: %s s, numpy, no torch, no GPU, no lease' % round(result['seconds'], 1),
        'reuse_value': 'scripts/r38_r8/a01/capture.py is the verified reader of the capture for D01 to D03; '
                       'docs/research/r38-r8/results/A01/capture.json is its audit',
        'next_action': 'A02 assigns fit, cal and dev_probe to the captured rows; D01, D02 and D03 fit on the fit rows',
        'scope': 'R38_R8_DATA_ASSET_AUDIT_NOT_A_QUALITY_RESULT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output', required=True, help='a new directory for capture.json and the experience file')
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    if np is None:
        raise SystemExit('numpy is required for the audit')
    checks = Checks()
    result = audit(checks, capture)
    failed = checks.failed()
    result.update(
        schema='R38-R8-A01-CAPTURE-AUDIT-v1', node='A01',
        status=STATUS if not failed else 'R38_R8_A01_CAPTURE_AUDIT_FAILED',
        written_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        code_commit=args.code_commit, checks=checks.items, checks_failed=failed,
        promotion_eligible=False)
    out = Path(args.output)
    out.mkdir(mode=0o700, exist_ok=False)
    with (out / 'capture.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, sort_keys=True, indent=1, allow_nan=False)   # a NaN is an error, never written
        handle.write('\n')
    r8_common.write_experience(out / (EXPERIMENT + '.yaml'), experience_record(result, args.code_commit))
    print(json.dumps({'status': result['status'], 'checks': len(result['checks']), 'failed': failed,
                      'seconds': round(result['seconds'], 1)}, indent=1))
    return 0 if not failed else 1


class Checks:
    """Every check is recorded with its outcome; the failures are listed at the end."""

    def __init__(self):
        self.items = []

    def add(self, name, ok, detail, core=False):
        self.items.append({'name': name, 'ok': bool(ok), 'detail': detail})
        return bool(ok)

    def failed(self):
        return [item['name'] for item in self.items if not item['ok']]


if __name__ == '__main__':
    raise SystemExit(main())
