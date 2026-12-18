"""R38-R8 R00: lock the baseline and the rules of the round. CPU, standard library only.

  python3 scripts/r38_r8/r00/baseline.py --readback host.json --base PLANNING_COMMIT [--code-commit SHA]

`host.json` is the document of `host_readback.py`. Every frozen input of the plan is compared
with what the host actually holds: a disagreement on a core identity (the plan commit, the
student model, the dataset, the panels or the capture) stops the record and nothing is
written. A missing or differing asset of one branch is flagged in `branch_assets` and freezes
only the operation that needs it (R8 README: isolate what conflicts, advance the rest).
Historical results are registered as history; they promote nothing. The record is
`docs/research/r38-r8/results/R00/baseline.json` with its experience file beside it.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[0], HERE.parents[2] / 'docs' / 'research' / 'r38-r8'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

import check_dag  # noqa: E402  the plan validator of the round

REPO = r8_common.REPO
PLAN = REPO / 'docs/research/r38-r8/task-dag.json'
README = REPO / 'docs/research/r38-r8/README.md'
R7 = REPO / 'docs/research/r38-r7'
STATUS = 'R00_BASELINE_LOCKED'
EXPERIMENT = 'r38-r8-r00-baseline-20261218'
# (path under docs/research, key): R7 records whose identity the host readback must reproduce.
IN_TREE = (('r38-r7/a01/manifest-v1.json', 'train_sha256', ('dataset', 'train_file', 'sha256')),
           ('r38-r7/a03/preflight-v1.json', 'panel_sha256', ('panels', 'panel_file', 'sha256')))
# The R7 records R8 quotes; hashed so that a later reader can tell which version was read.
QUOTED = ('r38-r7/MT_PRUNING_R38_R7_ACTUAL_RESEARCH_RESULT.yaml', 'r38-r7/README.md', 'r38-r7/a03/baselines-v3-20261218.json',
          'r38-r7/a01/manifest-v1.json', 'r38-r7/a03/preflight-v1.json', 'r38-r7/a03/manifest-v1.json',
          'r38-r7/b01/same-state-v1-20261218.json', 'r38-r7/b01/same-state-directional-v1-20261218.json',
          'r38-r7/r00/history-index.yaml', 'r38-r7/a03/kvcheck-v2.json')
CORE = ('plan_commit', 'student_model', 'dataset', 'panels', 'capture')
ARCHIVE = {'path': 'gdrive:MT-Pruning/R38-R7/B01-capture-v1/r38-r7-b01-capture-v1-raw.tar.zst',
           'sha256': '4905cec659516611d000b922630cf7659a981f38289763adb2356301f8433ac0',
           'md5': '0333bec168bcd799cc721a7603d70479', 'bytes': 6045514304}


def sha256_file(path):
    return r8_common.sha256_file(path)


def load(path):
    return json.loads(Path(path).read_bytes())


def tree_sha256(path):
    """SHA-256 of a text file as the repository stores it (LF): the readback ran on Linux and a
    Windows checkout with autocrlf must compare equal."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def git(*arguments):
    return subprocess.run(['git', '-C', str(REPO)] + list(arguments), capture_output=True, text=True,
                          check=True).stdout.strip()


def read_field(document, path):
    for key in path:
        document = document[key]
    return document


class Checks:
    """Every check is recorded; a failed core check is raised at the end, after all were run."""

    def __init__(self):
        self.items = []

    def add(self, name, ok, detail, core=False):
        self.items.append({'name': name, 'ok': bool(ok), 'core': core, 'detail': detail})
        return bool(ok)

    def failed_core(self):
        return [item['name'] for item in self.items if item['core'] and not item['ok']]

    def failed(self):
        return [item['name'] for item in self.items if not item['ok']]


def plan_facts(checks, base):
    """The plan as frozen, and the code it was cut from: the planning commit `base` named by the
    handoff has the R7 baseline as its parent and is an ancestor of the working HEAD."""
    plan = load(PLAN)
    index, order = check_dag.validate(plan)
    checks.add('dag_static_check', len(index) == 20 and sum(len(n['after_terminal']) for n in index.values()) == 34,
               'check_dag.validate: 20 nodes, 34 edges, one root R00, one sink Z01', core=True)
    head, parent = git('rev-parse', 'HEAD'), git('rev-parse', base + '~1')
    ancestor = subprocess.run(['git', '-C', str(REPO), 'merge-base', '--is-ancestor', base, 'HEAD']).returncode == 0
    ok = parent == plan['source_sha'] and ancestor
    checks.add('plan_commit', ok, 'the planning commit %s has the R7 baseline %s as its parent and is an ancestor of HEAD %s'
               % (base, plan['source_sha'], head), core=True)
    return {
        'id': plan['id'], 'version': plan['version'], 'kind': plan['kind'], 'parent_issue': plan['parent_issue'],
        'resource_issue': plan['resource_issue'], 'source_branch': plan['source_branch'], 'source_sha': plan['source_sha'],
        'standard_revision': plan['standard_revision'], 'sha256': tree_sha256(PLAN), 'readme_sha256': tree_sha256(README),
        'check_dag_sha256': tree_sha256(REPO / 'docs/research/r38-r8/check_dag.py'),
        'nodes': [{'id': k, 'resource': index[k]['resource'], 'review': index[k]['review'], 'run_if': index[k]['run_if'],
                   'after_terminal': index[k]['after_terminal'], 'artifact': index[k]['artifact']} for k in order],
        'edges': sum(len(n['after_terminal']) for n in index.values()), 'topological_order': list(order),
        'planning_commit': base, 'r7_baseline_commit': plan['source_sha'],
        'worktree_branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
        'uncommitted_paths_at_r00': [line[3:] for line in git('status', '--porcelain').splitlines()]}


def code_facts(checks, readback, base):
    """The standard pin and the state of the tree. A queue deploys `docs scripts tests` as an
    archive without `.dev-standard`; there the pin is read from the plan and the record says so.
    Text hashes are those of the repository form (LF), whatever the checkout holds."""
    version_file, overrides_file = REPO / '.dev-standard/VERSION', REPO / '.dev-standard/PROJECT_OVERRIDES.md'
    pinned = load(PLAN)['standard_revision']
    if version_file.is_file():
        version = dict(line.split('=', 1) for line in version_file.read_text().splitlines() if '=' in line)
        source = '.dev-standard/VERSION of the tree'
    else:
        version = {'revision': pinned, 'version': None, 'repository': None}
        source = 'the plan (this tree is an archive deployment without .dev-standard)'
    checks.add('standard_pin', version.get('revision') == '933c4fd3e0e1b9f1a73ed6a9b552077baaf5376c' == pinned,
               '%s %s at %s, read from %s' % (version.get('repository'), version.get('version'),
                                              version.get('revision'), source))
    head = git('rev-parse', 'HEAD')
    uncommitted = [line[3:] for line in git('status', '--porcelain').splitlines()]
    foreign = [p for p in uncommitted if not p.startswith(('scripts/r38_r8/', 'tests/r38_r8/', 'docs/research/r38-r8/results/'))]
    checks.add('worktree_changes_are_r8_only', not foreign, 'paths outside the R8 scope: %s' % foreign)
    return {
        'head_commit': head, 'head_tree': git('rev-parse', 'HEAD^{tree}'), 'planning_commit': base,
        'commits_since_the_plan': int(git('rev-list', '--count', base + '..HEAD')),
        'standard': {'repository': version.get('repository'), 'version': version.get('version'),
                     'revision': version.get('revision'), 'read_from': source},
        'overrides_sha256': tree_sha256(overrides_file) if overrides_file.is_file() else None,
        'overrides_describe': ('R38-R3 active research (the R8 README names this: R00 binds the R7 assets per node instead '
                               'of deriving authority from the R3 text)' if overrides_file.is_file() else
                               'not in this tree (archive deployment); read at the workstation: R38-R3 active research'),
        'retained_holds': ['#95 live HOLD: zero expansion of data authority', '#27 shared V100 lease protocol',
                           'no merge, no release, no replay, no relaxed gate'],
        'readback_script_sha256': readback.get('readback_source_sha256'),
        'readback_script_matches_tree': readback.get('readback_source_sha256') == tree_sha256(HERE / 'host_readback.py'),
        'quoted_r7_records': {name: tree_sha256(REPO / 'docs/research' / name) for name in QUOTED},
        'remote_plan_branch': 'research/r38-r8-plan at the planning commit when the worktree was cut (Issue #150)'}


def input_checks(checks, plan, readback):
    """The frozen inputs against the host, one entry per input with its basis."""
    inputs = plan['inputs']
    out = {}
    for name, model in (('S0_K64', inputs['S0_K64']), ('T0_native_K128', inputs['T0_native_K128']),
                         ('T1_native_K96_swap8', inputs['T1_native_K96_swap8'])):
        seen = readback['models'].get(name) or {}
        ok = bool(seen.get('exists')) and seen.get('sha256') == model['model_sha256'] and (
            'bytes' not in model or seen.get('bytes') == model['bytes'])
        out[name] = {'expected': model, 'observed': {k: seen.get(k) for k in ('path', 'bytes', 'sha256', 'exists')},
                     'verified': ok, 'basis': 'SHA-256 and size recomputed on the host by host_readback.py'}
        checks.add('model_' + name, ok, '%s: %s' % (name, 'sha256 and bytes equal the plan' if ok else seen), core=name == 'S0_K64')
    s1 = inputs['S1_K64_with_B01_at_128']
    seen = readback.get('checkpoint_S1') or {}
    ok = bool(seen.get('exists')) and seen.get('sha256') == s1['checkpoint_sha256'] and seen.get('bytes') == 1632560
    out['S1_K64_with_B01_at_128'] = {'expected': s1, 'observed': seen, 'verified': ok,
                                     'basis': 'SHA-256 recomputed on the host; 1,632,560 bytes'}
    checks.add('checkpoint_S1', ok, 'B01@128: %s' % ('sha256 and bytes equal the plan' if ok else seen))
    out['capture_sha256'] = {'expected': {'archive': ARCHIVE}, 'observed': readback.get('drive_archive'),
                             'verified': False, 'basis': 'the archive is a Drive object; see archive_binding'}
    return out


def capture_facts(checks, readback, inputs_out):
    capture = readback.get('capture') or {}
    files_ok = bool(capture.get('exists')) and capture.get('all_layers_match_receipt') is True
    checks.add('capture_files', files_ok, 'every array of layers %s equals its worker receipt' % sorted(capture.get('layers', {})),
               core=True)
    chain_ok = capture.get('chain_status') == 'CHAIN_TERMINAL' and capture.get('worker_receipt_matches_chain') is True
    checks.add('capture_chain', chain_ok, 'r38-r7-b01-same-state-v1: %s, worker receipt matches the chain receipt: %s' % (
        capture.get('chain_status'), capture.get('worker_receipt_matches_chain')))
    positions_ok = bool((capture.get('positions_file') or {}).get('matches_receipt')) and capture.get('rows') == 256 \
        and capture.get('positions') == 2048
    checks.add('capture_positions', positions_ok, 'positions.json equals its receipt hash; %s rows, %s positions, %s per row' % (
        capture.get('rows'), capture.get('positions'), capture.get('per_row')))
    dataset_ok = capture.get('dataset_sha256') == readback['dataset'].get('train_sha256_in_manifest')
    checks.add('capture_dataset_binding', dataset_ok, 'the capture names the A01 v1 training hash %s' % capture.get('dataset_sha256'))
    mask_ok = bool((readback.get('mask') or {}).get('exists')) and readback['mask'].get('sha256') == capture.get('mask_sha256')
    checks.add('capture_mask', mask_ok, 'mask-robust64.json %s equals the mask the capture recorded' % readback.get('mask', {}).get('sha256'))
    drive = readback.get('drive_archive') or {}
    hashes = drive.get('hashes') or {}
    listed_md5 = hashes.get('md5') or hashes.get('MD5')
    archive = {
        'registered': ARCHIVE, 'drive_listing': drive,
        'binding': ('the remote object has the md5 R7 recorded beside the plan sha256'
                    if listed_md5 == ARCHIVE['md5'] else 'not bound: no remote md5 equal to the R7 record'),
        'verified_here': False,
        'note': 'the plan sha256 is that of the Drive archive; the shards on the host are verified against the capture '
                'receipt. The archive itself is not downloaded or re-hashed by R00'}
    inputs_out['capture_sha256'].update(observed=drive, binding=archive['binding'])
    checks.add('capture_archive_md5', listed_md5 == ARCHIVE['md5'], archive['binding'])
    layers = {}
    for layer, facts in (capture.get('layers') or {}).items():
        layers[layer] = {k: facts[k] for k in ('positions', 'rebuilt_relative_gap', 'shared_experts_identical',
                                               'student_kinds', 'teacher_kinds', 'teacher_shared_kinds', 'all_files_match_receipt')}
        layers[layer]['retained_expert_ids_sha256'] = hashlib.sha256(
            json.dumps(facts['retained_expert_ids']).encode()).hexdigest()
        layers[layer]['files'] = {name: {'sha256': f.get('sha256'), 'bytes': f.get('bytes'), 'header': f.get('header')}
                                  for name, f in facts['files'].items()}
    return {'directory': capture.get('directory'), 'batch': 'r38-r7-b01-same-state-v1',
            'source_commit': capture.get('source_commit'), 'chain_status': capture.get('chain_status'),
            'worker_receipt_sha256': (capture.get('worker_receipt') or {}).get('sha256'),
            'rows': capture.get('rows'), 'positions': capture.get('positions'), 'per_row': capture.get('per_row'),
            'positions_per_row': capture.get('positions_per_row'),
            'position_rows_by_direction': capture.get('position_rows_by_direction'),
            'position_rows_by_pool': capture.get('position_rows_by_pool'),
            'dataset_sha256': capture.get('dataset_sha256'), 'mask_sha256': capture.get('mask_sha256'),
            'teacher_sha256': capture.get('teacher_sha256'), 'model_sha256': capture.get('model_sha256'), 'layers': layers,
            'archive': archive}


def data_checks(checks, readback):
    dataset, panels = readback.get('dataset') or {}, readback.get('panels') or {}
    tree_train = load(R7 / 'a01/manifest-v1.json')['train_sha256']
    tree_panel = load(R7 / 'a03/preflight-v1.json')['panel_sha256']
    train_ok = bool(dataset.get('train_matches_manifest')) and dataset.get('train_sha256_in_manifest') == tree_train \
        and dataset.get('rows') == 600 and dataset.get('supervised_tokens') == {'my-zh': 8837, 'zh-my': 76785}
    checks.add('dataset', train_ok, 'A01 v1: train.json equals its manifest and the in-tree manifest; %s rows, %s pairs, '
               'supervised tokens %s' % (dataset.get('rows'), dataset.get('pairs'), dataset.get('supervised_tokens')), core=True)
    screen = sorted(r['token_record_sha256'] for r in load(R7 / 'a03/manifest-v1.json')['rows'] if r['screen'])
    panel_ok = bool(panels.get('panel_matches_preflight')) and panels.get('panel_sha256_in_preflight') == tree_panel \
        and panels.get('rows') == 192 and panels.get('screen_rows') == 64 and panels.get('screen_token_records') == screen \
        and panels.get('train_allowed_rows') == 0
    checks.add('panels', panel_ok, 'A03 v1: panels.json equals its preflight and the in-tree preflight; %s rows, SCREEN-64 '
               'identical to the in-tree manifest, %s rows train-allowed' % (
                   panels.get('rows'), panels.get('train_allowed_rows')), core=True)
    return {
        'training_dataset': {k: dataset.get(k) for k in (
            'status', 'train_sha256_in_manifest', 'rows', 'rows_by_direction', 'pairs', 'semantic_families', 'pools',
            'supervised_tokens', 'max_sequence', 'distinct_token_records', 'not_read')},
        'development_panels': {k: panels.get(k) for k in (
            'status', 'panel_sha256_in_preflight', 'labels_sha256', 'rows', 'screen_rows', 'rows_by_panel_direction',
            'screen_by_direction', 'families', 'max_prompt_plus_cap')}}


def host_state(readback):
    lease = readback.get('lease_and_gpu') or {}
    return {
        'host': readback.get('host'), 'observed_at_utc': readback.get('observed_at_utc'),
        'lease': {k: (lease.get('lease') or {}).get(k) for k in (
            'lease', 'locks_all_free', 'gpu_used_mib', 'gpu_compute_apps', 'mt_active_units', 'mt_procs', 'load1', 'free_bytes')},
        'gpu': lease.get('gpu'), 'gpu_compute_apps': lease.get('gpu_compute_apps'),
        'units': lease.get('units_matching_lease_pattern_or_r38'), 'processes': lease.get('processes'),
        'storage': readback.get('storage'), 'pythons': readback.get('pythons'),
        'r7_batches': readback.get('r7_batches'), 'native': readback.get('native'),
        'readback_seconds': readback.get('seconds'), 'no_model_loaded': readback.get('no_model_loaded')}


ROLES = {
    'fit': 'rows of the A01 v1 dataset that A02 assigns to fit; the only rows a model, a map or an index is fitted on',
    'cal': 'rows that A02 assigns to cal; loss normalisation, direction weights, hyper-parameters, thresholds and '
           'checkpoint choice are fixed on fit and cal only',
    'dev_probe': 'rows that A02 assigns to dev_probe, in semantic families none of fit or cal holds; read only by a '
                 'registered candidate and never used to choose anything',
    'development': 'A03 v1 panels: SCREEN-64 and the 192 rows that contain it; never trained, indexed or selected on',
    'diagnostic': 'an isolated training-domain group of fit rows for the free generation of B02',
    'independent': 'for Q01 only: a new sealed research set, qualified for the purpose and without overlap; invisible '
                   'before Q01; no qualified set leaves Q01 BLOCKED and nothing flows back into tuning',
    'teacher': 'T0, the frozen native K128: a quality reference and the source of same-state counterfactual targets; '
               'its own trajectory is a diagnostic, never a deployable asset',
    'prohibited': ['holdout rows', 'F01 samples, answers and feedback', 'Native200', '#13 FINAL_NEW', '#95 HOLD data',
                   'paid APIs', 'development text for training, index building or memory selection']}

DECODING = {
    'torch': 'full-prefix greedy generation, one arm and at most one row set per lease (about 0.66 tokens per second); '
             'the cached decoder is not admitted for R7 torch outputs (A03 kvcheck v2: KV_CACHE_DIVERGENCE_DO_NOT_USE)',
    'native': 'the frozen greedy protocol of the A03 arm under the native runtime of each arm; S0 natively is the S0 '
              'file under the flex runtime of T1 (N0 of R7 B03)',
    'pairing': 'a candidate is compared with controls produced by the runtime of the candidate; a native output is never '
               'paired with a torch output and a cached output never with a full-prefix output; speed is compared on one '
               'machine under one load',
    'research_runtime_of_S0': 'torch full-prefix path'}

GATES = {
    'rule': 'R7-GATE-v1 for the screen and the full panel, unchanged; the R8 README adds selection, independent and '
            'deployment steps. No threshold changes after a result is seen',
    'screen_64': {'paired_chrfpp': '>= 0 in both directions against the matched control',
                  'new_major_total_max': 1, 'on_failure': 'closed as negative at screen',
                  'strategy_rule': 'two consecutive valid screen failures of one strategy close the strategy'},
    'full_192': {'paired_chrfpp': '>= 0 in both directions', 'correct_share_delta': '>= 0 in both directions',
                 'new_major_total': 0, 'net_recoveries_min': 1,
                 'capped_or_truncated': 'not more in either direction',
                 'identity_rule': 'when the 64 screened rows are identical, only the remaining 128 rows are generated'},
    'X01': 'a candidate must pass the full gate against S0 and carry a matched ablation of its mechanism; one candidate '
           'passes through; several: one complementary combination at most, the best single kept when it fails; choice by '
           'net recoveries, the gain of the weaker direction, total bytes',
    'Q01': 'one frozen candidate and its hash on a new independent set against S0 and T0; the full gate against S0, the '
           'gap to T0 and the retention groups reported; beating S0 and reaching K128 are separate verdicts; no data is BLOCKED',
    'Q02': {'physical_experts_per_layer_max': 64, 'delivery_bytes_max': 11294002976, 'vram_max_gib': 16,
            'throughput_ratio_to_fusion_min': 0.95, 'prompt_processing_ratio_to_fusion_max': 1.10,
            'rule': 'same machine and load, PP unit stated, throughput converted first; the stricter existing project '
                    'gate applies; a changed export is a new candidate'},
    'reporting': 'per direction chrF++, correct/minor/major transitions, net recoveries, naturalness, numbers and '
                 'entities, negation and roles, omissions, truncation; 1,000-resample paired bootstrap over semantic '
                 'families with 95 percent intervals; the gap to T0 for every candidate'}


def stop_rules():
    return [
        'after_terminal: a node starts only when every upstream node of the round is terminal (PASS, COMPLETE_NEGATIVE, '
        'SKIPPED_CONDITION, BLOCKED, FAILED_TECHNICAL); otherwise it waits',
        'run_if: all_pass needs every upstream PASS; any_pass one; expert needs A03 and B02 PASS and one of D01-D03 PASS '
        'with matching intervention evidence; loop needs B02 PASS, L01 measured and loop_signal_and_alignment',
        'a condition not met is SKIPPED_CONDITION with the direct cause, the blocked upstream and the recovery condition; '
        'a technical failure is FAILED_TECHNICAL; missing evidence is BLOCKED; only a valid experiment that negates the '
        'hypothesis is COMPLETE_NEGATIVE',
        'a failed identity CHAIN_FAILED_NO_REPLAY is never reused; after a fix only the affected node reopens and its old '
        'downstream conclusions are void',
        'two consecutive screen failures close one strategy; the best checkpoint is never overwritten',
        'the GPU is taken only under the #27 shared lease, one bounded batch per lease, released after every batch; no '
        'preemption of other tasks; aliyun-sg is a jump host or a temporary build only',
        'forbidden: protected data, paid APIs, replay of closed experiments, relaxed gates, direct merge, release, '
        'replacement of the retained model',
        'stop only when no advanceable work is left or outside help is needed; blocked work is never counted as completed']


HISTORY = {
    'promotion': 'none: an R7 result is history and an asset; it promotes no model, no gate and no authority',
    'closed_in_r7': ['B02: expert-level adapters F2, F3 and F4 fail the screen against F0; strategy closed by rule 5',
                     'B03: E1 and E2 fail the screen in zh-my', 'B04: the router bias B4 fails in both directions',
                     'N01, N02: negative on the full-prefix research path under the R6.1 rule',
                     'L01: closed for the round; no arm moves the output; L4@32 is a near-identical copy of its control',
                     'A02 runtime: the cached KV path is not qualified for memory arms or for R7 torch outputs'],
    'do_not_repeat': ['longer ALT110 attention-adapter training', 'uniform sampling and curriculum schedules on the same '
                      'rows', 'distillation from incomplete teacher probabilities', 'the existing margin and DPO recipes',
                      'the R37.1 donor-withdrawal configuration', 'the fixed single-layer rank-4/layer-23 loop',
                      'the R6.1 h2-based recurrent correction', 'unconditional N-gram/HIER strength sweeps',
                      'the twelve ALT-derived lexical hints', 'expert replacement by activation correlation alone',
                      'a closed recipe rerun or retried with another seed'],
    'retained_model': 'K64 with the R5 attention adapter B01@128 stays the frozen best model; on the R7 screening rows it '
                      'shows no advantage over the un-tuned K64 and R8 does not re-decide that adoption',
    'r7_measurements_r8_starts_from': {'S0_minus_T0_paired_chrfpp': {'my-zh': 1.2353, 'zh-my': -2.2187},
                                      'correct_rows_of_32': {'S0': {'my-zh': 25, 'zh-my': 21}, 'T0': {'my-zh': 32, 'zh-my': 26}},
                                      'same_state_routed_error': {'3': 0.4212, '8': 0.3876, '15': 0.4188, '31': 0.3793}},
    'history_index': 'docs/research/r38-r7/r00/history-index.yaml'}


def branch_assets(readback, capture):
    """What each branch of the round can use, flagged separately: present, to make, or absent."""
    pythons = readback.get('pythons') or {}
    gpu_python = (pythons.get('gpu_worker') or {})
    flex = ((readback.get('native') or {}).get('T1_native_K96_swap8__flex_runtime_of_the_A03_arm') or {})
    return {
        'A': [
            {'asset': 'same-state capture of layers 3, 8, 15, 31 (2048 positions)', 'state': 'PRESENT' if capture.get(
                'chain_status') == 'CHAIN_TERMINAL' and all(l['all_files_match_receipt'] for l in capture['layers'].values())
             else 'ABSENT', 'basis': 'every array equals the capture receipt'},
            {'asset': 'Drive archive of the capture', 'state': 'BOUND_BY_MD5' if capture['archive']['binding'].startswith('the remote')
             else 'NOT_BOUND', 'basis': capture['archive']['binding']}],
        'D': [
            {'asset': 'fit, cal and dev_probe lists', 'state': 'TO_MAKE', 'node': 'A02'},
            {'asset': 'CPU numpy for the offline fits', 'state': 'PRESENT' if (pythons.get('cpu_torch') or {}).get('numpy')
             else 'UNKNOWN', 'basis': pythons.get('cpu_torch')},
            {'asset': 'R32-style linear compensation anchor', 'state': 'HISTORY', 'basis': 'history-index.yaml; read by D01 '
             'before it registers its anchors'}],
        'B': [
            {'asset': 'four-layer statistics of R7', 'state': 'PRESENT', 'basis': 'the same capture'},
            {'asset': 'the other 43 MoE layers', 'state': 'TO_CAPTURE', 'node': 'B01'},
            {'asset': 'per-layer teacher tensors streamed to the GPU beside K64', 'state': 'REUSABLE', 'basis':
             'scripts/r38_r7/b01/same_state_worker.py loads one teacher layer at a time'}],
        'P': [
            {'asset': 'native K64 under the flex runtime', 'state': 'PRESENT' if (flex.get('binary') or {}).get('exists')
             else 'ABSENT', 'basis': flex.get('binary')},
            {'asset': 'a switchable post-MoE compensation interface in the native runtime', 'state': 'UNKNOWN_UNTIL_P01',
             'basis': 'no R7 record qualifies a native hook; P01 reuses the native K64 and decides whether a patch is needed'},
            {'asset': 'native teacher runtime (T0)', 'state': 'PRESENT' if ((readback.get('native') or {}).get(
                'T0_native_K128') or {}).get('binary', {}).get('exists') else 'ABSENT'}],
        'N': [
            {'asset': 'R6.1 grapheme and memory modules', 'state': 'REUSABLE', 'basis': 'scripts/r38_r6_1/grapheme_memory.py, '
             'memory_runtime.py, memory_policy.py'},
            {'asset': 'a new index from fit rows only', 'state': 'TO_MAKE', 'node': 'N01'},
            {'asset': 'the old M02 index (fitted on 12 rows)', 'state': 'HISTORY_NOT_REUSED', 'basis': 'R7 N01/N02 negative'}],
        'L': [
            {'asset': 'W15_16 loop runtime and its controls', 'state': 'REUSABLE', 'basis': 'scripts/r38_r7/l01/'},
            {'asset': 'L5, the compute-matched non-recurrent control', 'state': 'TO_REGISTER', 'node': 'L01'},
            {'asset': 'a verified teacher-state cache', 'state': 'ABSENT', 'basis': 'no R7 batch produced one; L02 needs its own '
             'teacher-state identity and alignment check'}],
        'Q': [
            {'asset': 'an independent research set for Q01', 'state': 'NOT_SEALED_AT_R00', 'basis': 'affects only the '
             'independent verdict of Q01; nothing else waits for it'},
            {'asset': 'native runtimes and the frozen protocol for Q02', 'state': 'PRESENT' if (readback.get('native') or {})
             .get('protocol', {}).get('exists') else 'UNKNOWN'}],
        'runtime': [
            {'asset': 'GPU worker python', 'state': 'PRESENT' if gpu_python.get('version') else 'ABSENT', 'basis': gpu_python},
            {'asset': 'shared V100 lease tool', 'state': 'PRESENT' if isinstance(
                (readback.get('lease_and_gpu') or {}).get('lease'), dict) else 'UNKNOWN'}]}


def isolate(readback, capture):
    """Operations frozen by an asset that is missing or differs, each with its recovery condition."""
    frozen = []
    models = readback.get('models') or {}
    for name in ('T0_native_K128', 'T1_native_K96_swap8'):
        seen = models.get(name) or {}
        if not seen.get('sha256'):
            frozen.append({'asset': name, 'frozen': 'every teacher and native-reference operation',
                           'recovery': 'restore the pinned file (plan inputs) and rerun the readback'})
    drive = readback.get('drive_archive') or {}
    if drive.get('status') != 'ARCHIVE_LISTED':
        frozen.append({'asset': 'capture archive on Drive', 'frozen': 'nothing in this round reads the archive; the host '
                       'shards are the working copy', 'recovery': 'a remote listing with the R7 md5'})
    return frozen


def build(readback, base, code_commit):
    checks = Checks()
    plan = plan_facts(checks, base)
    code = code_facts(checks, readback, base)
    inputs = input_checks(checks, load(PLAN), readback)
    capture = capture_facts(checks, readback, inputs)
    data = data_checks(checks, readback)
    host = host_state(readback)
    for relative, key, path in IN_TREE:
        seen = read_field(readback, path)
        checks.add('in_tree_' + Path(relative).stem, load(REPO / 'docs/research' / relative)[key] == seen,
                   '%s: %s equals the host value %s' % (relative, key, str(seen)[:16]))
    lease = host['lease']
    checks.add('lease_free_at_readback', lease.get('lease') is None and lease.get('locks_all_free') in (1, True)
               and not lease.get('gpu_used_mib') and not lease.get('gpu_compute_apps') and not lease.get('mt_procs'),
               'at %s: lease %s, locks free %s, GPU MiB %s, apps %s, mt processes %s' % (
                   host['observed_at_utc'], lease.get('lease'), lease.get('locks_all_free'), lease.get('gpu_used_mib'),
                   lease.get('gpu_compute_apps'), lease.get('mt_procs')))
    r7_terminal = {name: (facts or {}).get('status') for name, facts in (readback.get('r7_batches') or {}).items()}
    checks.add('r7_batches_terminal', all(s == 'CHAIN_TERMINAL' for s in r7_terminal.values()), r7_terminal)
    frozen = isolate(readback, capture)
    failed = checks.failed_core()
    record = {
        'schema': 'R38-R8-R00-BASELINE-v1', 'node': 'R00', 'title': 'lock the R7 baseline and the R8 rules',
        'status': STATUS if not failed else 'R00_BASELINE_REFUSED',
        'written_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'code_commit': code_commit, 'plan': plan, 'code': code, 'inputs': inputs, 'capture': capture, 'data': data,
        'host_state': host, 'data_roles': ROLES, 'decoding': DECODING, 'evaluation_gates': GATES, 'stop_rules': stop_rules(),
        'history': HISTORY, 'branch_assets': branch_assets(readback, capture), 'isolated': frozen,
        'checks': checks.items, 'checks_failed': checks.failed(),
        'budget': {'gpu': 'one bounded batch per shared lease, at most 175 lease minutes each; SCREEN-64 costs about 110 '
                   'lease minutes per torch arm and the 192-row panel about 5.5 GPU hours per arm',
                   'cpu': 'analyses and fits on the V100 CPU under the system or the CPU-torch interpreter; no heavy job on '
                          'aliyun-sg'},
        'not_proven': [
            'the plan sha256 of the capture archive: only its md5 was compared with the R7 record; the shards on the host '
            'were verified against the capture receipt',
            'that any branch asset marked UNKNOWN, TO_MAKE, TO_CAPTURE or TO_REGISTER exists in a usable form; the node '
            'that needs it establishes that',
            'any translation quality: R00 reads identities and records, it runs no model'],
        'promotion_eligible': False}
    return record, failed


def experience_record(record, code_commit):
    capture_ok = all(c['ok'] for c in record['checks'] if c['name'].startswith('capture'))
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'The assets the R8 plan names are on the host in the state the plan assumes, so that every node '
                      'starts from one known baseline',
        'historical_basis': 'R38-R7 closed without a candidate (docs/research/r38-r7/MT_PRUNING_R38_R7_ACTUAL_RESEARCH_RESULT.yaml); '
                            'the R8 README asks R00 to bind the R7 assets per node because the project overrides still describe R3',
        'code_commit': '%s (host_readback.py and baseline.py); the record is added by the commit after it' % code_commit,
        'model_identity': 'S0 %s, T0 %s, T1 %s, B01@128 %s' % tuple(
            record['inputs'][k]['observed'].get('sha256')
            for k in ('S0_K64', 'T0_native_K128', 'T1_native_K96_swap8', 'S1_K64_with_B01_at_128')),
        'data_identity': 'A01 v1 %s; A03 v1 %s; capture of layers 3, 8, 15 and 31 on 256 rows and 2,048 positions' % (
            record['data']['training_dataset']['train_sha256_in_manifest'],
            record['data']['development_panels']['panel_sha256_in_preflight']),
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none trained; B01@128 verified by hash on the host',
        'actual_generation': 'none',
        'positive_findings': [c['detail'] for c in record['checks'] if c['ok']][:12],
        'negative_findings': (['checks not passed: %s' % record['checks_failed']] if record['checks_failed'] else
                              ['none at R00: no experiment ran']) + [
            'the project overrides still describe R3; R8 binds the R7 assets per node instead of deriving authority from them',
            'no verified teacher-state cache and no sealed independent research set exist at R00'],
        'root_cause': 'not a failure' if not record['checks_failed'] else 'see checks_failed',
        'remaining_uncertainty': '; '.join(record['not_proven']),
        'resource_usage': 'CPU only: one identity readback on the V100 (%s s, three model files hashed, no model loaded, no '
                          'GPU, no lease); the baseline is computed on the workstation' % record['host_state']['readback_seconds'],
        'reuse_value': 'docs/research/r38-r8/results/R00/baseline.json is the identity table of the round: every later node '
                       'cites it instead of re-hashing the models',
        'next_action': 'A01 audits the capture, A02 splits the rows and measures the direction gradients, A03 freezes the '
                       'evaluation protocol, P01 inspects the native runtime; all four start after this record',
        'scope': 'R38_R8_BASELINE_IDENTITY_NOT_A_QUALITY_RESULT'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--readback', required=True)
    parser.add_argument('--base', required=True, help='the planning commit the handoff names')
    parser.add_argument('--code-commit', default=None)
    args = parser.parse_args()
    readback = load(args.readback)
    if readback.get('schema') != 'R38-R8-R00-HOST-READBACK-v1':
        raise SystemExit('not a host readback of this round')
    record, failed = build(readback, args.base, args.code_commit or git('rev-parse', 'HEAD'))
    if failed:
        print(json.dumps({'status': record['status'], 'failed_core_checks': failed}, indent=1), file=sys.stderr)
        return 1
    path = r8_common.result_path('R00', 'baseline.json')
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, ensure_ascii=False)
        handle.write('\n')
    text = r8_common.write_experience(path.with_name('experience') / (EXPERIMENT + '.yaml'),
                                       experience_record(record, record['code_commit']))
    print(json.dumps({'status': record['status'], 'checks': len(record['checks']), 'failed': record['checks_failed'],
                      'isolated': record['isolated'], 'result': path.relative_to(REPO).as_posix(),
                      'result_sha256': sha256_file(path)}, indent=1))
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
