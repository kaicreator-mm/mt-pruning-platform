"""R00: bind the baseline, the resources and the data roles of the batch. CPU, standard library only.

  python -I -B scripts/r39_specialization/r00_bind.py [--v100 cc@192.168.100.200|local]
                                                     [--ads-mirror PATH] [--ads-remote URL] [--out NAME]

Writes docs/research/r39-specialization/results/R00/<out> once. What a command can read is read
when the node runs (the remote tips, the worktree, the Task Pack, the DAG check, the V100); what
only a document states is cited by its identity (comment id, commit, file), never retyped as a
fact of this run. The node starts no task: it records, per model and per source, what this batch
may use, what stays isolated, and what is still undecided. The code is committed before the node
runs, so the receipt names the commit it ran at and the working tree carries no tracked change.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402

NODE = 'R00'
PLANNING_COMMIT = '6df1fa212649d793ca30db6ca56ddadeb218a556'
INTEGRATION_TARGET = 'research/r39-dense-specialization'
DAG_BASELINE = '69e668c2224b5c253ed2d03f1b9291bc72bbe6e1'
R39_D01 = 'fb232880c14e4e78de30f159fd9a03d0819bc0b1'
TASK_PACK = ('docs/research/r39-specialization/task-dag.json', 'docs/research/r39-specialization/README.md',
             'docs/research/r39-specialization/check_dag.py', 'docs/research/r39-specialization/wave01-snapshot.json',
             'docs/research/r39-data/inventory.json')
OPERATOR = {'actor_role': 'builder', 'operator_kind': 'other', 'operator_id': 'zcode:builder-i152',
            'session_ref': 'zcode-local-sess-f8835396-20261220', 'transport_actor': 'kaicreator-mm',
            'task': '#152', 'claim': '#152@7884402743'}

# What only a document states. Each item names where it is read; the text is not copied here.
AUTHORITY = {
    'owner_direction': {
        'pruning_line_stops': '#1@7872065186 (2026-12-19): the pruning line stops after R38-R8; the K64 candidate '
                              'is compared with the official dense 1.8B and 7B; quality standards, #13 and #95 unchanged',
        'r39_d01_result': '#1@7873443899: the comparison is descriptive, no gate, both panels exposed',
        'this_batch': '#152 body and its HANDOFF_READY payload: 7B and 1.8B only, K128 teacher, allowed and '
                      'forbidden changes, validation_profile research_only'},
    'standard': '.dev-standard/VERSION (ADS 4.19.0 933c4fd3e0e1b9f1a73ed6a9b552077baaf5376c) and '
                '.dev-standard/PROJECT_OVERRIDES.md: A1_MANUAL_PROTOCOL, manual authorized single writer, '
                'pre-PR affected tests, no automatic merge',
    'data_holds': {
        'a02_95': '#95 (R38-R2-A02) is OPEN: the Myanmar corpus, grouping and evaluation contract is on HOLD; '
                  'PROJECT_OVERRIDES: "A02 #95 live HOLD, zero expansion; no fresh/final/native200/#13/teacher '
                  'authority by migration"',
        'alt110': 'docs/research/r39-data/README.md: ALT110 is excluded by the Owner decision; ALT candidates are '
                  'not qualified training data',
        'protected': 'plan README, section 训练与评价契约: holdout, F01, #13 FINAL_NEW, protected native200 and '
                     'historical evaluation text never enter training, memory or a generator prompt',
        'core_limited_wording': 'PROJECT_OVERRIDES.md still carries the R38-R3 CORE_LIMITED rule (training '
                                'authority: ALT110 fit and approved existing subsets only). This batch trains on the '
                                'R39 assets only because #152 names them, batch by batch after acceptance; nothing '
                                'else is derived from that wording'},
}

# Per model: what this batch uses it for, and what is not yet known or not yet there.
MODEL_ROLES = {
    'Hy-MT3-1.8B': {'roles': ['SFT base (F01)', 'sequence distillation student (K02)', 'Engram host (E02)',
                              'Loop host (L01, L02)'],
                    'must_not': 'no weight of the pruning line, no MoE shared-expert path, no old token ids'},
    'Hy-MT3-7B': {'roles': ['SFT base (F02)', 'sequence distillation student (K03)', 'teacher for fit sources '
                                                                      'when F02 leaves a usable start (K01)'],
                  'must_not': 'baseline is never overwritten; the truncation control changes only the '
                              'pre-registered generation budget'},
    'Hy-MT3-30B-A3B K128': {'roles': ['original teacher and quality anchor', 'sequence-distillation teacher on fit '
                                                                          'sources (K01)'],
                            'must_not': 'never sees an evaluation text; not resident with 7B'},
    'K64 Fusion and K96 swap8': {'roles': ['historical controls: stored native outputs are reused as numbers'],
                                 'must_not': 'not rerun, not replaced, not the object of a new pruning round'},
}

# Per source: the use the plan allows, and what stays out. Sources not in inventory.json have no
# shard files in the data root and are recovered by their own node when a node needs them.
DATA_ROLES = {
    'FT': {'records': '7x500 pairs, both directions', 'use': 'SFT after acceptance',
           'isolated': 'self_check UNCERTAIN stays a candidate unless a review resolves it; lineage replacement '
                       'keeps the original id and history; split isolation by unified lineage group',
           'read_by': 'D01'},
    'E1': {'records': '3500 Myanmar monolingual records, 12195 candidate spans', 'use': 'Engram natural text',
           'isolated': 'not a bilingual pair; spans are candidates until an index verifies them', 'read_by': 'D01'},
    'E2': {'records': '1200 groups, 3600 examples', 'use': 'Engram senses and bilingual spans',
           'isolated': 'labels follow review-v2/v3; uncertain mappings stay candidates', 'read_by': 'D01'},
    'E3': {'records': '200 groups, 800 cases', 'use': 'prefix gating',
           'isolated': 'labels follow review-v3 and v3.1; the 9 derived controls are not new families', 'read_by': 'D01'},
    'L': {'records': '400 groups, 800 variants', 'use': 'Loop minimal pairs and difficult translation',
          'isolated': 'a group is never split across fit, cal and dev', 'read_by': 'D01'},
    'E4': {'records': '30000 entities', 'use': 'dictionary of verified names only',
           'isolated': 'only the subset with a confirmed identity and name; 28860 unverified Chinese names are '
                       'never gold; 005 and 005-fixed are not counted twice', 'read_by': 'D01'},
    'review-v2, review-v3, review-v3.1': {'records': 'patch and review files over FT, E2, E3 and L',
                                          'use': 'patch chains by record id',
                                          'isolated': 'the reviews are themselves generated and claim no training '
                                                      'admission', 'read_by': 'D01'},
    'PILOT200': {'records': '200 groups, 400 records (counts only in inventory.json)',
                 'use': 'none this round', 'isolated': 'no shard files in the data root; overlaps FT and L',
                 'read_by': 'not read'},
    'multi-teacher Wave01': {'records': '3400 train and 600 dev candidates, preparation only',
                             'use': 'teacher candidates for K01', 'isolated': 'not training-admitted; a teacher '
                                                                             'never sees an evaluation text',
                             'read_by': 'K01'},
    'ALT reference candidates': {'records': '2400 train, 500 dev', 'use': 'none',
                                 'isolated': 'ALT110 excluded by the Owner decision', 'read_by': 'not read'},
    'R7 and R8 archive': {'records': '600 rows: 300 fit, 120 cal, 180 dev_probe', 'use': 'fit under its approved '
                                                                                          'use; cal for selection',
                          'isolated': 'roles are kept; dev_probe is exposed development; no token, hash bucket, '
                                      'model state or weight is reused', 'read_by': 'D03'},
    'Gemini Wave01': {'records': '988 declared records in 14 shards', 'use': 'B1, B2, B5, B6 after acceptance; '
                                                                             'B3 and B4 for disambiguation and gating',
                      'isolated': 'files generated after the frozen snapshot are a later snapshot, never this one',
                      'read_by': 'D02'},
    'development panels dev192 and SCREEN-64': {'records': '192 registered development rows',
                                                'use': 'the registered development screen of the plan',
                                                'isolated': 'exposed development, never training, never an '
                                                            'independent qualification', 'read_by': 'P01, F01, F02'},
    'holdout, F01, #13 FINAL_NEW, protected native200, historical evaluation text': {
        'records': 'not inventoried here', 'use': 'none', 'isolated': 'protected; not read by any node of this '
                                                                        'batch', 'read_by': 'nobody'},
}

PENDING = [
    'Training environment: /home/cc/venvs/mt-pruning-cuda/bin/python is torch 2.10.0+cpu without peft, '
    'bitsandbytes or accelerate (read on the V100 at claim time). P02 needs a CUDA environment that is built and '
    'measured first; until then P02, F01 and F02 are not passed.',
    'Weights: the V100 holds the official GGUF files of the dense models only; the HF weights that LoRA and QLoRA '
    'need are not downloaded.',
    'Semantic acceptance: the FT, E and L reviews are generated and their manifests say training admission is not '
    'claimed and a native-speaker final review has not happened. D01 can verify identity, structure and mechanical '
    'quality and apply the patch chains; fidelity is reviewed on a bounded, named subset by one author.',
    'Independent evaluation set for Q01: no approved, unexposed bilingual research set exists in the plan; Q01 '
    'is blocked unless one is constructed, isolated and sealed.',
    '.dev-standard/PROJECT_OVERRIDES.md still describes the R38-R3 envelope; it is outside the write set of this '
    'batch and is left as it is.',
]

V100_PROBE = r'''
import glob, json, os, re, subprocess
def run(cmd, timeout=40):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception as error:
        return 'ERROR: %s' % error
out = {}
out['gpu'] = run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu,driver_version',
                  '--format=csv,noheader'])
out['compute_apps'] = [l for l in run(['nvidia-smi', '--query-compute-apps=pid,name,used_memory',
                                       '--format=csv,noheader']).splitlines() if l.strip()]
lease = run(['/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh', 'status'], 90)
try:
    out['lease'] = json.loads(lease)
except ValueError:
    out['lease'] = {'status': 'UNKNOWN', 'output': lease[:400]}
units = run(['systemctl', '--user', 'list-units', '--type=service', '--state=active', '--no-pager', '--no-legend'])
active = [l.split()[0] for l in units.splitlines() if l.strip()]
out['active_user_services'] = active
out['wave_or_batch_services'] = [u for u in active if re.match(r'r\d+-', u) or 'r39' in u or 'akg' in u]
st = os.statvfs('/home')
out['home_free_bytes'] = st.f_bavail * st.f_frsize
out['load1'] = os.getloadavg()[0]
info = dict(l.split(':', 1) for l in open('/proc/meminfo').read().splitlines())
# the value is "<number> kB"; the first run of this node parsed the whole remainder and stopped
out['mem_total_bytes'] = int(info['MemTotal'].split()[0]) * 1024
out['mem_available_bytes'] = int(info['MemAvailable'].split()[0]) * 1024
out['cpus'] = os.cpu_count()
probe = ("import json,sys\n"
         "r={'python':sys.version.split()[0]}\n"
         "try:\n"
         "    import torch\n"
         "    r['torch']=torch.__version__\n"
         "    r['cuda_build']=torch.version.cuda\n"
         "    r['cuda_available']=torch.cuda.is_available()\n"
         "except Exception as e:\n"
         "    r['torch']='MISSING: '+type(e).__name__\n"
         "for m in ('transformers','peft','bitsandbytes','accelerate','safetensors'):\n"
         "    try:\n"
         "        r[m]=__import__(m).__version__\n"
         "    except Exception:\n"
         "        r[m]=None\n"
         "print(json.dumps(r))\n")
out['interpreters'] = {}
for name in ('/home/cc/venvs/mt-pruning-cuda/bin/python', '/home/cc/venvs/xmodel-ext-v010-volta/bin/python',
             '/home/cc/.cache/mt-pruning/r29-k64-qlora-feas-v1/venv/bin/python'):
    text = run([name, '-I', '-B', '-c', probe], 120)
    try:
        out['interpreters'][name] = json.loads(text.splitlines()[-1])
    except Exception:
        out['interpreters'][name] = {'status': 'UNKNOWN', 'output': text[-300:]}
cache = '/home/cc/.cache/mt-pruning'
models = {}
for label, path in (('gguf_dir', cache + '/r39-d01-dense-models/gguf'),
                    ('hf_home_hub', cache + '/hf_home/hub'), ('default_hf_hub', '/home/cc/.cache/huggingface/hub')):
    models[label] = {n: os.path.getsize(os.path.join(path, n)) if os.path.isfile(os.path.join(path, n)) else None
                     for n in sorted(os.listdir(path))} if os.path.isdir(path) else None
manifest = cache + '/r39-d01-dense-models/manifest.json'
try:
    models['dense_manifest'] = json.load(open(manifest))
except Exception as error:
    models['dense_manifest'] = 'UNKNOWN: %s' % error
out['models'] = models
print(json.dumps(out))
'''


def v100_facts(host):
    """What the V100 says about itself: read in place with 'local', else over ssh; UNKNOWN with the reason."""
    if not host:
        return {'status': 'UNKNOWN', 'reason': 'no --v100 given'}
    command = ['/usr/bin/python3', '-I', '-B', '-'] if host == 'local' else \
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host, '/usr/bin/python3', '-I', '-B', '-']
    try:
        run = subprocess.run(command, input=V100_PROBE, capture_output=True, text=True, encoding='utf-8', timeout=420)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'status': 'UNKNOWN', 'reason': str(error)}
    if run.returncode != 0:
        return {'status': 'UNKNOWN', 'reason': run.stderr.strip()[-400:], 'exit': run.returncode}
    return dict(json.loads(run.stdout.strip().splitlines()[-1]), status='READ', host=host)


def is_ancestor(older, newer):
    return subprocess.run(['git', '-C', str(common.REPO), 'merge-base', '--is-ancestor', older, newer],
                          capture_output=True).returncode == 0


def retried(*command, attempts=5, pause=8, timeout=120):
    """One command again while it fails; the link from the V100 to GitHub resets connections at times.

    Returns (ok, stdout, last error, attempts made).
    """
    error = ''
    for made in range(1, attempts + 1):
        try:
            run = subprocess.run(list(command), capture_output=True, text=True, encoding='utf-8', timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as failure:
            run, error = None, str(failure)
        if run is not None:
            if run.returncode == 0:
                return True, run.stdout.strip(), '', made
            error = run.stderr.strip()
        if made < attempts:
            time.sleep(pause)
    return False, '', error[-300:], attempts


def baseline():
    ok, remote, error, made = retried('git', '-C', str(common.REPO), 'ls-remote', 'origin',
                                      'refs/heads/' + INTEGRATION_TARGET, 'refs/heads/main',
                                      'refs/heads/research/r39-data-inventory',
                                      'refs/heads/task/mt-pruning-platform-r39-d01-zcode',
                                      'refs/heads/task/mt-pruning-platform-i152-zcode', 'refs/heads/*i152*')
    tips = dict(reversed(line.split(None, 1)) for line in remote.splitlines()) if ok else {}
    head = common.git('rev-parse', 'HEAD')
    return {
        'planning_commit': PLANNING_COMMIT, 'integration_target': INTEGRATION_TARGET,
        'remote_tips_at_run': tips, 'remote_read_error': None if ok else error, 'remote_read_attempts': made,
        'target_tip_equals_planning_commit': tips.get('refs/heads/' + INTEGRATION_TARGET) == PLANNING_COMMIT,
        'other_i152_branches': sorted(r for r in tips if 'i152' in r and r != 'refs/heads/task/mt-pruning-platform-i152-zcode'),
        'ancestors_of_planning_commit': {'dag_baseline': is_ancestor(DAG_BASELINE, PLANNING_COMMIT),
                                         'r39_d01': is_ancestor(R39_D01, PLANNING_COMMIT)},
        'worktree': {'head': head, 'tree': common.git('rev-parse', 'HEAD^{tree}'),
                     'branch': common.git('rev-parse', '--abbrev-ref', 'HEAD'),
                     'changed_tracked_paths': len([l for l in common.git(
                         'status', '--porcelain', '--untracked-files=no').splitlines() if l.strip()]),
                     'planning_commit_is_ancestor': is_ancestor(PLANNING_COMMIT, head)},
    }


def task_pack():
    files = {}
    for name in TASK_PACK:
        blob = common.git('rev-parse', '%s:%s' % (PLANNING_COMMIT, name))
        committed = subprocess.run(['git', '-C', str(common.REPO), 'cat-file', 'blob', blob], capture_output=True).stdout
        files[name] = {'blob': blob, 'sha256': common.sha(committed), 'bytes': len(committed),
                       'worktree_equals_commit': common.sha(Path(common.REPO, name).read_bytes().replace(b'\r\n', b'\n'))
                       == common.sha(committed)}
    return files


def dag_check():
    run = subprocess.run([sys.executable, '-I', '-B', str(common.DOCS / 'check_dag.py')], capture_output=True,
                         text=True, encoding='utf-8')
    return {'command': 'python -I -B docs/research/r39-specialization/check_dag.py', 'exit': run.returncode,
            'stdout': run.stdout.strip(), 'stderr': run.stderr.strip()[-300:],
            'meaning': 'the planning structure only: node and edge counts and 8 routing checks'}


def standard(mirror=None, remote=None):
    pin = dict(line.split('=', 1) for line in (common.REPO / '.dev-standard' / 'VERSION').read_text(
        encoding='utf-8').splitlines() if '=' in line)
    out = dict(pin)
    out['overrides'] = 'A1_MANUAL_PROTOCOL; manual authorized single writer; pre-PR affected tests; no merge by this batch'
    out['revision_resolves_in_mirror'] = 'NOT_RUN'
    if mirror:
        run = subprocess.run(['git', '-C', mirror, 'cat-file', '-t', pin['revision']], capture_output=True, text=True)
        out['revision_resolves_in_mirror'] = run.returncode == 0 and run.stdout.strip() == 'commit'
    out['remote_main_tip'] = 'NOT_RUN'
    if remote:
        # the revision the repository pins must be reachable where the standard is published
        ok, remote_tip, error, made = retried('git', 'ls-remote', remote, 'refs/heads/main', attempts=4)
        tip = remote_tip.split()[0] if ok and remote_tip.split() else None
        out['remote_main_tip'] = tip or ('UNKNOWN: ' + error)
        out['remote_read_attempts'] = made
        out['pin_is_the_remote_main_tip'] = tip == pin['revision']
    return out


def models(v100):
    out = {}
    cache = v100.get('models') or {}
    gguf = {name: size for name, size in (cache.get('gguf_dir') or {}).items()}
    hub = sorted(cache.get('hf_home_hub') or [])
    for name, role in MODEL_ROLES.items():
        short = name.replace(' ', '-').lower()
        row = dict(role)
        if short.startswith('hy-mt3-1.8b'):
            row['gguf_on_v100'] = {k: v for k, v in gguf.items() if '1.8B' in k}
            row['hf_weights_on_v100'] = 'models--tencent--Hy-MT3-1.8B' in hub
        if short.startswith('hy-mt3-7b'):
            row['gguf_on_v100'] = {k: v for k, v in gguf.items() if '7B' in k}
            row['hf_weights_on_v100'] = 'models--tencent--Hy-MT3-7B' in hub
        if 'k128' in short:
            row['hf_weights_on_v100'] = 'models--tencent--Hy-MT3-30B-A3B' in hub
            row['gguf_on_v100'] = {k: v for k, v in gguf.items() if '30B' in k}
        out[name] = row
    manifest = cache.get('dense_manifest')
    out['dense_files_manifest'] = (manifest.get('status') if isinstance(manifest, dict) else manifest)
    return out


def gpu_memory_used(v100):
    try:
        return int(v100['gpu'].split(',')[1].strip().split()[0])
    except (KeyError, IndexError, ValueError, AttributeError):
        return None


def conflicting_services(v100):
    """Active services that look like a wave or a batch, minus the preparation units of this batch.

    The preparation units (weights, environment) are named mt-r39r1-*: network and disk only, no
    GPU and no lease. Anything else that looks like a wave or a batch belongs to someone else.
    """
    own = 'mt-r39r1-'
    found = list(v100.get('wave_or_batch_services') or [])
    return {'found': found, 'own_preparation': [u for u in found if u.startswith(own)],
            'conflicting': [u for u in found if not u.startswith(own)]}


def decide(base, pack, check, v100):
    """The checks of the node from what was read; the node passes when every check holds."""
    lease = v100.get('lease')
    read = v100.get('status') == 'READ'
    # free only when the lease tool itself reports no holder; an unread lease is not a free lease
    lease_free = isinstance(lease, dict) and 'lease' in lease and lease['lease'] is None
    services = conflicting_services(v100)
    return {
        'target_tip_is_the_planning_commit': base['target_tip_equals_planning_commit'],
        'worktree_descends_from_the_planning_commit_without_tracked_change':
            base['worktree']['planning_commit_is_ancestor'] and base['worktree']['changed_tracked_paths'] == 0,
        'dag_baseline_and_r39_d01_are_ancestors': all(base['ancestors_of_planning_commit'].values()),
        'task_pack_files_equal_the_planning_commit': all(f['worktree_equals_commit'] for f in pack.values()),
        'dag_check_passes': check['exit'] == 0 and check['stdout'].startswith('PASS'),
        'v100_read': read,
        'v100_lease_free_and_gpu_idle': read and lease_free and gpu_memory_used(v100) == 0
                                         and not v100.get('compute_apps'),
        'no_wave_or_batch_service_active': read and not services['conflicting'],
        'no_other_i152_branch': not base['other_i152_branches'],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--v100', default='cc@192.168.100.200', help="'local' reads the V100 in place")
    parser.add_argument('--ads-mirror')
    parser.add_argument('--ads-remote')
    parser.add_argument('--out', default='receipt.json')
    args = parser.parse_args()
    base, pack, check, v100 = baseline(), task_pack(), dag_check(), v100_facts(args.v100)
    checks = decide(base, pack, check, v100)
    passed = all(checks.values())
    receipt = {
        'node': NODE, 'title': common.node(NODE)['title'], 'status': 'PASS' if passed else 'BLOCKED',
        'recorded_at': common.now(), 'operator': OPERATOR, 'host': common.host_facts(),
        'code_commit': base['worktree']['head'],
        'code_sha256': common.code_sha256(p.name for p in HERE.glob('*.py')),
        'checks': checks,
        'baseline': base, 'standard': standard(args.ads_mirror, args.ads_remote), 'task_pack': pack,
        'dag_check': check,
        'resources': {'v100': v100, 'wave_or_batch_services': conflicting_services(v100)}, 'models': models(v100),
        'authority': AUTHORITY, 'data_roles': DATA_ROLES, 'pending': PENDING,
        'not_proven': [
            'Nothing here is a quality result: no model was loaded, no text was trained or generated.',
            'The data roles restate the plan and the Owner direction for this batch; they do not widen any '
            'authority. A source becomes usable only when its node accepts it.',
            'The V100 readings are one moment; a later node reads the lease again before it takes the GPU.',
        ],
        'scope': 'R39_DENSE_R1_R00_BINDING_NOT_A_GATE_NOT_TRAINING_ADMISSION',
    }
    digest = common.write_new(common.RESULTS / NODE / args.out, receipt)
    print(json.dumps({'node': NODE, 'status': receipt['status'], 'checks': checks, 'receipt_sha256': digest}))
    return 0 if passed else 3


if __name__ == '__main__':
    raise SystemExit(main())
