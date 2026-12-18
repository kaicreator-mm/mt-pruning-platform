"""R38-R7 B03/B04: the native screen of the fixed-64-expert candidate and its control.

Usage:
  candidate_worker.py controller --source-commit SHA --version 1 [--max-minutes M --timeout-s S]
  candidate_worker.py worker --source-commit SHA --version 1 [--panel-version 1] [--arms N0 E1 B4 E2]

N0 is the S0 file unchanged and E1, B4 or E2 the built candidates. Each runs through the pinned
flex runtime of the A03 arm T1 with every expert layer on the GPU, on the SCREEN-64 rows,
with the frozen greedy protocol: the candidate and its control share one runtime, so their
difference is the weights alone. One no-replay batch r38-r7-b03-native-vN under the shared
lease; the controller is torch-free. The candidates are read from r38-r7-b03-candidate-vN
(the CPU build of b03/candidate_build.py); each file is checked against the sha256 the build
recorded before a server starts, and the native load is the last build check. Raw text and
token ids stay on the V100.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / 'a03'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import baseline_worker
import candidate_build
import common
import panels

ROOT = panels.ROOT
LABEL = 'MT_PRUNING_R38_R7_B03_NATIVE_SCREEN'
PHASE = 'native'
BATCHES = {PHASE: 'r38-r7-b03-native-v%d'}
LEASES = {PHASE: (170, 9900)}
CONTROL = 'N0'
ARMS = (CONTROL, 'E1', 'B4', 'E2')
FORWARDED = ('panel_version', 'request_timeout', 'startup_seconds')
DEFAULTS = {'panel_version': 1, 'request_timeout': 900, 'startup_seconds': 900}
RECORDED = ('file', 'sha256', 'bytes_compared', 'bytes_changed', 'checks', 'meaning')


def candidate_dir(version):
    return ROOT / ('r38-r7-b03-candidate-v%d' % version)


def resolve_batch(args):
    return BATCHES[args.phase] % args.version


def built(version):
    """The build receipt of the candidates; every candidate file is the one the build wrote."""
    path = candidate_dir(version) / 'candidate.json'
    facts = json.loads(path.read_bytes())
    if facts['status'] != candidate_build.STATUS or not facts['arms']:
        raise RuntimeError('no verified candidate is built')
    for arm, item in facts['arms'].items():
        model = candidate_dir(version) / item['file']
        if model.stat().st_size != item['bytes_compared'] or \
                common.mw.l02_worker.sha256_file(model) != item['sha256']:
            raise RuntimeError('candidate file drift: ' + arm)
    return facts


def native_spec(version, facts):
    """N0 and the built candidates under the flex runtime of the A03 arm T1."""
    flex = baseline_worker.NATIVE['T1']
    control = {'model': common.mw.l02_worker.MODEL, 'model_sha256': common.mw.l02_worker.MODEL_SHA256,
               'binary': flex['binary'], 'binary_sha256': flex['binary_sha256'],
               'runtime': flex['runtime'], 'libraries': flex['libraries'], 'cpu_moe': flex['cpu_moe']}
    spec, meaning = {CONTROL: control}, {CONTROL: 'K64_FUSION_BASE_NATIVE'}
    for arm, item in facts['arms'].items():
        spec[arm] = dict(control, model=candidate_dir(version) / item['file'],
                         model_sha256=item['sha256'])
        meaning[arm] = item['meaning']
    return spec, meaning


def worker_native(args, out):
    """GPU: N0 and every built candidate on the SCREEN-64 rows through the pinned flex server."""
    facts = built(args.version)
    spec, meaning = native_spec(args.version, facts)
    panel, _ = panels.load_panels(args.panel_version)
    receipt = baseline_worker.worker_native(
        args, out, spec=spec, meaning=meaning, rows=[row for row in panel['rows'] if row['screen']])
    return dict(receipt,
                candidates={arm: {key: item[key] for key in RECORDED} for arm, item in facts['arms'].items()},
                candidate_receipt_sha256=common.mw.l02_worker.sha256_file(
                    candidate_dir(args.version) / 'candidate.json'),
                runtime='native flex runtime of the A03 arm T1, every expert layer on the GPU')


def worker(args):
    return common.worker_shell(args, worker_native, resolve_batch(args))


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    extra = (['--arms'] + list(args.arms)) if args.arms else []
    return (['--phase', args.phase, '--version', str(args.version)]
            + [item for name in FORWARDED
               for item in ('--' + name.replace('_', '-'), str(getattr(args, name)))] + extra)


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--phase', choices=sorted(BATCHES), default=PHASE)
        p.add_argument('--version', type=int, default=1)
        for field in FORWARDED:
            p.add_argument('--' + field.replace('_', '-'), type=int, default=DEFAULTS[field])
        p.add_argument('--arms', nargs='*', choices=list(ARMS), default=[])
        if name == 'controller':
            p.add_argument('--max-minutes', type=int)
            p.add_argument('--timeout-s', type=int)
    return parser


def main():
    args = build_parser().parse_args()
    args.batch = resolve_batch(args)
    if args.mode == 'controller':
        args.max_minutes = args.max_minutes or LEASES[args.phase][0]
        args.timeout_s = args.timeout_s or LEASES[args.phase][1]
        raise SystemExit(common.controller(args, Path(__file__), LABEL, args.phase, forward))
    try:
        raise SystemExit(worker(args))
    except SystemExit:
        raise
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
