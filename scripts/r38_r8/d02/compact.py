"""R38-R8 D02: the committed form of the probe result. CPU, standard library only.

  python -I -B scripts/r38_r8/d02/compact.py FULL_JSON OUTPUT_JSON

The full probe output stays on the V100 (1.7 MB: every fit and cal table beside the dev_probe
tables). The committed form keeps every dev_probe table, the verdicts, the arms and the
registration and, for the fit and the cal groups, only the later-response cells; it records the
sha256 of the full file. No number is changed.
"""
import hashlib
import json
import sys
from pathlib import Path

KEEP = ('later_response:my-zh', 'later_response:zh-my')


def compact(result, full_sha256, full_bytes):
    out = dict(result)
    out['layers'] = []
    for layer in result['layers']:
        item = dict(layer)
        for group in ('fit', 'cal'):
            item[group] = {key: value for key, value in layer[group].items() if key in KEEP}
        out['layers'].append(item)
    out['committed_form'] = {
        'full_output_sha256': full_sha256, 'full_output_bytes': full_bytes,
        'rule': 'every dev_probe table, verdict, arm and registration is kept; of the fit and cal tables '
                'only the later-response cells of each direction'}
    return out


def main():
    if len(sys.argv) != 3:
        print(__doc__.split('\n')[0])
        return 2
    raw = Path(sys.argv[1]).read_bytes()
    result = compact(json.loads(raw), hashlib.sha256(raw).hexdigest(), len(raw))
    with Path(sys.argv[2]).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'bytes': len(raw), 'committed_bytes': Path(sys.argv[2]).stat().st_size,
                      'full_output_sha256': result['committed_form']['full_output_sha256']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
