"""Offline proposal only: classify exact pre-acquire refusal evidence."""
import json
import re

FIELDS = {'time','event','holder','batch','kind','reasons','gpu_used_mib','gpu_apps','mt_units','mt_procs','load1'}
LEGACY = re.compile(r'("reasons":)""([^"\\\r\n]+)""(?=,)')
EMPTY_UNITS = '"mt_units":""""'

def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError('duplicate key')
        result[k] = v
    return result

def parse(raw):
    def loads(s):
        return json.loads(s, object_pairs_hook=unique, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite')))
    try:
        return loads(raw)
    except json.JSONDecodeError:
        # Only the two fields in the actual archived refusal may be repaired.
        if len(LEGACY.findall(raw)) != 1 or raw.count(EMPTY_UNITS) != 1:
            raise ValueError('unknown legacy format')
        fixed = LEGACY.sub(r'\1"\2"', raw, count=1).replace(EMPTY_UNITS, '"mt_units":""', 1)
        return loads(fixed)

def classify(*, rc, batch, holder, exact_batch_lines, source_proof):
    """Inputs must be sourced by a separately reviewed collector. Never authorizes execution."""
    if type(rc) is not int or rc != 75 or len(exact_batch_lines) != 1:
        return 'HOLD_NO_REPLAY'
    if source_proof != {'worker_dir_absent': True, 'unit_inactive': True, 'main_pid': 0, 'control_pid': 0, 'history_complete': True} or any(type(source_proof.get(k)) is not int for k in ('main_pid','control_pid')) or any(source_proof.get(k) is not True for k in ('worker_dir_absent','unit_inactive','history_complete')):
        return 'HOLD_NO_REPLAY'
    try:
        obj = parse(exact_batch_lines[0])
        if type(obj) is not dict or set(obj) != FIELDS or (obj['event'],obj['batch'],obj['holder'],obj['kind']) != ('acquire_refused',batch,holder,'gpu'):
            return 'HOLD_NO_REPLAY'
        for key in ('gpu_used_mib','gpu_apps','mt_procs'):
            if type(obj[key]) is not int or obj[key] < 0:
                return 'HOLD_NO_REPLAY'
        if type(obj['reasons']) is not str or not obj['reasons'] or type(obj['mt_units']) is not str or type(obj['time']) is not str or not obj['time'] or type(obj['load1']) not in (int,float):
            return 'HOLD_NO_REPLAY'
        return 'PREWORKER_RESOURCE_REFUSED_NO_REPLAY'
    except (ValueError,TypeError,KeyError):
        return 'HOLD_NO_REPLAY'
