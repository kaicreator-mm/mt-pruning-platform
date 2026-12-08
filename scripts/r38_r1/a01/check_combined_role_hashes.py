"""Compare final fit and reviewed evaluation metadata, fail closed without witness.
This does not implement the legal/custody gate or promote any row.
"""
import collections,json,sys
from pathlib import Path
HASH_FIELDS=('source_sha256','reference_sha256','target_sha256','source_normalized_sha256','reference_normalized_sha256','target_normalized_sha256')
def check(fit,ev):
    if fit.get('status')!='ACTUAL_FIT_METADATA_RECONSTRUCTED_NOT_R38_ADMISSION':
        raise ValueError('missing actual fit witness')
    if ev.get('status')!='ACTUAL_144_REFERENCE_AND_REQUEST_BINDING_PENDING_ADMISSION':
        raise ValueError('missing actual evaluation binding')
    if fit['fit_reconstruction']['fit_verified']!=110 or len(fit['rows'])!=110 or len(ev['selected'])!=144:
        raise ValueError('incomplete role evidence')
    allrows=fit['rows']+ev['selected']
    if len({r['group'] for r in allrows})!=254 or len({r['source_id'] for r in allrows})!=254:
        raise ValueError('group or source reuse')
    seen={};collisions=[]
    for r in allrows:
        for field in HASH_FIELDS:
            if field.startswith('target_') and r['role']!='fit':continue
            h=r[field]
            if not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h):
                raise ValueError('invalid hash')
            prior=seen.setdefault(h,(r['group'],r['role'],field))
            if prior[0]!=r['group']:
                collisions.append({'sha256':h,'previous_group':prior[0],'previous_role':prior[1],'previous_field':prior[2],'group':r['group'],'role':r['role'],'field':field})
    return {'status':'HOLD_COLLISION' if collisions else 'ACTUAL_COMBINED_ROLE_HASH_CHECK_PASS_NOT_ADMISSION','rows':len(allrows),'fit':len(fit['rows']),'eval':len(ev['selected']),'collisions':collisions,'new_data_admitted':0,'limits':'Exact raw and normalized cross-role comparison only; independently accepted source review, measured near-overlap scope, lawful rights and custody policy remain mandatory.'}
if __name__=='__main__':
    root=Path(__file__).resolve().parents[3]/'docs/research/r38-r1/a01'
    result=check(json.loads((root/'final-fit-metadata.json').read_text()),json.loads((root/'reviewed-role-binding.json').read_text()))
    print(json.dumps(result,indent=2,sort_keys=True))
    if result['collisions']:raise SystemExit(1)
