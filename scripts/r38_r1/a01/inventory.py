"""Read-only metadata audit: historical research fit and exposure, NOT new data admission."""
from __future__ import annotations
import collections, hashlib, json
from pathlib import Path
def load(root, rel):
    data=(root/rel).read_bytes()
    return json.loads(data),hashlib.sha256(data).hexdigest()
def audit(root):
    paths={
        'contract':'docs/research/r37/d02/common-research-contract.json',
        'fit':'docs/research/r37/d02/conditional-fit-binding.json',
        'eval':'docs/research/r37/d02/evaluation-panel.json',
        'terminal':'docs/research/r37/d02/d02-terminal.json',
        'reserve':'docs/research/r37/d02/common-role-proposal.json',
        'history':'docs/research/r37/n01/history-role-audit.json',
        'extended':'docs/research/r37/n01/extended-historical-identity-audit.json',
        'n01':'docs/research/r37/n01/n01-terminal.json',
        'source':'docs/research/r37/n01/alt-source-inventory.json'}
    src={k:load(root,v) for k,v in paths.items()}
    c=src['contract'][0];f=src['fit'][0]['conditional_selected'];e=src['eval'][0]
    assert src['fit'][1]==c['artifacts']['fit_binding']['sha256']
    assert src['eval'][1]==c['artifacts']['evaluation_panel']['sha256']
    fd=dict(collections.Counter(x['direction'] for x in f))
    er=dict(collections.Counter(x['role'] for x in e))
    assert fd=={'zh-my':55,'my-zh':55} and len(f)==110
    assert len(e)==96 and all(er[f'{role}_{d}']==count for role,count in [('fresh',32),('retention',16)] for d in ('zh-my','my-zh'))
    assert len({x['article'] for x in f})==len(f) and len({x['article'] for x in e})==len(e)
    overlap={k:len({x[k] for x in f}&{x[k] for x in e}) for k in ('article','id','source_sha256')}
    assert not any(overlap.values())
    # All old evaluation articles stay excluded from new fit/pilot/fresh/retention.
    # Reserve membership is not evidence of no historical exposure.
    reserve=set(src['reserve'][0]['unassigned_shared_reserve'])
    old_eval={x['article'] for x in e}
    old_fit={x['article'] for x in f}
    n=src['n01'][0]
    led=(root/'docs/research/experience/hy-mt3-r27-r32.jsonl').read_bytes()
    records=[json.loads(line) for line in led.splitlines() if line]
    assert len(records)==305 and [x['id'] for x in records]==[f'EXP-{i:03}' for i in range(1,306)]
    selected={x['id']:{k:x[k] for k in ('observation','decision','limits')} for x in records if x['id'] in ('EXP-089','EXP-205','EXP-279','EXP-282','EXP-298','EXP-301','EXP-302','EXP-303')}
    assert len(selected)==8
    return {'status':'ACTUAL_METADATA_INVENTORY_NOT_NEW_DATA_ADMISSION',
      'inputs':{k:{'path':paths[k],'sha256':v[1]} for k,v in src.items()},
      'historical_ledger':{'count':len(records),'sha256':hashlib.sha256(led).hexdigest()},
      'fit':{'rows':len(f),'direction':fd,'targets':dict(collections.Counter(x['target_kind'] for x in f)),'tokens':sum(x['tokens'] for x in f),'response_tokens_by_direction':{d:sum(x['response_tokens'] for x in f if x['direction']==d) for d in fd},'row_label_counts':dict(collections.Counter(x['qualification'] for x in f)),'prior_acceptance':c['authorities']['fit_and_panel_acceptance'],'role':'historical research TRAIN-only reuse candidates; prior acceptance and actual reconstruction receipt inherited, not fresh independent validation or automatic R38 admission'},
      'old_evaluation':{'rows':len(e),'roles':er,'overlap_with_old_fit':overlap,'role':'EXPOSED_DIAGNOSIS_ONLY; do not train, do not count as new panels'},
      'old_reserve':{'count':len(reserve),'overlap_old_fit':len(reserve&old_fit),'overlap_old_evaluation':len(reserve&old_eval),'unassigned_after_exact_old_fit_eval_exclusion':len(reserve-old_fit-old_eval),'role':'metadata-only prior reserve, not proven unexposed or lawful for new panel'},
      'history':{'known_prior_union_articles':src['history'][0]['prior_union_articles'],'remaining_prior_partial_audit_train_articles':src['history'][0]['remaining_official_train_articles_not_in_known_union'],'extra_historical_files':src['extended'][0]['files_count'],'extra_historical_rows':src['extended'][0]['row_records'],'N01_ordinary':n['ordinary'],'N01_disposition':n['research_disposition']},
      'baseline_reference':{'student':c['models']['student'],'teacher':c['models']['teacher'],'tokenizer':c['models']['tokenizer'],'native':c['runtime']['native'],'status':'HISTORICAL_EXACT_IDENTITIES_ONLY; current host verification NOT_RUN'},
      'selected_history':selected,'new_data':{'fit_admitted':0,'pilot':0,'fresh':0,'retention':0,'calibration':0,'selection':0,'optional_panels':0},
      'limits':['No raw source or target read in this audit; exact metadata overlap only, no near/reverse/variant or protected custody proof.','R37.1 research eligibility is inherited evidence, not renewed R38 semantic/legal or product qualification.','Old reserve was only candidate metadata; no automatic selection or labels.','Fresh/retention/pilot/selection/calibration need source-host lawful reconstruction or separately sourced independently checked records. Optional branches freeze their disjoint panels before dispatch; do not consume old exposed panels.','No model/GPU/inference/training or #13 data.']}
if __name__=='__main__':
    root=Path(__file__).resolve().parents[3]
    print(json.dumps(audit(root),ensure_ascii=False,indent=2,sort_keys=True))
