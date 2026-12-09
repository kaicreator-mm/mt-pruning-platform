"""Current scoped role qualification: metadata only, no model or raw-text output."""
from collections import Counter
import hashlib,json,sys
from pathlib import Path
PIN='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0'
AUTH='#30/7553632619'
HASH_FIELDS=('source_sha256','reference_sha256','target_sha256','source_normalized_sha256','reference_normalized_sha256','target_normalized_sha256')
def require(value,message):
    if not value: raise ValueError(message)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def validate_roles(c,fit,ev,asset,authority):
    require(authority==AUTH,'current authority missing')
    require(asset.get('status')=='PASS_CURRENT_ASSET_IDENTITY' and asset.get('exit_code')==0 and len(asset.get('assets',[]))==9,'current asset witness missing')
    require(len({a['path'] for a in asset['assets']})==9 and all(a['status']=='MATCH' and a['sha256']==a['expected'] for a in asset['assets']),'asset identity drift')
    rows=c['rows']; f=[x for x in rows if x['role']=='fit']; e=[x for x in rows if x['role']!='fit']
    require(len(rows)==len({x['group'] for x in rows})==len({x['source_id'] for x in rows})==254,'group/source collision')
    require(len(f)==110 and len(e)==144,'role count')
    require(all(not x['protected'] and not x['raw_redistribution_allowed'] and x['private_custody_status']=='DEFERRED_TO_Q02_NOT_ESTABLISHED' for x in rows),'protected/redistribution/custody')
    require(all(x['train_allowed'] and x['source_corpus']=='ALT' and x['allowed_use']=='HISTORICAL_RESEARCH_TRAIN_ONLY' for x in f),'fit role')
    require(all(not x['train_allowed'] and x['source_corpus'] in ('OmniL2L','TICO19') and x['allowed_use']=='INTERNAL_NONTRAINING_RESEARCH_EVALUATION' for x in e),'evaluation role')
    require(Counter(x['target_kind'] for x in f)=={'ALT_HUMAN_REFERENCE':54,'LOCAL_K128_ALT_DISTILLATION':56},'target kind')
    require(Counter(x['direction'] for x in f)=={'zh-my':55,'my-zh':55},'fit direction')
    require(Counter((x['role'],x['direction']) for x in e)=={(r,d):n for r,n in [('pilot',8),('calibration',8),('selection',8),('fresh',32),('retention',16)] for d in ('zh-my','my-zh')},'evaluation direction/roles')
    require(Counter(x['source_corpus'] for x in e)=={'OmniL2L':134,'TICO19':10},'evaluation corpus')
    for x in e:
        p=x['provenance']
        if x['source_corpus']=='OmniL2L':
            require(p['license_declared']=='CC BY 4.0' and p['revision']=='e8b3e4f5ff71c1152769baf33784d3ba62ec7df2' and p['attribution'] and p['source_lineage']=='NOT_VERIFIED_PER_ROW','Omni rights binding')
        else:
            require(p['translation_license_declared']=='CC0' and p['original_license'] in ('CC BY 4.0','CC_BY-SA_2.5','CC_BY-SA_3.0') and p['source_url'] and p['revision']=='55d70dc0b1d1d0b2151c5e22815d823fedac3f2f','TICO rights binding')
    # Compare all row evidence fields except explicitly superseded pending status.
    for actual,prior in [(f,fit['rows']),(e,ev['selected'])]:
        by={x['group']:x for x in prior}
        require(len(by)==len(actual) and set(by)=={x['group'] for x in actual},'prior binding missing')
        for x in actual:
            require(all(x.get(k)==v for k,v in by[x['group']].items() if k!='status'),'prior identity drift')
    seen={}
    for x in rows:
        for k in HASH_FIELDS:
            if k.startswith('target_') and x['role']!='fit':continue
            h=x[k]
            require(isinstance(h,str) and len(h)==64 and all(y in '0123456789abcdef' for y in h),'invalid hash')
            require(seen.setdefault(h,x['group'])==x['group'],'cross-group raw/normalized/reverse collision')
    return dict(rows=254,fit=110,eval_only=144,unique_groups=254,fit_directions=dict(Counter(x['direction'] for x in f)),fit_targets=dict(Counter(x['target_kind'] for x in f)),eval_roles=dict(Counter(x['role'] for x in e)),eval_corpora=dict(Counter(x['source_corpus'] for x in e)),raw_normalized_cross_group_collisions=0,source_asset_matches=9)
def main(root):
    base=root/'docs/research/r38-r1/a01'; current=root/'docs/research/r38-r2/a02c'
    f=base/'final-research-contract.json'; require(sha(f)==PIN,'contract drift')
    c=load(f)
    for name,e in c['evidence'].items():require(sha(root/e['path'])==e['sha256'],'prior evidence drift: '+name)
    fit=load(base/'final-fit-metadata.json'); ev=load(base/'reviewed-role-binding.json')
    asset=load(current/'current-source-assets.json')
    overlay=load(root/'docs/research/r38-r2/activation/core-lane/activation.json')
    require(overlay['owner_authority']==AUTH and overlay['status']=='ACTIVE_CORE_LANE_OVERLAY_A02C_QUALIFICATION_PENDING','activation missing')
    stats=validate_roles(c,fit,ev,asset,AUTH)
    a=load(base/'source-host-result.json'); w=load(base/'wave01-overlap-result.json'); q=load(base/'quota-source-host-result.json'); z=load(base/'combined-role-hash-result.json')
    require(a['public_alt_overlap']['collision_group_count']==0 and w['collision_group_count']==0 and q['tico_alt_overlap']['collision_group_count']==0 and not z['collisions'],'prior measured history conflict')
    require(a['fit_reconstruction']['fit_verified']==110 and fit['fit_reconstruction']['fit_verified']==110,'prior fit incomplete')
    # Exact request identity join, not raw text or tokenizer rerun.
    token={r['group']:r for x in (load(base/'candidate-tokenization.json')['rows'],q['tokenization']['rows']) for r in x}
    fields=('direction','source_sha256','reference_sha256','prompt_text_sha256','prompt_token_sha256','prompt_tokens','request_sha256')
    for x in ev['selected']:
        require(x['group'] in token and all(x[k]==token[x['group']][k] for k in fields),'request binding drift')
    return dict(status='ACTUAL_CORE_ROLE_CHECKS_PASS_PENDING_INDEPENDENT_ACCEPTANCE',owner_authority=AUTH,prior_role_terminal='#69/7524180373',a01_terminal='#94/7552719856',activation='#30/7553814845',claim='#120/7553872667',source_asset_job=asset['gateway_job_id'],role_sha256=PIN,evidence_files_verified=12,request_bindings_verified=144,stats=stats,history={'bounded_alt_fit_overlap':'INHERITED_ACTUAL_ZERO','bounded_wave01_source_overlap':'INHERITED_ACTUAL_ZERO','tico_alt_overlap':'INHERITED_ACTUAL_ZERO','full_history_private_pretraining':'NOT_ESTABLISHED'},rights={'policy':'INHERITED_EXACT_LIMITED_RESEARCH_ONLY','alt':'prior original license/attribution and historical local K128 permission retained','omni':'declared CC BY4.0, per-row lineage unverified; internal eval only, no legal certification','tico':'CC0 translation only, original source license and attribution retained','conflict':'HOLD if actual missing/conflicting right; no new rights inferred'},private_custody='DEFERRED_TO_Q02_NOT_ESTABLISHED',new_admitted=0,model_execution='NOT_RUN',gpu_minutes=0,optimizer_steps=0,generation_requests=0,raw_text_emitted=False,successor_dispatch='HOLD_PENDING_INDEPENDENT',product_qualified=False)
if __name__=='__main__': print(json.dumps(main(Path.cwd()),ensure_ascii=False,sort_keys=True,indent=2))
