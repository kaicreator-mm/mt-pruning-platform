"""Bind actual reviewed roles and active research scope. Not self-admission."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from mtpruning.r38_r1.contracts.data_roles import validate_pending_research_roles,PENDING_RESEARCH_STATUS,CUSTODY_DEFERRED
from check_combined_role_hashes import check
AUTH="#30/7523601987"
ACTIVE="e211989310640d7b5e99c5d6de4cec1065e25e27"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def build(root=ROOT):
 d=root/'docs/research/r38-r1/a01'
 q=root/'docs/research/r38-r1/qualification-delta'
 activation=read(q/'activation.json');p=read(q/'effective-task-packs.json')
 assert activation['status']=='ACTIVE_RESEARCH_QUALIFICATION_DELTA'
 assert activation['owner']=='#30/7522881876' and activation['independent_acceptance']=='#30/7523391400'
 assert len(p)==20 and p['A01']['qualification_tier']=='LIMITED_INTERNAL_RESEARCH_ONLY'
 assert p['A01']['aggregate_task_cap']=={'cpu_min':60,'gpu_min':0,'new_free_generation_requests':0}
 f=read(d/'final-fit-metadata.json');e=read(d/'reviewed-role-binding.json')
 actual=read(d/'combined-role-hash-result.json')
 assert check(f,e)==actual and actual['status']=='ACTUAL_COMBINED_ROLE_HASH_CHECK_PASS_NOT_ADMISSION'
 assert actual['rows']==254 and not actual['collisions']
 original=read(d/'common-contract-candidate.json')
 prior=read(root/'docs/research/r37/d02/common-research-contract.json')
 host=read(d/'source-host-result.json')
 assert host['all_asset_identities_match'] and len(host['asset_matches'])==14
 assert len(f['rows'])==110 and len(e['selected'])==144
 rows=[]
 for r in f['rows']+e['selected']:
    fit=r['role']=='fit'
    corpus='ALT' if fit else r['provenance']['corpus']
    row=dict(r,status=PENDING_RESEARCH_STATUS,source_corpus=corpus,
      protected=False,protected_classification='KNOWN_NONPRIVATE_RESEARCH_SOURCE',
      private_custody_status=CUSTODY_DEFERRED,custody_exclusion_ref=AUTH,
      qualification_authority_ref=AUTH,train_allowed=fit,
      allowed_use='HISTORICAL_RESEARCH_TRAIN_ONLY' if fit else 'INTERNAL_NONTRAINING_RESEARCH_EVALUATION',
      raw_redistribution_allowed=False,
      provenance_ref='#48/7491933493; historical exact fit binding and original ALT source rights' if fit else '#69/7521937492; #69/7522423394; '+AUTH,
      independent_review_ref=('#48/7491933493; '+r['prior_evidence']) if fit else r['review_receipt'],
      history_clearance_ref='A01 actual bounded history evidence: public-candidate-pool.json; source-host-result.json; wave01-overlap-result.json; quota-source-host-result.json; combined-role-hash-result.json',
      binding_ref=('final-fit-metadata.json; actual job_01M9B7Q8PA001J69E2Z4Q643VB' if fit else 'reviewed-role-binding.json; #69/7522829114'))
    rows.append(row)
 verdict=validate_pending_research_roles(rows,authority_ref=AUTH)
 assert verdict['groups']==254 and verdict['new_admitted']==0
 evidence_names=['historical-input-inventory.json','public-candidate-pool.json','source-host-result.json','candidate-tokenization.json','retention-supplement-candidate.json','wave01-overlap-result.json','quota-replacement-candidate.json','quota-source-host-result.json','reviewed-role-binding.json','final-fit-metadata.json','combined-role-hash-result.json']
 return {'schema':'R38-R1-A01-FINAL-RESEARCH-CONTRACT-v1',
   'status':'ACTUAL_FINAL_RESEARCH_BINDING_COMPLETE_PENDING_INDEPENDENT_A01_ACCEPTANCE',
   'activation':{'head':ACTIVE,'authority':AUTH,'owner':'#30/7522881876','independent_delta':'#30/7523391400','active_pack':'#69/7523570500','pack_ref':str(q.relative_to(root)/'effective-task-packs.json'),'pack_sha256':sha(q/'effective-task-packs.json'),'previous_claim':'#69/7520627237','superseded':'#69/7523625425','current_pack':'#69/7523656359','current_claim':'#69/7523659890','claim_generation':2},
   'scope':{'tier':'LIMITED_INTERNAL_RESEARCH_ONLY','private_custody':CUSTODY_DEFERRED,'known_protected_exclusion':'No protected access or known/suspected protected use; actual private nonoverlap not established','formal_qualification':'NOT_ESTABLISHED','owner_rights_policy':'Omni internal evaluation-only, attribution/actual license obligations, no raw redistribution or parameter fitting; missing per-row lineage disclosed, no legal certification. TICO original licenses retained.'},
   'counts':{'fit':110,'evaluation':144,'all':254,'Omni_eval':134,'TICO_eval':10,'new_admitted':0},
   'structural_validation':verdict,'rows':rows,'evidence':{n:{'path':str(d.relative_to(root)/n),'sha256':sha(d/n)} for n in evidence_names},
   'actual_final_cpu_job':'job_01M9B7Q8PA001J69E2Z4Q643VB','actual_final_fit_wall_seconds':f['wall_seconds'],
   'baseline':{'models':prior['models'],'runtime':prior['runtime'],'asset_witness_ref':'source-host-result.json','asset_count':14,'all_match':True},
   'evaluation':{'original_request_spec_sha256':e['request_spec_sha256'],'coverage_tags':e['coverage_tags'],'independent_quota':'#69/7522423394','quality_scope':'independent LLM research references not human gold; broad capability coverage with disclosed source/role limitations; not pretraining or all-history clearance','metrics_and_interfaces':original['metrics_and_interfaces']|{'path':'mtpruning/r38_r1/contracts/interfaces.md','sha256':sha(root/'mtpruning/r38_r1/contracts/interfaces.md'),'validator_sha256':sha(root/'mtpruning/r38_r1/contracts/data_roles.py')},'gates':'Exact original R38-R1 accepted quality and resource contracts unchanged; native200 Q01, #13 Q02.'},
   'optional':{'reserved_eval_groups':384,'status':'RESERVATION_ONLY_NOT_ADMITTED; each optional task requires disjoint fit/cal/screen/eval and actual JIT'},
   'limits':['All actual measured source/role isolation scope retained; no private nonoverlap or universal historical/pretraining claim.','144 research references independently reviewed; no model output consumed.','Only after exact independent A01 result acceptance and merge may controller record active research eligibility and release successors. This manifest is pending, not formal data admission.'],
   'new_model_execution':'NOT_RUN','new_free_generation_requests':0,'gpu_minutes':0,'product_qualification':False}
if __name__=='__main__':print(json.dumps(build(),ensure_ascii=False,sort_keys=True,indent=2))
