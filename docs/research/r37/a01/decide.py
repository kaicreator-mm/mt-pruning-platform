"""A01 exact terminal-only decision. No data/model execution."""
import json, pathlib as P, hashlib as H, math, sys
ROOT=P.Path(__file__).resolve().parents[4]
PREFIX=ROOT/'docs/research/r37'
CONTRACT='9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc'
EXEC='a8e6cd86febd297c203abd979a45e4bbd59f3605abd348130f66adfa0e76ca1f'
SCORE='0eb90baac1f1e320aa137cfa89a84012f5e36040d9e94a2494da6383b3e1bbf4'
ROLES=('fresh_zh-my','fresh_my-zh','retention_zh-my','retention_my-zh')
PREDS={'D04':{'issue':50,'receipt':7515889739,'merge':'c770cb344cb7efcc752224c854d12086a8e252ff','disposition':'NO_GO'},'N01':{'issue':46,'receipt':7494500895,'merge':'cbaf85b504d3e5d18e3389bda1e9fe5fe73aa16b','disposition':'NO_GO_COVERAGE'},'L01':{'issue':47,'receipt':7487865794,'merge':'069307e3abc3aeacf0a85b0f92d22ecbc67906a6','disposition':'NO_GO_NO_SUPPORTED_SHARED_BANK_CANDIDATE'}}
def pin(p,h):
 b=p.read_bytes()
 if H.sha256(b).hexdigest()!=h:raise ValueError('identity mismatch '+str(p))
 return json.loads(b)
def require(v,msg):
 if not v:raise ValueError(msg)
def evaluate(a,b,c):
 require(c['contract_id']=='R37.1-COMMON-RESEARCH-CONTRACT-v1' and c['status']=='FROZEN_RESEARCH_ONLY','contract status')
 require(a['contract_sha256']==b['contract_sha256']==CONTRACT and a['score_result_sha256']==SCORE,'contract binding')
 require(a['status']=='NO_GO' and a['generation_requests_sent']==294,'actual D04 status/request cap')
 require(a['resource_gate'] and not a['significance_claim'] and a['product_qualification']=='NOT_ESTABLISHED','research scope')
 require(set(a['arms'])==set(b['arms'])=={'fusion','direct','donor'},'arm identity')
 for k in a['arms']:
  aa=a['arms'][k];bb=b['arms'][k]
  require(aa['model_sha256']==bb['model_sha256'] and aa['model_bytes']==bb['model_bytes'] and aa['corpus_chrf_pp']==bb['corpus_chrf_pp'],'score/arm binding')
  require(aa['model_bytes']==11294002976 and aa['exact_repeats_all_equal'] and bb['finish']=={'eos':98},'resource/EOS/repeat')
 require(a['arms']['fusion']['model_sha256']==c['models']['student']['sha256'],'anchor mismatch')
 rows={}
 for k,p,q in [('direct_vs_fusion','direct','fusion'),('donor_vs_fusion','donor','fusion'),('donor_vs_direct','donor','direct')]:
  e=a['comparisons'][k];ds={}
  for role in ROLES:
   d=a['arms'][p]['corpus_chrf_pp'][role]-a['arms'][q]['corpus_chrf_pp'][role]
   rec=e['by_role'][role];require(math.isfinite(d) and abs(d-rec['delta'])<1e-9 and rec['n']==(32 if role.startswith('fresh') else 16),'delta/n mismatch')
   require(rec['delta']==b['comparisons'][k]['by_role'][role]['delta'],'score comparison mismatch')
   ds[role]=d
  fresh=[ds[r] for r in ROLES[:2]];ret=[ds[r] for r in ROLES[2:]]
  gain=min(fresh)>=0 and max(fresh)>=1
  retention=min(ret)>=0
  counts=e['semantic_detail']['counts']
  require(set(counts)=={'abnormal_eos_rows','material_regression_rows','new_serious_error_rows','new_truncation_rows','unresolved_hold_rows'},'semantic fields')
  require(all(isinstance(v,int) and v>=0 and len(e['semantic_detail'][n])==v for n,v in counts.items()),'semantic counts')
  semantic=not any(counts.values())
  resource=e['gates']['resource'];require(resource is True,'resource mismatch')
  require(e['gates']==dict(gain_fresh=gain,retention_nondecreasing=retention,semantic=semantic,resource=resource),'gate mismatch')
  passed=gain and retention and semantic and resource;require(e['pass']==passed,'pass mismatch')
  rows[k]={'deltas':ds,'gates':e['gates'],'semantic_counts':counts,'pass':passed}
 require(a['direct_pass_vs_fusion']==rows['direct_vs_fusion']['pass'],'direct verdict')
 donor=rows['donor_vs_fusion']['pass'] and rows['donor_vs_direct']['pass']
 require(a['donor_pass_vs_fusion_and_direct']==donor and a['donor_mechanism_proven']==donor,'donor verdict')
 require(not any(x['pass'] for x in rows.values()),'different outcome requires normal A01 selection; not this zero-candidate instance')
 flags=[set(b['arms'][k]['flag_ids']['degenerate_repetition']) for k in ('fusion','direct','donor')]
 require(flags[0]==flags[1]==flags[2] and len(flags[0])==47,'disclosed repetition flag identity')
 return dict(status='NO_GO',contract_id=c['contract_id'],common_contract_sha256=CONTRACT,execution_result_sha256=EXEC,score_result_sha256=SCORE,predecessors=PREDS,comparisons=rows,qualified_candidates=[],anchor={'model_sha256':c['models']['student']['sha256'],'bytes':c['models']['student']['bytes'],'qualification':'UNQUALIFIED_RESEARCH_ANCHOR','selected_for_product':False},branch_admission={'L02':False,'N02':False},downstream_expected={'L02':'SKIP_NO_POSITIVE_L01','N02':'SKIP_NO_POSITIVE_N01','C01':'NO_CANDIDATE_AFTER_TERMINAL_DEPENDENCIES','Q01':'SKIP_NO_QUALIFIED_CANDIDATE','Q02':'SKIP_NO_QUALIFIED_CANDIDATE_FORMAL_GATE_RETAINED','Z01':'WAIT_ALL_TERMINAL'},observations={'identical_degenerate_flag_ids':47,'interpretation':'Disclosed Burmese word boundary detector limitation; no gate repair or claims of no repetition. Retention and semantic failures independent.'},gpu_runs=0,new_training_runs=0,new_generation_requests=0,product_qualification='NOT_ESTABLISHED',limits='Exact bounded negative decision only. No downstream terminal claim, no product promotion, no new research hypothesis or parameter search.')
def main():
 c=pin(PREFIX/'d02/common-research-contract.json',CONTRACT);a=pin(PREFIX/'d04/evidence/d04-execution-result.json',EXEC);b=pin(PREFIX/'d04/evidence/score-result.json',SCORE)
 v=evaluate(a,b,c)
 print(json.dumps(v,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
