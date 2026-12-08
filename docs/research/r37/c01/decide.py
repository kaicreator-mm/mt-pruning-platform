"""C01 decision for the exact terminal zero-candidate instance only."""
import pathlib as P, json, hashlib as H
ROOT=P.Path(__file__).resolve().parents[4]
BASE='fe9709ed8497b3e6b9db2cc8aef1045975018c9f'
A01='41cbbe00c848f021cd9d87b798d1e4653e3b861812b0a1e61e5020fbcf35d1d8'
COMMON='9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc'
REFS={51:7517228178,52:7517264906,53:7517267231}
def require(v,msg):
 if not v:raise ValueError(msg)
def pin(p,h):
 b=p.read_bytes();require(H.sha256(b).hexdigest()==h,'identity mismatch '+str(p));return json.loads(b)
def evaluate(a,c,terminal):
 require(c['status']=='FROZEN_RESEARCH_ONLY' and c['contract_id']=='R37.1-COMMON-RESEARCH-CONTRACT-v1','contract scope')
 require(a['common_contract_sha256']==COMMON and a['status']=='NO_GO','A01 binding')
 require(a['qualified_candidates']==[] and a['branch_admission']=={'L02':False,'N02':False},'not zero-candidate instance')
 require(a['anchor']['qualification']=='UNQUALIFIED_RESEARCH_ANCHOR' and a['anchor']['selected_for_product'] is False and a['anchor']['model_sha256']==c['models']['student']['sha256'],'anchor identity')
 require(a['product_qualification']=='NOT_ESTABLISHED','product scope')
 require(terminal['base']==BASE and terminal['task']==54,'terminal snapshot')
 require(terminal['native_blocked_by']==[51,52,53],'native topology')
 rows=terminal['predecessors'];require({x['issue'] for x in rows}==set(REFS) and len(rows)==3,'terminal identities')
 for row in rows:
  n=row['issue'];require(row['receipt']==REFS[n] and row['state']=='closed','terminal missing')
  require(row['state_reason']==('completed' if n==51 else 'not_planned'),'terminal state reason')
  require(row['disposition']==('COMPLETE_SCOPED_NO_GO_ZERO_CANDIDATES' if n==51 else 'SKIPPED_NO_POSITIVE_BRANCH_ADMISSION'),'terminal disposition')
  require(len(row['receipt_body_sha256'])==64 and all(x in '0123456789abcdef' for x in row['receipt_body_sha256']),'receipt identity')
  if n!=51:require(row['execution']=='NOT_RUN' and row['dispatch']=='NOT_ADMITTED','skip semantics')
 return dict(status='NO_GO_ZERO_CANDIDATES',common_contract_sha256=COMMON,a01_decision_sha256=A01,terminal_snapshot=terminal,qualified_single_candidates=[],qualified_combinations=[],selected_candidate=None,retained_anchor=a['anchor'],L02='SKIPPED_NOT_RUN',N02='SKIPPED_NOT_RUN',composition='NOT_RUN_NO_TWO_INDEPENDENT_POSITIVE_MECHANISMS',interaction='NOT_ESTIMATED',Q01='SKIP_NO_QUALIFIED_CANDIDATE_AFTER_C01_TERMINAL',Q02='SKIP_NO_QUALIFIED_CANDIDATE_AFTER_Q01_TERMINAL_FORMAL_OBLIGATION_RETAINED',Z01='WAIT_ALL_TERMINAL',gpu_runs=0,new_training_runs=0,new_generation_requests=0,product_qualification='NOT_ESTABLISHED',limits='Bounded negative selection only. Does not represent L02/N02 experiments, downstream terminal states, independent qualification, significance, or release.')
def load():
 p=ROOT/'docs/research/r37'
 return pin(p/'a01/decision.json',A01),pin(p/'d02/common-research-contract.json',COMMON),json.loads((p/'c01/native-terminal-snapshot.json').read_text())
if __name__=='__main__':print(json.dumps(evaluate(*load()),indent=2,sort_keys=True,ensure_ascii=False))
