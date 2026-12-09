"""Metadata-only historical cohort crosswalk against admitted fit source identity.
No reference/teacher/student text exported; no inference or new admission."""
import hashlib,json,pathlib as P,collections as C,sys
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(R,contract):
 assert sha(contract)=='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0'
 c=json.loads(contract.read_text());f={(r['source_sha256'],r['direction']) for r in c['rows'] if r['role']=='fit' and r['train_allowed'] and not r['protected']}
 assert len(f)==110
 B=R/'r32-capability-recovery-v2';student=c['baseline']['models']['student']['sha256'];rows=[]
 for rel,h in [('i54-functional-composition-v1/fit-readback-v1/result.json','3efcc09c14674544eb1c3fc54cb741c384fd1baff3dd6ffd9ee2d1290e2dc17b'),('i58-primary-cohort-v1/baseline-result.json','78cfaf53367ea09a5fb27a1e4b93a211df33b7c28fa923d53712e0ee3efc4f9e'),('i59-primary-direct-v1/paired-result.json','d593724fb03b28ee6f58632950ae6e3a9a6a108f80c6cafcb6de1f6a18f035ae')]:
  p=B/rel;assert sha(p)==h
  x=json.loads(p.read_text());matches=[r for r in x['rows'] if (r['source_sha256'],r['direction']) in f]
  q=p.parent/'eval-plan.json';models=[{'name':a['name'],'sha256':a['sha256']} for a in json.loads(q.read_text())['models']]
  rows.append({'receipt':rel,'receipt_sha256':h,'plan_sha256':sha(q),'row_count':len(x['rows']),'source_hash_direction_matches':len(matches),'matched_by_direction':dict(C.Counter(r['direction'] for r in matches)),'plan_models':models,'plan_has_exact_fusion':any(a['sha256']==student for a in models)})
 return {'status':'ACTUAL_HISTORICAL_COHORT_COVERAGE_NEGATIVE_EXACT_MATCH_ONLY','fit_groups':len(f),'contract_sha256':sha(contract),'fusion_sha256':student,'receipts':rows,'new_same_prefix_pairs_established':0,'teacher_correctness':'NOT_ESTABLISHED','new_model_runs':0,'new_teacher_calls':0,'new_updates':0,'limits':'Three named historical receipts only; exact source hash and direction coverage, not full historical census or normalized/near independence. No text or scores used. Exact Fusion in I58 plan does not create a fit pair without matching source identity; output pair is not same-prefix layer state.'}
if __name__=='__main__':P.Path(sys.argv[3]).write_text(json.dumps(run(P.Path(sys.argv[1]),P.Path(sys.argv[2])),indent=2)+'\n')
