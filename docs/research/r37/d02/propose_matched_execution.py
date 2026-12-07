"""D02 deterministic metadata-only matched execution proposal. No authorization."""
import hashlib as H,json,pathlib as P,sys,collections as C,math
def sha(p):return H.sha256(P.Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(P.Path(p).read_text())
def build(inventory,baseline,wall,batch):
 inv=load(inventory); hist=load(baseline); batch_receipt=load(batch)
 assert sha(inventory)=='921b1b6ff182117754783f44e2212e39ab8d39fe56945e07083bddfe3faa1089'
 assert hist['steps_sha256']=='bdee3578fd7d92ce0ea8535084f45f32643f46280c88dac494f0178cf9d21465'
 assert hist['result_sha256']=='1464a6097371c2bce5fed54e0e71e7302dd3f34af8c3513027e73406957633b0'
 assert (hist['rows'],hist['tokens'],hist['max_len'],hist['peak_reserved_mib'])==(72,14752,372,13884.0)
 assert '21min 36.058s wall clock time' in P.Path(wall).read_text()
 assert sha(batch)=='017676dd2cb9241248fc9061cc0c45d89383e709c92239ff0459b9dcd610b422'
 rows={x['id']:x for x in inv['candidate_records']};assert len(rows)==256
 def schedule(n):
  ids=inv['proposals'][str(n)]['ids'];a,b=[ids[k] for k in ('zh-my','my-zh')]
  assert len(a)==len(b)==n and n%4==0
  selected=a+b; assert len(set(selected))==2*n and len({rows[i]['article'] for i in selected})==2*n
  updates=n//4; pure=math.ceil(updates/4); active=updates-pure; out=[]
  for i in range(updates):
   v=[x for pair in zip(a[4*i:4*i+4],b[4*i:4*i+4]) for x in pair]
   z=[rows[x] for x in v]
   assert C.Counter(x['direction'] for x in z)=={'zh-my':4,'my-zh':4}
   assert all(not x['exclusions'] and 0<x['response_tokens']<=384 and x['tokens']<=512 for x in z)
   out.append({'update':i,'ids':v,'weights':[.125]*8,'direct_alpha':0.,'donor_alpha':.5*(active-i)/active if i<active else 0.,'tokens':sum(x['tokens'] for x in z),'response_tokens':{d:sum(x['response_tokens'] for x in z if x['direction']==d) for d in ('zh-my','my-zh')}})
  assert len({i for u in out for i in u['ids']})==2*n and sum(u['donor_alpha']==0 for u in out)>=updates/4
  tokens=sum(u['tokens'] for u in out);act=sum(u['tokens'] for u in out if u['donor_alpha']>0)
  chunks=sum((rows[i]['tokens']+15)//16 for u in out if u['donor_alpha']>0 for i in u['ids'])
  # Sensitivity illustration only, not a calibrated performance bound.
  # Prior I64 whole-service time per token includes load/overhead and different distribution.
  direct_ref=2*tokens*1296.058/hist['tokens']/60
  # 10-state endpoint batch timing, not 16-token representative training, assume
  # illustrative same seconds per chunk and two forwards (checkpoint replay).
  donor_ref=2*chunks*batch_receipt['batch_seconds']/60
  return dict(groups_per_direction=n,sequences_per_arm=2*n,tokens_per_arm=tokens,max_length=max(rows[i]['tokens'] for i in selected),max_response=max(rows[i]['response_tokens'] for i in selected),updates=updates,pure_updates=pure,donor_active_tokens=act,donor_active_chunks=chunks,extra_expert_calls_one_forward_max=8*act,extra_MACs_one_forward_max=8*act*4718592,extra_dequant_triples_one_forward_max=64*chunks,illustrative_two_arm_direct_minutes=direct_ref,illustrative_donor_two_pass_minutes=donor_ref,illustrative_sum_minutes=direct_ref+donor_ref,steps=out)
 allplans={str(n):schedule(n) for n in (32,64,128)}
 # One proposal only, prefer middle capacity to leave overhead margin, not three runs.
 selected=allplans['64'];assert selected['updates']==16 and selected['pure_updates']==4
 assert selected['tokens_per_arm']==27369 and selected['sequences_per_arm']==128
 return {'status':'PROPOSED_MATCHED_128_TOTAL_EXECUTION_NOT_FROZEN_NOT_ADMITTED',
 'inventory_sha256':sha(inventory),'historical_cost':hist|{'service_wall_seconds':1296.058,'journal_line':P.Path(wall).read_text().strip()},'batch_receipt_sha256':sha(batch),
 'capacity_comparison':{k:{x:y for x,y in v.items() if x!='steps'} for k,v in allplans.items()},'selected_proposal':selected,
 'proposed_common_model_and_optimizer':{'student_sha256':'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170','teacher_sha256':'5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619','bridge':'exact pinned D01 I61 derivation, actual equivalence preflight still mandatory','adapter_rank':8,'adapter_scale':2,'trainable_tensors_expected':672,'trainable_params_expected':10076160,'optimizer':'AdamW','lr':5e-5,'seed':127,'clip_grad_norm':1.,'microbatch':1,'accumulation':8,'loss':'each complete response token mean CE, multiply by 1/8 per source then backward; same target, equal source and direction weight, no global token average. Log actual per-direction token counts and gradient distribution (do not alter optimizer or compute budget).','alpha':'same initialization and all other controls; only donor alpha differs; at least final quarter pure; extra training compute requires separate authority'},
 'reason':'128 total proposed as one useful matched experiment, twice minimum size, eight domains and margin vs 256. 256 length/time uncertainty and donor replays can consume 240-minute cap. Comparisons are capacity alternatives, not three arms or authorization to run smaller fallback after failure.',
 'holds':['Historical service time differs in model and sequence/response distribution, hardware state, load/export and replay; small donor timing warm-cache order confounded; sum is a scenario, not measured runtime or upper/lower guarantee. D03 actual max-length forward/backward, total cost incl all stages and leases and actual peak<=16GiB must pass before training.','Prior exact source/teacher permission attestation inherited; concrete service/terms, factual eligibility, all-history roles and #13 commitment still required. No role changes or actual schedule freeze.','No actual data rows consumed, no new model/teacher/GPU, no independent acceptance. If permissions or data qualification changes selected IDs, rebind exact schedule before D02 freeze; do not adapt after seeing outputs.']}
if __name__=='__main__':
 x=build(*sys.argv[1:5]);P.Path(sys.argv[5]).write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
 print(x['status']);print(json.dumps(x['capacity_comparison'],ensure_ascii=False))
