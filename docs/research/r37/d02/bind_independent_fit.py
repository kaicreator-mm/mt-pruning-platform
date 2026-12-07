"""Consume actual independent decisions exactly; do not confer execution authority."""
import collections as C,hashlib as H,json,math,pathlib as P,sys
def sha(b):return H.sha256(b).hexdigest()
def build(handoff,receipt,conclusion):
 h=P.Path(handoff).read_bytes();assert sha(h)=='d93b1d3ec4af6c10323c90bddb02e130a8b8f426a4490981cb71243dd85a5be5'
 x=json.loads(h);allrows=x['primary']+x['ordered_reserve'];by={z['id']:z for z in allrows};assert len(by)==212
 b=P.Path(receipt).read_bytes();c=P.Path(conclusion).read_bytes()
 assert b'EXACT_HEAD=69efe77e35103cdaed50b20a83921bb3fe5a1aeb' in b
 for token in (b'CONDITIONAL_ACCEPT_ZH_MY=55',b'CONDITIONAL_ACCEPT_MY_ZH=55',b'FORMALLY_ADMITTED_FIT=0',b'D03_ADMISSION=NO',b'PRIVATE_CUSTODY_NONOVERLAP=NOT_ESTABLISHED'):assert token in c
 records={}
 for l in b.decode().splitlines():
  if not l.startswith(('|SNT.','|t:SNT.')):continue
  i,d,v,q,s,t,reason=l.split('|')[1:-1]
  assert i in by and i not in records and v in ('A','H','R') and q in ('Q','—')
  z=by[i];assert (d,s,t)==(z['direction'],z['source_sha256'],z['target_sha256']) and reason
  records[i]={'id':i,'direction':d,'semantic':v,'quarantine':q=='Q','source_sha256':s,'target_sha256':t,'reason':reason}
 assert len(records)==190 and all(z['id'] in records for z in x['primary'])
 assert C.Counter(v['semantic'] for v in records.values())=={'A':126,'H':51,'R':13}
 selected={d:[z for z in allrows if z['direction']==d and z['id'] in records and records[z['id']]['semantic']=='A' and not records[z['id']]['quarantine']] for d in ('zh-my','my-zh')}
 assert all(len(v)==55 for v in selected.values())
 assert len({z['article'] for v in selected.values() for z in v})==110
 assert sum(r['quarantine'] and r['semantic']=='A' for r in records.values())==16
 # Preserve all accepted rows. Five per direction per update, equal source weight.
 # Alternate the directions; each source used exactly once, no post-output selection.
 steps=[]
 for u in range(11):
  z=[v for pair in zip(selected['zh-my'][5*u:5*u+5],selected['my-zh'][5*u:5*u+5]) for v in pair]
  assert len(z)==10 and C.Counter(v['direction'] for v in z)=={'zh-my':5,'my-zh':5}
  steps.append({'update':u,'ids':[v['id'] for v in z],'weights':[.1]*10,'direct_alpha':0.,'donor_alpha':.5*(8-u)/8 if u<8 else 0.,'tokens':sum(v['tokens'] for v in z),'response_tokens':{d:sum(v['response_tokens'] for v in z if v['direction']==d) for d in selected}})
 flat=[z for v in selected.values() for z in v]
 active=[i for s in steps if s['donor_alpha']>0 for i in s['ids']]
 tokens=sum(v['tokens'] for v in flat);active_tokens=sum(by[i]['tokens'] for i in active)
 chunks=sum(math.ceil(by[i]['tokens']/16) for i in active)
 assert len(active)==80 and len({i for s in steps for i in s['ids']})==110
 return {'status':'EXACT_CONDITIONAL_FIT_BOUND_NOT_FROZEN_NOT_ADMITTED','handoff_sha256':sha(h),'independent_receipts':{'row_comment':7490554239,'row_body_sha256':sha(b),'conclusion_comment':7490581729,'conclusion_body_sha256':sha(c)},'decisions':list(records.values()),'conditional_selected':flat,'counts':{d:dict(C.Counter(z['target_kind'] for z in v)) for d,v in selected.items()},'groups_per_direction':55,'sequences_per_arm':110,'tokens_per_arm':tokens,'response_tokens':{d:sum(z['response_tokens'] for z in v) for d,v in selected.items()},'max_length':max(z['tokens'] for z in flat),'max_response':max(z['response_tokens'] for z in flat),'updates':11,'pure_updates':3,'donor_active_tokens':active_tokens,'donor_active_chunks':chunks,'extra_expert_calls_one_forward_max':8*active_tokens,'extra_MACs_one_forward_max':8*active_tokens*4718592,'extra_dequant_triples_one_forward_max':64*chunks,'historical_cost_scenario_minutes_not_bound':2*tokens*1296.058/14752/60+2*chunks*.5910713770135771/60,'steps':steps,'proposed_optimizer':{'rank':8,'scale':2,'expected_trainable_tensors':672,'expected_trainable_params':10076160,'seed':127,'optimizer':'AdamW','lr':5e-5,'clip':1.,'microbatch':1,'accumulation':10,'loss':'per-source complete response mean CE times .1, equal source/direction weight; both arms identical except alpha'},'formal_admitted':0,'remaining':['Independent reviewer explicitly BLOCKED_RESUMABLE; conditional LLM semantic evidence is not independently qualified human gold or formal fit admission.','Full relevant historical near/reverse/variant and actual private custody/nonoverlap, frozen common fresh/retention panel absent.','Separate explicit L15 donor training authority absent. D03 preflight and actual execution prohibited until prerequisites.','No more data replenishment; 55/dir conditional exceeds32 minimum. No new generation, role change, private control access, or training.','One candidate schedule only; not executable; actual token/optimizer identity and resource preflight before final D02 freeze/D03 as contract requires.']}
if __name__=='__main__':
 x=build(*sys.argv[1:4]);P.Path(sys.argv[4]).write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
 print(json.dumps({k:v for k,v in x.items() if k not in ('decisions','conditional_selected','steps','remaining')},ensure_ascii=False))
