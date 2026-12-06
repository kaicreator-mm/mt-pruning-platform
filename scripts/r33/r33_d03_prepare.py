"""E02 actual scoped data preparation for D03 fact-position recovery.
Existing verified tokenizer and source prompt contract; do not consume evaluation
references as labels. New supplements remain explicitly builder scoped."""
import collections as C,hashlib,json,pathlib as P,sys,unicodedata as U
import r33_evidence_import as base
R=base.R;D=base.D;O=R/'r33-evidence-v1/e02-common-gap-v1';T=R/'r33-evidence-v1/d03-fact-distill-v1'
ANCHOR=base.PINS['fusion'];MASK=base.PINS['mask'];PAIR='4ca685712a3154802f06531554276cdf64d59f9de13078380f74bf8ad2bb6f15'
def canonical(s):return U.normalize('NFC',s).strip()
def span_indices(text,offsets,spans):
 out=set();ranges=[]
 for s in spans:
  start=0;hits=0
  while True:
   i=text.find(s,start)
   if i<0:break
   j=i+len(s);hits+=1;start=j
   z={k for k,(a,b) in enumerate(offsets) if a<j and b>i and b>a}
   assert z and min(offsets[k][0] for k in z)<=i and max(offsets[k][1] for k in z)>=j,(s,z)
   out|=z;ranges.append(dict(span=s,start=i,end=j,positions=sorted(z)))
  assert hits,(s,text)
 assert out and max(out)<len(offsets)
 return sorted(out),ranges
def prepare():
 from transformers import AutoTokenizer
 tdir=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
 assert base.sha(tdir/'tokenizer.json')=='ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7'
 assert base.sha(tdir/'tokenizer_config.json')=='3b5adc69f617f4999e636a53f0024aaded19d0b1830d2c8b4ac43b7af044fd7f'
 tok=AutoTokenizer.from_pretrained(str(tdir),local_files_only=True,trust_remote_code=False);assert tok.is_fast and tok.eos_token_id==120025
 corpus=P.Path.home()/'mt-pruning-platform/mtpruning/corpus.py';assert base.sha(corpus)=='5d536eaa8cd5e1a1b6798dbc89469349033ede228b083f88ef0bbd95b1c3d183'
 sys.path.insert(0,str(corpus.parent.parent));from mtpruning.corpus import build_prompt
 original,_=base.dataset()
 paired=base.js(O/'paired-result.json',PAIR);by={x['id']:x for x in paired['rows']}
 for n,h in paired['files'].items():assert base.sha(R/n)==h
 assert len(paired['files'])==204
 verdict=base.js(O/'baseline-fact-review.json');assert verdict['paired_sha256']==PAIR and set(by)=={r['id'] for r in verdict['rows']}
 sup=base.jl(O/'supplement.jsonl');sv=base.js(O/'supplement-review.json');sr={x['id']:x for x in sv['rows']};assert set(sr)=={r['id'] for r in sup}
 check=base.js(O/'supplement-check.json','44e94f4ed7b510152c65fd99a3e2e99193714f66323b146789e1072a76976570');assert base.sha(O/'supplement.jsonl')==check['sha256']
 native={x['id']:x for x in base.jl(R/'r33-e02-common-gap-v1/fusion/runs.jsonl') if not x['repeat']}
 assert set(native)==set(by) and len(by)==32
 rows=[]
 def prompt(d,s):
  a,b=d.split('-');p,_=build_prompt(a,b,s)
  return tok.apply_chat_template([dict(role='user',content=p)],add_generation_prompt=True,return_dict=True,return_tensors='pt')['input_ids'][0].tolist()
 def row(id,d,group,source,target,p,role,spans,origin,expected=None):
  assert canonical(target) and '\ufffd' not in target
  enc=tok(target,add_special_tokens=False,return_offsets_mapping=True)
  ids=enc['input_ids'];offsets=enc['offset_mapping'];assert canonical(tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False))==canonical(target)
  if role=='replay':
   ids=expected[:-1];assert expected[-1]==120025 and canonical(tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False))==canonical(target)
   ix=[];ranges=[]
  else:
   if expected is not None:assert ids+[120025]==expected
   ix,ranges=span_indices(target,offsets,spans);assert len(ix)<len(ids)
  assert not set(ids)&set(tok.all_special_ids) and all(0<=k<120832 for k in p+ids) and 0<len(p)<len(p)+len(ids)+1<=512
  return dict(id=id,direction=d,article=group,source=source,target=target,source_sha256=base.textsha(source),target_sha256=base.textsha(target),role=role,origin=origin,input_ids=p+ids+[120025],response_start=len(p),fact_positions=ix,spans=ranges)
 for v in verdict['rows']:
  if v['role']=='hold':continue
  x=by[v['id']];a=original[x['id']];assert a['split']=='train' and a['source']==x['source'] and a['target']==x['reference']
  p=a['input_ids'][:a['response_start']];assert p==x['prompt_ids']
  if v['role']=='fit':
   assert v['fusion']=='F';target=x['reference'];expected=a['input_ids'][a['response_start']:]
  else:
   assert v['fusion']==v['primary_fusion']=='P';target=x['fusion'];n=native[x['id']];assert n['text']==target and n['finish']=='eos';expected=n['raw_tokens']
  rows.append(row(x['id'],x['direction'],x['group'],x['source'],target,p,v['role'],v['spans'],'actual_baseline_error' if v['role']=='fit' else 'actual_correct_native_replay',expected))
 admitted=[];hold=[]
 for x in sup:
  v=sr[x['id']]
  if v['verdict']!='P_SCOPED_FACT':hold.append(x['id']);continue
  target=v['target_override'] or x['target'];p=prompt(x['direction'],x['source'])
  # All twenty scoped targets tokenized, only fixed ten selected enter this pilot.
  enc=tok(target,add_special_tokens=False)['input_ids'];assert canonical(tok.decode(enc,skip_special_tokens=False,clean_up_tokenization_spaces=False))==canonical(target) and not set(enc)&set(tok.all_special_ids) and len(p)+len(enc)+1<=512
  admitted.append(dict(id=x['id'],direction=x['direction'],category=x['category'],source_sha256=base.textsha(x['source']),target_sha256=base.textsha(target),target_tokens=len(enc)+1,selected=v['selected'],target_override=v['target_override']))
  if v['selected']:rows.append(row(x['id'],x['direction'],x['article'],x['source'],target,p,'fit',v['spans'],'new_scoped_supplement'))
 assert len(admitted)==20 and len(hold)==4
 assert len(rows)==26 and len({x['article'] for x in rows})==26 and len({base.canon(x['source']) for x in rows})==26
 # Compare actual proposed training sources against previous evaluation sources,
 # using source metadata only. No prior evaluation targets consumed in training.
 for p in [D/'i58-primary-cohort-v1/panel.json',D/'i56-primary-transfer-v1/panel.json',D/'i57-primary-retention-v1/panel.json',R/'r33-evidence-v1/c01-complement-v1/physical/dev-panel.json']:
  z=base.js(p)['rows'];assert not {x['id'] for x in z}&{x['id'] for x in rows}
  assert not {base.canon(x['source']) for x in z}&{base.canon(x['source']) for x in rows}
 assert not {base.canon(x['source']) for x in original.values() if x['split']=='dev'}&{base.canon(x['source']) for x in rows}
 assert C.Counter((x['direction'],x['origin']) for x in rows)=={(d,o):n for d in ('zh-my','my-zh') for o,n in [('actual_baseline_error',5),('new_scoped_supplement',5),('actual_correct_native_replay',3)]}
 buckets={(d,k):sorted([x for x in rows if x['direction']==d and x['origin']==k],key=lambda x:hashlib.sha256(('r33-d03-fact-v1:'+x['id']).encode()).hexdigest()) for d in ('zh-my','my-zh') for k in ('actual_baseline_error','new_scoped_supplement','actual_correct_native_replay')}
 schedule=[]
 for i in range(7):
  batch=[]
  for d in ('zh-my','my-zh'):
   a=buckets[d,'actual_baseline_error'];b=buckets[d,'new_scoped_supplement'];c=buckets[d,'actual_correct_native_replay']
   # 3 correction+replay steps, two paired fit steps, two final balanced steps.
   if i<3:z=[a.pop(0),c.pop(0)]
   elif i<5:z=[a.pop(0),b.pop(0)]
   elif i==5:z=[b.pop(0),b.pop(0)]
   else:z=[b.pop(0)]
   batch+=z
  schedule.append(dict(step=i+1,ids=[x['id'] for x in batch],weights=[1/len(batch)]*len(batch)))
 assert all(not v for v in buckets.values()) and len({i for s in schedule for i in s['ids']})==26
 T.mkdir(mode=0o700)
 result=dict(status='ADMITTED_SCOPED_D03_FACT_POSITION_MATCHED_PILOT',anchor_sha256=ANCHOR,mask_sha256=MASK,paired_sha256=PAIR,verdict_sha256=base.sha(O/'baseline-fact-review.json'),supplement_review_sha256=base.sha(O/'supplement-review.json'),supplement_check_sha256=base.sha(O/'supplement-check.json'),rows=rows,schedule=schedule,steps=7,seed=127,lr=5e-5,arms=['ce','fact'],objective={'ce_fit':'full response CE','fact_fit':'0.5 full CE + 0.5 named-fact span CE + 0.25 anchor coarsened KL at non-fact positions','both_replay':'0.25 CE on actual correct native tokens + anchor coarsened KL','anchor':'same frozen Fusion initial model, top32+remainder mass, teacher-forced same prefix, no K128 logits or claimed exact full-vocab KL'},max_sequence=512,scope='Scoped builder fact-reviewed existing TRAIN and assistant-authored supplement, not gold. 20 fit + 6 actual correct replay. One pass, matched seed/schedule/optimizer/representation. No held or dev labels. New objective distinct from I36 crossed-source loss and I59/I64 full CE; local learning not promotion.')
 print('PLAN',base.dump(T/'training-plan.json',result),'ROWS',len(rows),'TARGET_TOKENS',sum(len(x['input_ids'])-x['response_start'] for x in rows),'FACT_TOKENS',sum(len(x['fact_positions']) for x in rows),flush=True)
 print('SUPPLEMENT',base.dump(T/'supplement-tokenization.json',dict(status='ACTUAL_SCOPED_SUPPLEMENT_TOKENIZATION',admitted=admitted,held=hold,limits='20 scoped checked and tokenized, 10 fixed selected. Four technical terms held. No gold claim.')),flush=True)
if __name__=='__main__':prepare()
