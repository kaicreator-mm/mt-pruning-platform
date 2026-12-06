"""R33 B02 extension: freeze entire existing 20-row my-zh outcome-linked cohort.
Exact reference prefixes, not free generation or training. No model change."""
import pathlib as P,json,collections as C,shutil,struct,sys
import r33_evidence_import as base
R=base.R;D=base.D;O=R/'r33-evidence-v1'/'b02-outcome-myzh-v1'
P=D/'i58-primary-cohort-v1'
PINS={'panel':'93404afad0ea9cf1949691fa1b32b9e1b8077d5a2309c24875d929bb165e1c2b','baseline-verdicts':'48eb7350778d465fb63a15787b4cdb394a2d9d17d1150fdd278948a98860e5b6','baseline-result':'78cfaf53367ea09a5fb27a1e4b93a211df33b7c28fa923d53712e0ee3efc4f9e'}
MODELS={'fusion':(D/'anchor-fusion-v1/k64-q4mp.gguf',base.PINS['fusion'],base.PINS['mask']),
'primary':(D/'i56-primary-transfer-v1/primary_fusion.gguf','14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e','0a819154c0306d3208220f05d8334d706cf99797964e014706a37c179207aefc')}
def prepare():
 data,_=base.dataset();p={k:base.js(P/(k+'.json'),h) for k,h in PINS.items()}
 assert p['baseline-verdicts']['result_sha256']==PINS['baseline-result']
 v={x['id']:x for x in p['baseline-verdicts']['rows']};b={x['id']:x for x in p['baseline-result']['rows']}
 old=base.js(D/'ngram-fusion-structure-v1/plan.json',base.PINS['plan']);oldids={x['id'] for x in old['rows']}
 out=[]
 for x in p['panel']['rows']:
  if x['direction']!='my-zh':continue
  y=data[x['id']];z=v[x['id']];w=b[x['id']]
  assert y['split']=='train' and y['direction']==w['direction']==x['direction']
  assert y['source']==x['source']==w['source'] and y['target']==x['reference']==w['reference']
  assert y['source_sha256']==w['source_sha256'] and y['target_sha256']==w['target_sha256']
  n=y['response_start'];a=y['input_ids'];assert a[:n]==x['prompt_ids'] and a[-1]==120025
  assert x['id'] not in oldids and w['fusion_finish']==w['primary_fusion_finish']=='eos'
  assert len(a[n:-1])>=1 and len(a)<=512
  out.append(dict(id=x['id'],group=y['article'],direction=x['direction'],source_sha256=y['source_sha256'],target_sha256=y['target_sha256'],prompt_ids=a[:n],prefix=a[n:-1],role=z['role'],fusion=z['fusion'],primary_fusion=z['primary_fusion'],teacher=z['teacher'],fact=z['fact']))
 assert len(out)==20 and len({x['group'] for x in out})==20 and sum(len(x['prefix']) for x in out)==327
 assert C.Counter(x['role'] for x in out)=={'held':12,'retention':8}
 assert shutil.disk_usage(R).free>=30*2**30
 O.mkdir(mode=0o700)
 with (O/'inputs.txt').open('x') as f:
  f.write(str(len(out))+'\n')
  for x in out:f.write(f"{len(x['prompt_ids'])} {len(x['prefix'])}\n"+' '.join(map(str,x['prompt_ids']+x['prefix']))+'\n')
 result=dict(status='FROZEN_B02_OUTCOME_LINKED_MY_ZH_REFERENCE_PATHS',rows=out,pins=PINS,models={k:{'path':str(p),'sha256':h,'mask_sha256':m} for k,(p,h,m) in MODELS.items()},input_sha256=base.sha(O/'inputs.txt'),limits='All historical I58 my-zh sources, no sample selection by post-capture results; exact common full reference prefix excludes EOS. Exposed TRAIN research sources; prior source facts are builder scoped. No new quality or causal gate. Use full trajectory to rank candidate mask tradeoffs with retained controls; no direct training on this evaluation cohort.')
 h=base.dump(O/'plan.json',result);print('PLAN',h,'INPUT',result['input_sha256'],'POSITIONS',sum(1+len(x['prefix']) for x in out),flush=True)
def verify():
 plan=base.js(O/'plan.json');assert base.sha(O/'inputs.txt')==plan['input_sha256']
 files={}
 for name,(model,h,m) in MODELS.items():
  assert base.sha(model)==h
  q=O/name;assert len(list(q.glob('*.bin')))==len(plan['rows'])
  for i,row in enumerate(plan['rows']):
   f=q/f'{i}-1.bin';n=len(row['prompt_ids']);k=len(row['prefix'])
   with f.open('rb') as z:assert struct.unpack('<6i',z.read(24))==(0x52333231,120832,n,n+k,64,1)
   # Full record grammar, route field shapes and position progression validated by reused parser.
   count=sum(1 for _ in base.route_records(f.read_bytes(),row));assert count==k+1
   files[f'{name}/{i}-1.bin']=dict(sha256=base.sha(f),bytes=f.stat().st_size,positions=count)
 result=dict(status='ACTUAL_B02_OUTCOME_LINKED_CAPTURE',plan_sha256=base.sha(O/'plan.json'),files=files,positions_per_model=sum(1+len(x['prefix']) for x in plan['rows']),sources=len(plan['rows']),limits=plan['limits'])
 print('CAPTURE',base.dump(O/'capture-complete.json',result),'FILES',len(files),'BYTES',sum(x['bytes'] for x in files.values()),flush=True)
if __name__=='__main__':
 assert len(sys.argv)==2
 {'prepare':prepare,'verify':verify}[sys.argv[1]]()
