"""I39: actual I38 output-branch routing, same target prefix, no new weights.
First natural token difference need not be the semantic term boundary.
"""
import hashlib,importlib.util,json,pathlib as P,sys,collections
import numpy as np
from tokenizers import Tokenizer
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2'
I=D/'i38-lexical-paraphrase-v1';U=R/'r32-i38-lexical-paraphrase-v1';O=D/'i39-source-form-route-v1'
CASES={'000128':'recovered','000141':'recovered','000035':'collateral_regression','000329':'retained_control'}
MODELS={'teacher':('5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619',128),'fusion':('a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170',64)}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_bytes())
def put(p,x):
 with p.open('x') as f:json.dump(x,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
 return sha(p)
def mod(name,path,h):
 assert sha(path)==h
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def prepare():
 m=mod('paired',D/'i36_paired_analysis.py','4542748abfbf7d91bfc7f631dbb43dada24b700a7896840bf87cd6650b6ea888')
 a=rd(I/'result.json','2b5dd75d521a57cba45937a0dca63d9b812881eba619a78ff328ef413a12a553')
 panel=rd(I/'panel.json','e2b18dcadbdcefc36034abaf62dbcfd477c7ba6da033546a9b3f792cfaf0c78d')['rows'];by={x['id']:x for x in panel};files={}
 z=m.load_arm(U,'fusion',panel,MODELS['fusion'][0],files)
 assert len(files)==39 and all(a['files'][k]==h for k,h in files.items())
 tp=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json'
 assert sha(tp)=='ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7';tok=Tokenizer.from_file(str(tp))
 rows=[];pairs=[]
 for suffix,role in CASES.items():
  i='gemini-scale01-zh-my-'+suffix
  original,para=[z[i+':'+v][0] for v in ('context','paraphrase')]
  assert original['finish']==para['finish']=='eos'
  aa,bb=original['raw_tokens'],para['raw_tokens']
  n=next((j for j,(x,y) in enumerate(zip(aa,bb)) if x!=y),min(len(aa),len(bb)))
  assert n<min(len(aa),len(bb)) and aa[n]!=bb[n] and aa[n]!=120025 and bb[n]!=120025
  prefix=aa[:n];assert prefix==bb[:n]
  pair=dict(id=i,role=role,common_output_tokens=n,common_output_text=tok.decode(prefix),next_context=aa[n],next_paraphrase=bb[n],context_continuation=tok.decode(aa[n:n+12]),paraphrase_continuation=tok.decode(bb[n:n+12]))
  pairs.append(pair)
  for v,rec in [('context',original),('paraphrase',para)]:
   p=by[i+':'+v]['prompt_ids']+prefix;next_id=rec['raw_tokens'][n]
   assert len(p)+1<=512
   rows.append(dict(id=i,role=role,variant=v,prompt=p,forced=[next_id],expected_fusion_next=next_id,other_next=bb[n] if v=='context' else aa[n],raw_response_sha256=rec['response_sha256']))
 O.mkdir(mode=0o700)
 with (O/'inputs.txt').open('x') as f:
  f.write(str(len(rows))+'\n')
  for q in rows:f.write(f'{len(q["prompt"])} 1\n'+' '.join(map(str,q['prompt']+q['forced']))+'\n')
 print('PLAN',put(O/'plan.json',dict(rows=rows,pairs=pairs,models=MODELS,inputs_sha256=sha(O/'inputs.txt'),source_result_sha256=sha(I/'result.json'),verified_baseline_files=files,limits='Four observed I38 source pairs selected for mechanism diagnosis, not independent. Equal target prefix within source pair, source prompts differ. Natural first divergence may precede lexical fact. Teacher forced student prefix, not teacher free path. Observer controls mandatory; no causal attribution or mask change.')),flush=True)
def analyze():
 m=mod('route',D/'i11-task-route.py','5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633')
 p=rd(O/'plan.json');assert sha(O/'inputs.txt')==p['inputs_sha256']
 mask=m.rd(R/'r28-mask-design/out/mask-robust64.json','b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3');mask=mask.get('kept') or mask
 files={};rows=[];all_routes={}
 for i,q in enumerate(p['rows']):
  n=len(q['prompt']);caps={};controls={}
  for a,(_,w) in MODELS.items():
   out={}
   for mode,on in [('off',0),('on',1)]:
    f=O/(a+'-'+mode)/f'{i}-{on}.bin';files[str(f.relative_to(O))]=sha(f);out[mode]=m.trace(f,n,n+1,w,on)[-1]
   x,y=out['off'][1],out['on'][1];k=m.kl(x,y);arg=int(x.argmax());onarg=int(y.argmax())
   controls[a]=dict(off_argmax=arg,on_argmax=onarg,observer_kl=k,observer_pass=arg==onarg and k<=.01,actual_fusion_witness=arg==q['expected_fusion_next'] if a=='fusion' else None,expected_minus_other=float(x[q['expected_fusion_next']]-x[q['other_next']]))
   caps[a]=out['on'][2]
  valid=all(c['observer_pass'] for c in controls.values()) and controls['fusion']['actual_fusion_witness']
  layers=[]
  for l in range(1,48):
   k=str(l);keep=mask[k];assert len(keep)==len(set(keep))==64
   t,s=caps['teacher'],caps['fusion'];ti=list(map(int,t['ffn_moe_topk-'+k]));si=[keep[e] for e in map(int,s['ffn_moe_topk-'+k])]
   tw=t['ffn_moe_weights_scaled-'+k];sw=s['ffn_moe_weights_scaled-'+k];assert len(set(ti))==len(set(si))==8 and np.isclose(sum(tw),2.826,atol=1e-4) and np.isclose(sum(sw),2.826,atol=1e-4)
   removed=[dict(expert=e,fraction=float(w/sum(tw))) for e,w in zip(ti,tw) if e not in keep]
   layers.append(dict(layer=l,teacher_ids=ti,student_original_ids=si,teacher_weights=[float(w/sum(tw)) for w in tw],student_weights=[float(w/sum(sw)) for w in sw],removed=removed,removed_mass=sum(x['fraction'] for x in removed),overlap=len(set(ti)&set(si))))
  all_routes[(q['id'],q['variant'])]=layers
  rows.append(dict(id=q['id'],variant=q['variant'],role=q['role'],valid=valid,controls=controls,layers=layers))
 pairs=[]
 for pair in p['pairs']:
  i=pair['id'];z=[r for r in rows if r['id']==i];assert len(z)==2
  a,b=[all_routes[(i,v)] for v in ('context','paraphrase')]
  layers=[]
  for x,y in zip(a,b):
   assert x['layer']==y['layer']
   layers.append(dict(layer=x['layer'],teacher_route_overlap=len(set(x['teacher_ids'])&set(y['teacher_ids'])),fusion_route_overlap=len(set(x['student_original_ids'])&set(y['student_original_ids'])),removed_mass_delta=y['removed_mass']-x['removed_mass'],teacher_removed_context_only=sorted({e['expert'] for e in x['removed']}-{e['expert'] for e in y['removed']})))
  pairs.append(dict(**pair,valid=all(r['valid'] for r in z),layers=layers))
 # No ranking by unverified pairs or interpreting removed mass as causal contribution.
 assert len(files)==32 and len(rows)==8 and len(pairs)==4
 result=dict(status='ACTUAL_I39_NATURAL_BRANCH_ROUTE_DIAGNOSTIC',plan_sha256=sha(O/'plan.json'),files=files,rows=rows,pairs=pairs,valid_pairs=sum(x['valid'] for x in pairs),limits=p['limits'])
 print('RESULT',put(O/'result.json',result),json.dumps(dict(valid_pairs=result['valid_pairs'],controls=[{k:r[k] for k in ('id','variant','valid','controls')} for r in rows])),flush=True)
if __name__=='__main__':{'prepare':prepare,'analyze':analyze}[sys.argv[1]]()
