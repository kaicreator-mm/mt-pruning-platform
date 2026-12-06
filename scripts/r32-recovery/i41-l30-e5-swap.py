"""I41 bounded L30:E5 causal token diagnostic. Same-weight weakest-slot swap.
No model mutation, no claim of eight-call deployment or semantic recovery."""
import pathlib as P,sys,struct,json,hashlib,importlib.util
import numpy as np
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';I=D/'i39-source-form-route-v1';J=D/'i40-source-form-components-v1';O=D/'i41-l30-e5-swap-v1'
s=importlib.util.spec_from_file_location('route',D/'i11-task-route.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.sha(D/'i11-task-route.py')=='5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633'
def prepare():
 r=m.rd(J/'result.json','ccc41919644649081b73187fe49ebae1d0b50033ab9761ddb423ff62a44f3a9a');assert r['reconstruction_gate'] and len(r['rows'])==32
 a=m.rd(I/'result.json','79982e1f1403963d1b5ec5065cd400ba735b26c104c9b21c3a90c8467c0b2893');assert a['valid_pairs']==4
 p=m.rd(I/'plan.json',a['plan_sha256']);assert len(p['rows'])==8
 mask=m.rd(R/'r28-mask-design/out/mask-robust64.json','b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3');keep=(mask.get('kept') or mask)['30'];assert 5 not in keep and len(set(keep))==64
 model=R/'r30-fast-teacher-v1/k128-q4_k_m.gguf';assert m.sha(model)==m.MODELS['teacher'][0]
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 ts={t.name:t for t in gguf.GGUFReader(model).tensors};O.mkdir(mode=0o700)
 with (O/'expert.bin').open('xb') as f:
  f.write(struct.pack('<67i',0x49313231,30,5,*keep))
  for tag,shape in (('gate',(768,2048)),('up',(768,2048)),('down',(2048,768))):
   name=f'blk.30.ffn_{tag}_exps.weight';t=ts[name];raw=t.data[5]
   assert hashlib.sha256(raw.tobytes()).hexdigest()==r['weight_hashes'][f'teacher/{name}/5']
   v=gguf.quants.dequantize(raw,t.tensor_type).astype('<f4');assert v.shape==shape and np.isfinite(v).all();f.write(v.tobytes())
 rows=[]
 for i,q in enumerate(p['rows']):
  rr=a['rows'][i];assert rr['valid'] and (q['id'],q['variant'])==(rr['id'],rr['variant'])
  l=rr['layers'][29];assert l['layer']==30
  target=q['id'].endswith('000128') and q['variant']=='context'
  natural=q['expected_fusion_next'];other=q['other_next']
  ids=l['student_original_ids'];weights=l['student_weights'];j=min(range(8),key=lambda j:(weights[j],ids[j]))
  rows.append(dict(**q,target=target,preferred=other if target else natural,against=natural if target else other,expected_replaced=ids[j],expected_weight=weights[j]*2.826))
 assert sum(q['target'] for q in rows)==1
 with (O/'inputs.txt').open('x') as f:
  f.write('8\n')
  for q in rows:f.write(f'{len(q["prompt"])} {q["preferred"]} {q["against"]}\n'+' '.join(map(str,q['prompt']))+'\n')
 print('PLAN',m.put(O/'plan.json',dict(rows=rows,source_result_sha256=m.sha(I/'result.json'),components_sha256=m.sha(J/'result.json'),expert_sha256=m.sha(O/'expert.bin'),inputs_sha256=m.sha(O/'inputs.txt'),binary_sha256=m.sha(D/'i41-l30-e5-swap'),gates=dict(off_kl=.0001,observer_kl=.01,observer_margin_abs=.25,slot_weight_abs=.005,target_gain=.05,control_drop=.25),limits='One outcome-selected target and seven controls including same-source paraphrase; first natural token divergence not a semantic boundary; fixed-weight swap differs from additive local oracle; extra CPU expert evaluation after original eight. No independent evaluation, semantic recovery or model mutation.')),flush=True)
def analyze():
 p=m.rd(O/'plan.json');assert m.sha(O/'expert.bin')==p['expert_sha256'] and m.sha(O/'inputs.txt')==p['inputs_sha256'] and m.sha(D/'i41-l30-e5-swap')==p['binary_sha256']
 a=m.rd(I/'result.json',p['source_result_sha256']);g=p['gates'];files={};rows=[]
 for i,q in enumerate(p['rows']):
  rec={};logits={}
  for mode in range(3):
   f=O/'raw'/f'{i}-{mode}.json';b=f.with_suffix('.bin')
   for z in (f,b):files[str(z.relative_to(O))]=m.sha(z)
   r=m.rd(f);x=np.fromfile(b,dtype='<f4').astype(np.float64)
   assert len(x)==120832 and np.isfinite(x).all() and r['mode']==mode and r['patches']==int(mode==2)
   assert abs(r['margin']-(x[q['preferred']]-x[q['against']]))<1e-6 and r['argmax']==int(x.argmax());rec[mode]=r;logits[mode]=x
  f=I/'fusion-off'/f'{i}-0.bin';assert m.sha(f)==a['files'][str(f.relative_to(I))]
  hist=m.trace(f,len(q['prompt']),len(q['prompt'])+1,64,0)[-1][1]
  h=m.kl(hist,logits[0]);k=m.kl(logits[0],logits[1]);off,obs,swap=[rec[j] for j in range(3)]
  slot=obs['replaced']==swap['replaced']==q['expected_replaced'] and obs['slot']==swap['slot'] and abs(obs['weight']-swap['weight'])<1e-7 and abs(obs['weight']-q['expected_weight'])<=g['slot_weight_abs']
  witness=h<=g['off_kl'] and k<=g['observer_kl'] and int(hist.argmax())==off['argmax']==obs['argmax']==q['expected_fusion_next'] and abs(off['margin']-obs['margin'])<=g['observer_margin_abs']
  delta=swap['margin']-obs['margin']
  passed=delta>=g['target_gain'] if q['target'] else delta>=-g['control_drop'] and swap['argmax']==obs['argmax']
  rows.append(dict(id=q['id'],variant=q['variant'],target=q['target'],witness_gate=witness,slot_gate=slot,local_margin_gate=passed,margin_delta=delta,off_historical_kl=h,observer_kl=k,modes=rec))
 assert len(files)==48
 out=dict(status='ACTUAL_I41_SINGLE_POSITION_FIXED_WEIGHT_SWAP',plan_sha256=m.sha(O/'plan.json'),files=files,rows=rows,witness_gate=all(x['witness_gate'] and x['slot_gate'] for x in rows),local_margin_gate=all(x['local_margin_gate'] for x in rows),limits=p['limits'])
 print('RESULT',m.put(O/'result.json',out),json.dumps({k:out[k] for k in ('witness_gate','local_margin_gate','rows')}),flush=True)
if __name__=='__main__':{'prepare':prepare,'analyze':analyze}[sys.argv[1]]()
