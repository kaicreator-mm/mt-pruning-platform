"""I42 compare off/observe/deleted-only/joint source-bound oracle.
Actual token margin not semantic recovery. All controls and state gates enforced."""
import pathlib as P,sys,json,importlib.util
import numpy as np
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';I=D/'i39-source-form-route-v1';O=D/'i42-l30-joint-oracle-v1'
s=importlib.util.spec_from_file_location('route',D/'i11-task-route.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.sha(D/'i11-task-route.py')=='5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633'
p=m.rd(O/'plan.json');assert m.sha(O/'vectors.bin')==p['vectors_sha256'] and m.sha(O/'inputs.txt')==p['inputs_sha256']
a=m.rd(I/'result.json',p['source_result_sha256']);g=p['gates'];files={};rows=[]
for i,q in enumerate(p['rows']):
 rec={};logits={}
 for mode in range(4):
  f=O/'raw'/f'{i}-{mode}.json';b=f.with_suffix('.bin')
  for z in (f,b):files[str(z.relative_to(O))]=m.sha(z)
  r=m.rd(f);x=np.fromfile(b,dtype='<f4').astype(np.float64)
  assert len(x)==120832 and np.isfinite(x).all() and r['mode']==mode and r['patches']==int(mode>=2)
  assert abs(r['margin']-(x[q['preferred']]-x[q['against']]))<1e-6 and r['argmax']==int(x.argmax())
  if mode:assert max(r['hidden_rel'],r['out_rel'])<=g['state_relative']
  if mode>=2:assert r['delta_rel']<=g['delta_rel_max'] and r['target_rel']<=.05
  rec[mode]=r;logits[mode]=x
 f=I/'fusion-off'/f'{i}-0.bin';assert m.sha(f)==a['files'][str(f.relative_to(I))]
 hist=m.trace(f,len(q['prompt']),len(q['prompt'])+1,64,0)[-1][1]
 h=m.kl(hist,logits[0]);k=m.kl(logits[0],logits[1]);off,obs=rec[0],rec[1]
 witness=h<=g['historical_kl'] and k<=g['observer_kl'] and int(hist.argmax())==off['argmax']==obs['argmax']==q['expected_fusion_next'] and abs(off['margin']-obs['margin'])<=g['observer_margin_abs']
 arms={}
 for mode,label in ((2,'deleted_only'),(3,'joint')):
  r=rec[mode];delta=r['margin']-obs['margin']
  passed=delta>=g['target_gain'] if q['target'] else delta>=-g['control_drop'] and r['argmax']==obs['argmax']
  arms[label]=dict(delta=delta,gate=passed,argmax_changed=r['argmax']!=obs['argmax'],preferred_argmax=r['argmax']==q['preferred'])
 rows.append(dict(id=q['id'],variant=q['variant'],target=q['target'],witness=witness,off_historical_kl=h,observer_kl=k,arms=arms,modes=rec))
assert len(rows)==8 and len(files)==64
out=dict(status='ACTUAL_I42_SOURCE_BOUND_LOCAL_ORACLE',plan_sha256=m.sha(O/'plan.json'),files=files,rows=rows,witness_gate=all(r['witness'] for r in rows),arm_gates={a:all(r['arms'][a]['gate'] for r in rows) for a in ('deleted_only','joint')},limits=p['limits'])
print('RESULT',m.put(O/'result.json',out),json.dumps({k:out[k] for k in ('witness_gate','arm_gates','rows')}),flush=True)
