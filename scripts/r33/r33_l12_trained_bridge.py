"""L12 matched fixed training: one epoch / 8 bilingual pairs, source-balanced.
Requires positive L11 actual packed-GGUF preflight; no native candidate admission.
"""
import collections as C,hashlib,json,math,pathlib as P,sys,time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from r33_l11_gradient_preflight import Bridge,partition,objective,digest,sha,pin,dump,mem,R,D,O,M
OUT=R/'r33-evidence-v1/l12-trained-bridge-v1'
def main(preflight_pin):
 pin(O/'plan.json','d4cab018962dbc3990f0d68678fbd06bfb2bf1799ce85511e95f72259beb5b8b')
 pin(O/'panel-audit.json','9fb6a2a53a1baa8723c19a50ee12e858f1b415eb355da7e25d999ae00aa033db')
 p=json.loads((O/'plan.json').read_text());q=R/'r33-evidence-v1/l11-gradient-preflight-v1/result.json';pin(q,preflight_pin);pre=json.loads(q.read_text())
 assert pre['status']=='ACTUAL_L11_FROZEN_QUANTIZED_MODEL_GRADIENT_PREFLIGHT_PASS' and pre['plan_sha256']==sha(O/'plan.json') and pre['panel_audit_sha256']==sha(O/'panel-audit.json')
 assert all(pre['arms'][a]['identity_pass'] and pre['arms'][a]['gate_gradient_after_first_update'] for a in ('single','loop'))
 assert p['rank']==4 and p['params']==18433 and p['steps']==8 and p['lr']==.001 and p['max_sequence']==160
 pin(M,p['model_sha256']);pin(D/'i61_gguf_model.py','a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35');pin(D/'i60_gguf_linear.py','f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6')
 lease=json.loads((P.Path.home()/'.cache/v100-shared-lease/lease.json').read_text());assert lease['project']=='mt-pruning-platform' and lease['kind']=='gpu' and lease['batch']==lease['unit']=='r33-l12-trained-bridge' and '/'+lease['unit']+'.service' in P.Path('/proc/self/cgroup').read_text()
 assert torch.cuda.get_device_capability()==(7,0)
 torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127)
 sys.path.insert(0,str(D));sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'))
 import gguf
 from i61_gguf_model import Store,Model
 from i60_gguf_linear import decode
 rows=p['rows'];assert len(rows)==len({x['id'] for x in rows})==len({x['article'] for x in rows})==24
 assert C.Counter((x['direction'],x['la2_role']) for x in rows)=={(d,r):n for d in ('zh-my','my-zh') for r,n in [('fit',8),('selection',4)]}
 fits={d:[x for x in rows if x['direction']==d and x['la2_role']=='fit'] for d in ('zh-my','my-zh')}
 schedule=[[a['id'],b['id']] for a,b in zip(fits['zh-my'],fits['my-zh'])]
 assert sum(len(x['input_ids'])-x['response_start'] for x in rows if x['la2_role']=='fit')==856
 OUT.mkdir(mode=0o700)
 plan=dict(status='FROZEN_L12_MATCHED_TRAINING',source_plan=sha(O/'plan.json'),panel_audit=sha(O/'panel-audit.json'),preflight=preflight_pin,model_sha256=p['model_sha256'],schedule=schedule,params=18433,optimizer='AdamW lr=.001 weight_decay=0 clip_norm=1',objective=p['loss'],seed=127,fit_tokens=856,steps=8,arm_order=['single','loop'],max_reserved_mib=15000,selection_gate=p['selection_gate'],scope='One epoch; same exact sources, steps, initial trainable tensors, optimizer and objective, measured extra compute not equalized wall time; no additional fit on historical selection or native prospective panel.')
 ph=dump(OUT/'training-plan.json',plan)
 store=Store(gguf.GGUFReader(M).tensors);model=Model(store,adapt=False).eval()
 assert len(store.used)==766 and store.bytes==11288874752 and not list(model.parameters())
 frozen={n:(x,x._version) for n,x in model.named_buffers()};fh={n:digest(x) for n,(x,_) in frozen.items()};assert fh==pre['frozen_hashes']
 bridge=Bridge();assert sum(x.numel() for x in bridge.parameters())==18433
 initial={n:x.detach().cpu().clone() for n,x in bridge.named_parameters()};ih={n:digest(x) for n,x in initial.items()};assert ih==pre['initial_hashes']
 def suffix(h,start,grad):
  for l in range(19,48):h=checkpoint(model.blocks[l],h,use_reentrant=False) if grad else model.blocks[l](h)
  return model.logits(model.norm(h)[:,start-1:-1]).reshape(-1,120832)
 prepared={};baseline={}
 # Freeze all untrained same-prefix distributions; selection targets are evaluation only.
 with torch.no_grad():
  for row in rows:
   ids=row['input_ids'];st=row['response_start'];assert 0<st<len(ids)<=160 and ids[-1]==120025
   assert hashlib.sha256(row['source'].encode()).hexdigest()==row['source_sha256'] and hashlib.sha256(row['target'].encode()).hexdigest()==row['target_sha256']
   t=torch.tensor([ids],device='cuda');x=decode(model.emb[t.reshape(-1)].contiguous(),model.emb_kind).reshape(1,len(ids),2048)
   for l in range(15):x=model.blocks[l](x)
   h0=x;h1=x
   for l in range(15,19):h1=model.blocks[l](h1)
   z=suffix(h1,st,False);target=t[0,st:].clone();ix,pr=partition(z)
   assert z.shape[0]==len(target) and torch.isfinite(z).all() and torch.isfinite(pr).all()
   baseline[row['id']]=float(F.cross_entropy(z,target))
   prepared[row['id']]=(row,h0,h1,target,ix,pr)
   del z,t
   print('ANCHOR',row['id'],row['la2_role'],baseline[row['id']],mem(),flush=True)
 dump(OUT/'baseline.json',baseline)
 receipts={};held={};factors={}
 for arm in plan['arm_order']:
  with torch.no_grad():
   for n,x in bridge.named_parameters():x.copy_(initial[n].to('cuda'));x.grad=None
  assert ih=={n:digest(x) for n,x in bridge.named_parameters()}
  opt=torch.optim.AdamW(bridge.parameters(),lr=.001,weight_decay=0);assert not opt.state
  torch.cuda.reset_peak_memory_stats();steps=[];wall=time.monotonic()
  for k,ids in enumerate(schedule):
   opt.zero_grad(set_to_none=True);details=[];start=time.monotonic()
   for id in ids:
    row,h0,h1,t,ix,pr=prepared[id];assert row['la2_role']=='fit'
    y=bridge.apply_bridge(h0,h1,model.blocks,arm,True);z=suffix(y,row['response_start'],True)
    loss,ce,kl=objective(z,t,ix,pr);assert torch.isfinite(loss)
    (.5*loss).backward()
    details.append(dict(id=id,direction=row['direction'],tokens=len(t),loss=float(loss.detach()),ce=float(ce.detach()),kl=float(kl.detach())))
    del y,z,loss,ce,kl
   grads={n:float(x.grad.float().norm()) for n,x in bridge.named_parameters() if x.grad is not None}
   assert set(grads)==set(initial) and all(math.isfinite(v) for v in grads.values()) and grads['B']>0
   if k:assert grads['A']>0 and grads['g']+grads['b']>0
   gn=float(torch.nn.utils.clip_grad_norm_(bridge.parameters(),1.));assert math.isfinite(gn) and gn>0
   opt.step();torch.cuda.synchronize();assert all(x._version==v and x.grad is None for x,v in frozen.values())
   m=mem();assert m['peak_reserved_mib']<=15000
   a=dict(step=k+1,rows=details,grads=grads,grad_norm=gn,memory=m,seconds=time.monotonic()-start);steps.append(a)
   with (OUT/(arm+'-steps.jsonl')).open('a') as f:f.write(json.dumps(a,allow_nan=False)+'\n')
   print('STEP',arm,json.dumps(a),flush=True)
  train_seconds=time.monotonic()-wall
  ad={n:x.detach().cpu().numpy().astype('<f4',copy=True) for n,x in bridge.named_parameters()};assert any(not np.array_equal(v,initial[n].numpy()) for n,v in ad.items())
  arr=b''.join(ad[n].tobytes(order='C') for n in ('A','B','g','b'));assert len(arr)==73732
  path=OUT/(arm+'-adapter.f32')
  with path.open('xb') as f:f.write(arr)
  assert path.read_bytes()==arr
  manifest=dict(schema='r33-la2-rank4-bridge-v1',arm=arm,model_sha256=p['model_sha256'],source_plan=plan['source_plan'],training_plan=ph,adapter_sha256=sha(path),bytes=len(arr),dtype='little-endian-f32',shapes=[['A',[4,2048]],['B',[2048,4]],['g',[2048]],['b',[]]],window=[15,19],rank=4,topk=8,mtp=False,gate='0.5*sigmoid(RMS(h1)@g+b)',bridge='RMS(h1) -> A -> B, norm clip .1*norm(base), float32 add then cast activation dtype',scope='Research training export; no native loader/forward equivalence yet.')
  mh=dump(OUT/(arm+'-manifest.json'),manifest);factors[arm]=dict(adapter_sha256=sha(path),manifest_sha256=mh)
  result=[]
  with torch.no_grad():
   for row in rows:
    if row['la2_role']!='selection':continue
    _,h0,h1,t,ix,pr=prepared[row['id']]
    y=bridge.apply_bridge(h0,h1,model.blocks,arm,False);z=suffix(y,row['response_start'],False);loss,ce,kl=objective(z,t,ix,pr)
    assert torch.isfinite(loss);result.append(dict(id=row['id'],direction=row['direction'],ce=float(ce),kl=float(kl),tokens=len(t),base_ce=baseline[row['id']]))
    del y,z,loss,ce,kl
  assert len(result)==8
  held[arm]=result;receipts[arm]=dict(steps=steps,train_seconds=train_seconds,fit_tokens=sum(x['tokens'] for s in steps for x in s['rows']),factors=factors[arm],memory=mem());assert receipts[arm]['fit_tokens']==856
  print('ARM',arm,json.dumps(dict(seconds=train_seconds,held=result,mem=mem())),flush=True);del opt
 assert fh=={n:digest(x) for n,(x,_) in frozen.items()} and sha(M)==p['model_sha256']
 comp={}
 for d in ('zh-my','my-zh'):
  a={x['id']:x for x in held['single'] if x['direction']==d};b={x['id']:x for x in held['loop'] if x['direction']==d};assert len(a)==4 and set(a)==set(b)
  orig=np.array([a[i]['base_ce'] for i in a]);s=np.array([a[i]['ce'] for i in a]);l=np.array([b[i]['ce'] for i in a]);assert (orig>0).all() and (s>0).all()
  def metrics(x,y):return dict(gain=float(1-y.mean()/x.mean()),worst=float(np.max((y-x)/x)),improved=int((y<x).sum()))
  comp[d]=dict(single_vs_base=metrics(orig,s),loop_vs_base=metrics(orig,l),loop_vs_single=metrics(s,l))
 passed=all(v['loop_vs_base']['gain']>=.01 and v['loop_vs_base']['worst']<=.05 and v['loop_vs_single']['gain']>=.01 and v['loop_vs_single']['worst']<=.05 for v in comp.values())
 result=dict(status='ACTUAL_L12_MATCHED_TRAINING_SELECTION_'+('PASS' if passed else 'NEGATIVE'),training_plan_sha256=ph,preflight_sha256=preflight_pin,arms=receipts,selection=held,comparison=comp,local_gate_passed=passed,admitted_for_native=False,limits='Actual one epoch teacher-forced training, historical TRAIN-derived selection only, no fresh free generation or native quantized sidecar bridge. L13 requires positive local gate and independent native implementation checks.')
 print('RESULT',dump(OUT/'result.json',result),json.dumps(comp),flush=True)
if __name__=='__main__':assert len(sys.argv)==2;main(sys.argv[1])
