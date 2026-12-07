"""One fixed chunk-size CPU diagnostic, actual source/native states, no tuning or training."""
import hashlib,json,struct,time,resource,sys,pathlib as P,os
import numpy as np
from detached_donor import open_teacher_layer
from live_l15_probe import sha,pin,R,W,T,T_SHA
def main():
 lease=json.loads((P.Path.home()/'.cache/v100-shared-lease/lease.json').read_text())
 assert lease['kind']=='cpu' and lease['project']=='mt-pruning-platform' and lease['batch']=='r37-d01-batched-v1'
 assert '/r37-d01-batched-v1.service' in P.Path('/proc/self/cgroup').read_text()
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 old=json.loads(pin(W/'result.json','9a98d34cf14602fe0bfc099963ae5b36fbc10d84adb80721cec9f174f48236f9').read_text())
 data=json.loads(pin(W/'input-receipt.json',old['input_receipt_sha256']).read_text())
 h=[];meta=[]
 for i,r in enumerate(data['rows']):
  f=W/'capture'/f'{i}-1.bin';b=pin(f,old['capture_hashes'][f.name]).read_bytes()
  magic,nv,prompt,total,width,on=struct.unpack_from('<6i',b);assert (magic,nv,prompt,total,width,on)==(0x52333731,120832,r['prompt_tokens'],r['prompt_tokens']+1,64,1)
  off=24;pos=0
  while True:
   a,=struct.unpack_from('<i',b,off);off+=4
   if a==-1:break
   k,nt=struct.unpack_from('<2i',b,off);off+=8;assert a==pos and nt==4;pos+=k
   z={}
   for j in range(nt):
    ln,=struct.unpack_from('<i',b,off);off+=4;tag=b[off:off+ln].decode('ascii');off+=ln
    c,=struct.unpack_from('<i',b,off);off+=4;z[tag]=np.frombuffer(b,dtype='<f4',count=c,offset=off).copy();off+=c*4
   x=z['ffn_norm-15'];assert x.shape==(2048,) and np.isfinite(x).all()
   h.append(x);meta.append({'id':r['id'],'direction':r['direction'],'position':pos,'phase':'prefill' if pos<=prompt else 'fixed_prefix','state_sha256':hashlib.sha256(x.tobytes()).hexdigest()})
  assert pos==total and off==len(b)
 H=np.stack(h);assert H.shape==(10,2048)
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 pin(T,T_SHA);mf=pin(R/'r28-mask-design/out/mask-robust64.json','b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3')
 m=json.loads(mf.read_text());m=m.get('kept') or m
 reader=gguf.GGUFReader(T);d=open_teacher_layer(reader,m,teacher_sha256=T_SHA,verified_sha256=T_SHA)
 call=[];base=d.load_expert
 def load(i):call.append(i);return base(i)
 d.load_expert=load
 # No search. Same fixed10 states and same chunk16 algorithm, compare batching only.
 t=time.monotonic();scalar=np.concatenate([d(x[None]) for x in H]);st=time.monotonic()-t;sc=list(call);call.clear()
 t=time.monotonic();batch=d(H);bt=time.monotonic()-t;bc=list(call)
 err=np.linalg.norm(batch-scalar,axis=1)/np.maximum(np.linalg.norm(scalar,axis=1),1e-30);assert float(err.max())<=1e-4
 out={'status':'ACTUAL_FIXED_CHUNK_REAL_WEIGHT_DIAGNOSTIC','teacher_sha256':T_SHA,'source_result_sha256':sha(W/'result.json'),'states':meta,'n':len(H),'chunk':16,'scalar_seconds':st,'batch_seconds':bt,'scalar_expert_loads':len(sc),'batch_expert_loads':len(bc),'scalar_original_ids':sc,'batch_original_ids':bc,'max_relative_error':float(err.max()),'speedup_observed':st/bt,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'limits':['Ten states from two exposed fixed-prefix sources, prompt chunk endpoints plus first prefix; not all token states or representative training batch.','Scalar first and batch second, uncontrolled warm-cache timing; compare expert load counts as causal work, not guaranteed wall-clock gain.','No actual GPU transfer, training/backward or full model inference; no resource admission or new hyperparameter search.']}
 with (W/'batched-result.json').open('x') as f:json.dump(out,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
 print(json.dumps({k:v for k,v in out.items() if k not in ('states','scalar_original_ids','batch_original_ids','limits')},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
