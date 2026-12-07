"""Real CPU diagnostic at fixed L15; historical licensed ALT train source + one reference-prefix token.
No free generation, no loss, no training. Run within source CPU lease."""
import hashlib as H,json,pathlib as P,struct,sys,time,resource,zipfile,collections,os
import numpy as np
from detached_donor import open_teacher_layer
R=P.Path.home()/'.cache/mt-pruning'
W=R/'r37-d01-live-l15-v1'; ALT=R/'r29-alt-pilot-v1'; D=R/'r32-capability-recovery-v2'
FUS=D/'anchor-fusion-v1/k64-q4mp.gguf'; T=R/'r30-fast-teacher-v1/k128-q4_k_m.gguf'
FUS_SHA='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
T_SHA='5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619'
SELECT=(('SNT.207432.4406','zh-my'),('SNT.8388.20000','my-zh'))
def sha(p):
 h=H.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):
 assert sha(p)==h,str(p);return p
def save(name,x):
 with (W/name).open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def lease():
 v=json.loads((P.Path.home()/'.cache/v100-shared-lease/lease.json').read_text())
 assert v['project']=='mt-pruning-platform' and v['kind']=='cpu' and v['batch']=='r37-d01-live-l15-v1'
 assert '/r37-d01-live-l15-v1.service' in P.Path('/proc/self/cgroup').read_text()
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
def prepare():
 lease()
 receipt=pin(ALT/'data-receipt.json','e4745ebe901b3db56eeb5ef5c809360b9b93a80da7dcb1709f724c4659871950')
 rec=json.loads(receipt.read_text());train=pin(ALT/'train.jsonl',rec['train_sha256'])
 pin(ALT/'ALT-Parallel-Corpus-20191206.zip',rec['source_hashes']['ALT-Parallel-Corpus-20191206.zip'])
 pin(ALT/'URL-train.txt',rec['source_hashes']['URL-train.txt'])
 a={x['id']:x for l in train.open() for x in [json.loads(l)]}
 official={l.split('\t',1)[0].split('.')[1] for l in (ALT/'URL-train.txt').read_text(encoding='utf-8-sig').splitlines() if l.strip()}
 meta=[];inputs=['2']
 for key,d in SELECT:
  x=a[key];n=x['response_start'];ids=x['input_ids'][:n+1]
  assert x['direction']==d and x['article'] in official and len(ids)==n+1 and n>0 and ids[-1]!=120025
  inputs.append(f'{n} 1');inputs.append(' '.join(map(str,ids)))
  meta.append({'id':key,'direction':d,'article':x['article'],'prompt_tokens':n,'prefix_tokens':1,'input_sha256':H.sha256(np.asarray(ids,dtype='<i4').tobytes()).hexdigest(),'role':'historical_ALT_train_exposed_diagnostic_not_fresh','source_review':'basic bilingual sense check of historical pair, not independent label admission'})
 (W/'input.txt').write_text('\n'.join(inputs)+'\n')
 # Full model identity once before capture/provider, no copy.
 pin(FUS,FUS_SHA);pin(T,T_SHA)
 save('input-receipt.json',{'rows':meta,'input_sha256':sha(W/'input.txt'),'historical_train_sha256':rec['train_sha256'],'teacher_sha256':T_SHA,'student_sha256':FUS_SHA,'source_pins':rec['source_hashes'],'limits':'No target score or generation. Source groups from previously trained historical ALT, no new eligibility, no training label admitted.'})
 print('SOURCE_IDENTITY_PASS',len(meta),flush=True)
def parse(path,n):
 b=path.read_bytes();magic,nv,prompt,total,width,on=struct.unpack_from('<6i',b);assert (magic,nv,prompt,total,width,on)==(0x52333731,120832,n,n+1,64,1)
 out={};off=24;pos=0
 while True:
  a,=struct.unpack_from('<i',b,off);off+=4
  if a==-1:break
  k,nt=struct.unpack_from('<2i',b,off);off+=8;assert a==pos and nt==4
  pos+=k;z={}
  for _ in range(nt):
   ln,=struct.unpack_from('<i',b,off);off+=4;name=b[off:off+ln].decode('ascii');off+=ln
   c,=struct.unpack_from('<i',b,off);off+=4;z[name]=np.frombuffer(b,dtype='<f4',count=c,offset=off).copy();off+=c*4
  if pos==n:out['prefill']=z
  if pos==n+1:out['fixed_prefix']=z
 assert off==len(b) and pos==n+1 and set(out)=={'prefill','fixed_prefix'}
 return out
def evaluate():
 lease();start=time.monotonic()
 data=json.loads((W/'input-receipt.json').read_text());assert data['teacher_sha256']==T_SHA and data['student_sha256']==FUS_SHA
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 mask_file=pin(R/'r28-mask-design/out/mask-robust64.json','b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3')
 mask=json.loads(mask_file.read_text());mask=mask.get('kept') or mask
 tr=gguf.GGUFReader(T);sr=gguf.GGUFReader(FUS)
 donor=open_teacher_layer(tr,mask,teacher_sha256=T_SHA,verified_sha256=data['teacher_sha256'])
 used={}
 def bank(reader,key):
  t={x.name:x for x in reader.tensors};p='blk.15.'
  def raw(n,i=None):
   q=t[p+n];v=q.data if i is None else q.data[i];used[key+'/'+n+'/'+str(i)]=H.sha256(v.tobytes()).hexdigest()
   return gguf.quants.dequantize(v,q.tensor_type).astype(np.float32,copy=False)
  return raw
 teacher=bank(tr,'teacher');student=bank(sr,'student');rt,bt=teacher('ffn_gate_inp.weight'),teacher('exp_probs_b')
 rs,bs=student('ffn_gate_inp.weight'),student('exp_probs_b')
 def forward(h,route,bias,raw,deleted=None):
  p=1/(1+np.exp(-np.clip(h@route.T,-80,80)));ids=np.argsort(-(p+bias),kind='stable')[:8];w=p[ids]/sum(p[ids])*2.826
  out=np.zeros_like(h);d=np.zeros_like(h)
  for i,weight in zip(ids,w):
   g,u,v=(raw('ffn_'+n+'_exps.weight',int(i)) for n in ('gate','up','down'))
   a=h@g.T;z=((a/(1+np.exp(-np.clip(a,-80,80))))*(h@u.T))@v.T;out+=z*weight
   if deleted is not None and i in deleted:d+=z*weight
  return out,d,ids,w
 norm=lambda x:float(np.linalg.norm(x))
 rows=[];captures={}
 for i,row in enumerate(data['rows']):
  path=W/'capture'/f'{i}-1.bin';captures[path.name]=sha(path)
  for phase,z in parse(path,row['prompt_tokens']).items():
   h=z['ffn_norm-15'];s_native=z['ffn_moe_out-15'];assert h.shape==(2048,) and s_native.shape==(2048,)
   begin=time.monotonic();d=donor(h[None])[0];elapsed=time.monotonic()-begin
   s,_,si,sw=forward(h,rs,bs,student);t,check,ti,tw=forward(h,rt,bt,teacher,set(range(128))-set(mask['15']))
   native_ids=z['ffn_moe_topk-15'].astype(int);native_w=z['ffn_moe_weights_scaled-15']
   assert set(si)==set(native_ids)
   weight_delta=max(abs(float(sw[j])-float(native_w[list(native_ids).index(e)])) for j,e in enumerate(si));assert weight_delta<=.005
   bridge=norm(s-s_native)/max(norm(s_native),1e-30);assert bridge<=.15
   diff=norm(d-check)/max(norm(check),1e-30);assert diff<=1e-4
   gap=t-s;r=t-s-d
   rows.append({'id':row['id'],'direction':row['direction'],'phase':phase,'current_state_sha256':H.sha256(h.tobytes()).hexdigest(),'donor_calls':int(sum(int(i) not in mask['15'] for i in ti)),'D_over_T':norm(d)/max(norm(t),1e-30),'R_over_T':norm(r)/max(norm(t),1e-30),'gap_over_T':norm(gap)/max(norm(t),1e-30),'half_donor_remaining':norm(gap-.5*d)/max(norm(gap),1e-30),'native_bridge':bridge,'router_weight_delta':weight_delta,'provider_relative_error':diff,'provider_seconds':elapsed})
 result={'status':'ACTUAL_NATIVE_CPU_CURRENT_STATE_FIXED_PREFIX_DONOR_DIAGNOSTIC','input_receipt_sha256':sha(W/'input-receipt.json'),'rows':rows,'capture_hashes':captures,'tensor_slot_hashes':used,'evaluation_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'limits':['Two exposed historical train sources only, one current source-prefill and one fixed reference-prefix state each. No free generation or teacher-forced target score.','No actual optimizer, backward or end-to-end quality; native capture is not I61 training bridge. Per-state CPU provider time is not batched training time.','D01 real diagnostic only; D02 data contract and extra-call authority remain separate.']}
 save('result.json',result);print(json.dumps({'rows':rows,'evaluation_seconds':result['evaluation_seconds'],'peak_rss_kib':result['peak_rss_kib'],'sha256':sha(W/'result.json')},ensure_ascii=False),flush=True)
if __name__=='__main__':
 {'prepare':prepare,'evaluate':evaluate}[sys.argv[1]]()
