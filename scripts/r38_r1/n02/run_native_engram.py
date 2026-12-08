"""Actual native Engram model witness, fixture weights + lawful fit support.
Single process/context/sequence; no training or held data, no free generation.
"""
import hashlib,json,os,pathlib as P,subprocess,sys,time,re
import numpy as np
from build_native_engram import sha,pin
from support_lookup import Support,decimal_alias,signature
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda'
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def run(S,O):
 t0=time.monotonic();c=json.loads((S/'final-research-contract.json').read_text());fit=[r for r in c['rows'] if r['role']=='fit'];assert len(fit)==110
 model=P.Path(c['baseline']['models']['student']['host_path']);pin(model,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
 orig=B/'libllama.so.1.1.0';pin(orig,'8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110')
 new=S/'native-build/libllama.so.1.1.0';pin(new,'13f738d4664df07f41a8957d1f6471530de258233b306cc6122c83e87aff1e8e')
 O.mkdir(mode=0o700);wanted={a['source_id'].removeprefix('ALT:'):a for a in fit};data={}
 for path in ('r29-alt-scale-v1/train.tokens.jsonl','r30-distill-v3/data/train.jsonl'):
  for line in (R/path).open():
   row=json.loads(line)
   if row['id'] in wanted:data[row['id']]=row
 assert len(data)==110 and set(data)==set(wanted)
 for i,row in data.items():
  a=wanted[i];assert hashlib.sha256(canonical(row['input_ids'])).hexdigest()==a['token_record_sha256'] and row['article']==a['group'].removeprefix('ALT_ARTICLE:') and row['direction']==a['direction']
 import transformers,torch
 tk=c['baseline']['models']['tokenizer'];td=P.Path(tk['host_path']);pin(td/'tokenizer.json',tk['tokenizer_json_sha256']);pin(td/'tokenizer_config.json',tk['tokenizer_config_sha256'])
 tok=transformers.AutoTokenizer.from_pretrained(str(td),local_files_only=True,trust_remote_code=False)
 aliases={}
 for i in {i for r in data.values() for i in r['input_ids']}:
  x=decimal_alias(tok.decode([i],skip_special_tokens=False,clean_up_tokenization_spaces=False))
  if x is not None:aliases[i]=x
 support=Support([(wanted[i]['group'],r['input_ids']) for i,r in data.items()],aliases)
 assert support.stats()['2']['keys']==2636 and support.stats()['3']['keys']==5197
 # Inference support uses >=2 distinct fit groups, no current-group exclusion.
 # This technical witness uses fit tokens, not the held panel.
 supported=[]
 for n in (2,3):
  for k,g in sorted(support.groups[n].items()):
   if len(g)>=2 and support.buckets[n][signature(n,k)]=={k}:supported.append((n,k))
 assert len(supported)==2763
 def support_bytes(enable):
  lines=[str(len(aliases))]+[f'{i} {a.encode().hex()}' for i,a in sorted(aliases.items())]
  lines+=[str(len(supported) if enable else 0)]
  if enable:lines+=[' '.join(map(str,[n,*[s.encode().hex() for s in k]])) for n,k in supported]
  return ('\n'.join(lines)+'\n').encode()
 # Exactly the production parameter layout, deterministic synthetic fixture,
 # NOT the two-step transient model and NOT a qualified trained adapter.
 from memory import EngramLite
 torch.manual_seed(127);m=EngramLite().eval()
 table=m.table.weight.detach().numpy().astype('<f2')
 base=np.concatenate([m.key.weight.detach().numpy().ravel(),m.value.weight.detach().numpy().ravel(),m.query.weight.detach().numpy().ravel(),np.zeros(2049,dtype='<f4')]).astype('<f4')
 other=base.copy();other[-1]=.25
 assets={}
 for name,params,enable in [('zero',base,True),('nonzero',other,True),('reject',other,False)]:
  d=O/(name+'-assets');d.mkdir(mode=0o700)
  (d/'table.f16').write_bytes(table.tobytes());(d/'projection.f32').write_bytes(params.tobytes());(d/'support.txt').write_bytes(support_bytes(enable))
  assets[name]={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(d.iterdir())}
 selected=[max((r for r in fit if r['direction']==d),key=lambda r:(r['tokens'],r['source_id'])) for d in ('my-zh','zh-my')]
 lines=['2'];seqs=[];meta=[]
 for i,a in enumerate(selected):
  ids=data[a['source_id'].removeprefix('ALT:')]['input_ids'];assert len(ids)==a['tokens']
  seqs.append(ids);lines.append(' '.join(map(str,[i,len(ids),*ids])))
  r=support.sequence(ids);meta.append({'direction':a['direction'],'group':a['group'],'tokens':len(ids),'supported_orders':sum(sum(z[1])//2 for z in r),'token_record_sha256':a['token_record_sha256']})
 inp=O/'inputs.txt';inp.write_text('\n'.join(lines)+'\n')
 exe=O/'witness';src=S/'native_engram_witness.cpp'
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 cmd=[str(C/'bin/x86_64-conda-linux-gnu-g++'),'-std=c++17','-O2','-I'+str(R/'r28-flex/llama.cpp/include'),'-I'+str(R/'r28-flex/llama.cpp/ggml/include'),str(src),'-L'+str(B),'-lllama','-lggml','-lggml-cpu','-lggml-cuda','-lggml-base','-Wl,-rpath-link,'+str(B),str(C/'targets/x86_64-linux/lib/stubs/libcuda.so'),'-ldl','-o',str(exe)]
 subprocess.run(cmd,env=env,check=True,timeout=90)
 plan={'model_sha256':sha(model),'original_library_sha256':sha(orig),'engram_library_sha256':sha(new),'source_sha256':sha(src),'runner_sha256':sha(exe),'input_sha256':sha(inp),'assets':assets,'fit_rows':meta,'arms':['original','off','zero','nonzero','reject'],'same_schedule_off_zero_reject':'BIT_EXACT','nonzero_min_relative_l2':1e-7,'lookup_counts':'exact Python per batch including rewind/reset','cache_comparison':'same-schedule reset/rewind exact; cross-shape error reported, not L01 qualification','scope':'single context process, fixture table and projection weights, exact fit-only support; no learned native adapter or quality claim'}
 (O/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
 def expected_counts(enable):
  rows=[]
  for ids in seqs:
   s=support.sequence(ids)
   c=[sum(v[1])//2 if enable else 0 for v in s]
   for chunk,start,end in [(32,0,len(ids)),(1,0,len(ids)),(1,len(ids)-4,len(ids)),(32,0,len(ids))]:
    for p in range(start,end,chunk):
     n=min(chunk,end-p);rows.append((p,n,sum(c[p:p+n])))
  return rows
 def cmp(a,b):
  x=a.astype(np.float64);y=b.astype(np.float64)
  return {'relative_l2':float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)),'argmax_equal':bool(a.argmax()==b.argmax()),'bit_exact':bool(a.tobytes()==b.tobytes())}
 results={};logits={}
 for name,lib,mode in [('original',orig,'off'),('off',new,'off'),('zero',new,'on'),('nonzero',new,'on'),('reject',new,'on')]:
  t=time.monotonic();e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE='off',MT_R32_FFN_LOOP_MODE='off',MT_R38_ENGRAM_MODE=mode,LD_LIBRARY_PATH=str(lib.parent)+':'+str(B)+':'+str(C/'lib'))
  if mode=='on':e['MT_R38_ENGRAM_ASSETS']=str(O/(name+'-assets'))
  else:e.pop('MT_R38_ENGRAM_ASSETS',None)
  log=O/(name+'.log');peak=0
  with log.open('x') as f:
   proc=subprocess.Popen([str(exe),str(model),str(inp),str(O/name),str(lib),'0'],env=e,stdout=f,stderr=subprocess.STDOUT)
   try:
    while proc.poll() is None:
     assert time.monotonic()-t<120
     q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
     if q.returncode==0:peak=max(peak,int(q.stdout.strip().splitlines()[0]))
     time.sleep(.5)
   finally:
    if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
  txt=log.read_text();counts=[tuple(map(int,v)) for v in re.findall(r'^R38_ENGRAM_LOOKUP (\d+) (\d+) (\d+)$',txt,re.M)]
  r={'exit':proc.returncode,'seconds':round(time.monotonic()-t,3),'peak_sampled_mib':peak,'log_sha256':sha(log),'lookup_batches':len(counts),'lookup_orders':sum(x[2] for x in counts),'lookup_counts_equal':counts==(expected_counts(name!='reject') if mode=='on' else []),'asset_loads':len(re.findall(r'^R38_ENGRAM_ASSET ',txt,re.M))}
  if proc.returncode==0:
   files=sorted((O/name).glob('*.f32'));assert len(files)==8
   logits[name]={f.stem:np.fromfile(f,dtype='<f4') for f in files};assert all(x.shape==(120832,) and np.isfinite(x).all() for x in logits[name].values())
   r['logits_hashes']={f.name:sha(f) for f in files}
  results[name]=r;print('ARM',name,json.dumps(r),flush=True)
  if proc.returncode!=0:break
 gates={'all_arms':len(logits)==5};parity={};cache={}
 if gates['all_arms']:
  parity={n:{k:cmp(logits['original'][k],v) for k,v in logits[n].items()} for n in ('off','zero','nonzero','reject')}
  cache={n:[{'row':i,'reset':cmp(v[f'{i}-chunk'],v[f'{i}-reset']),'rewind':cmp(v[f'{i}-token'],v[f'{i}-rewind']),'chunk_token':cmp(v[f'{i}-chunk'],v[f'{i}-token'])} for i in range(2)] for n,v in logits.items()}
  gates.update(off_exact=all(x['bit_exact'] for x in parity['off'].values()),zero_exact=all(x['bit_exact'] for x in parity['zero'].values()),rejected_exact=all(x['bit_exact'] for x in parity['reject'].values()),nonzero_effect=all(parity['nonzero'][f'{i}-chunk']['relative_l2']>1e-7 for i in range(2)),lookup=all(r['lookup_counts_equal'] and r['asset_loads']==(1 if n in ('zero','nonzero','reject') else 0) for n,r in results.items()),cache=all(x['reset']['bit_exact'] and x['rewind']['bit_exact'] for rows in cache.values() for x in rows),memory=all(0<r['peak_sampled_mib']<=16384 for r in results.values()))
 result={'status':'ACTUAL_NATIVE_ENGRAM_TECHNICAL_PASS' if all(gates.values()) else 'ACTUAL_NATIVE_ENGRAM_TECHNICAL_NEGATIVE','plan_sha256':sha(O/'plan.json'),'arms':results,'parity':parity,'cache':cache,'gates':gates,'wall_seconds':round(time.monotonic()-t0,3),'new_free_generation_requests':0,'evaluation_rows':0,'trained_candidate':False,'limits':plan['scope']}
 (O/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print('RESULT',json.dumps(gates),flush=True)
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
