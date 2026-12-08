"""Exact native runtime technical witness using two admitted fit sequences.
Deterministic fixture sidecars, not learned candidate. No free generation."""
import hashlib,json,os,pathlib as P,subprocess,sys,time
import numpy as np
from build_native_state import sha,pin
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda'
def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def run(S,O):
 t=time.monotonic();c=json.loads((S/'final-research-contract.json').read_text())
 model=P.Path(c['baseline']['models']['student']['host_path']);pin(model,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
 original=B/'libllama.so.1.1.0';new=S/'build/libllama.so.1.1.0';pin(original,'8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110');pin(new,'d4966833755243b395f29b77cffb2cb45813f92617dd6fc0d9de1cc0579b4e80')
 O.mkdir(mode=0o700);f=[r for r in c['rows'] if r['role']=='fit']
 selected=[max((r for r in f if r['direction']==d),key=lambda r:(r['tokens'],r['source_id'])) for d in ('my-zh','zh-my')]
 want={a['source_id'].removeprefix('ALT:'):a for a in selected};data={}
 for n in ('r29-alt-scale-v1/train.tokens.jsonl','r30-distill-v3/data/train.jsonl'):
  for l in (R/n).open():
   r=json.loads(l)
   if r['id'] in want:data[r['id']]=r
 assert len(data)==2
 lines=['2'];meta=[]
 for i,a in enumerate(selected):
  r=data[a['source_id'].removeprefix('ALT:')];ids=r['input_ids']
  assert hashlib.sha256(canonical(ids)).hexdigest()==a['token_record_sha256'] and len(ids)==a['tokens']
  lines.append(' '.join(map(str,[i,len(ids),*ids])))
  meta.append({'direction':a['direction'],'group':a['group'],'tokens':len(ids),'token_record_sha256':a['token_record_sha256']})
 inp=O/'inputs.txt';inp.write_text('\n'.join(lines)+'\n')
 rng=np.random.default_rng(127)
 a=rng.uniform(-1/np.sqrt(2048),1/np.sqrt(2048),8192).astype('<f4');b=rng.normal(0,.01,8192).astype('<f4')
 zero=np.concatenate([a,b,np.zeros(2049,dtype='<f4')]).astype('<f4')
 other=zero.copy();other[16384:18432]=rng.normal(0,.0005,2048);other[-1]=.125
 for n,w in [('zero',zero),('nonzero',other)]:assert w.size==18433;(O/(n+'.f32')).write_bytes(w.tobytes())
 src=S/'native_cache_witness.cpp';exe=O/'witness'
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 cmd=[str(C/'bin/x86_64-conda-linux-gnu-g++'),'-std=c++17','-O2','-I'+str(R/'r28-flex/llama.cpp/include'),'-I'+str(R/'r28-flex/llama.cpp/ggml/include'),str(src),'-L'+str(B),'-lllama','-lggml','-lggml-cpu','-lggml-cuda','-lggml-base','-Wl,-rpath-link,'+str(B),str(C/'targets/x86_64-linux/lib/stubs/libcuda.so'),'-ldl','-o',str(exe)]
 subprocess.run(cmd,env=env,check=True,timeout=90)
 # Tolerances fixed before model outputs: bit identity original/off same batch;
 # zero gate same-batch 1e-5; chunk/token/rewind 2% rel L2, top1 identical
 # reported separately (strict on same-shape identity, no quality from teacher forcing).
 plan={'model_sha256':sha(model),'original_sha256':sha(original),'new_sha256':sha(new),'source_sha256':sha(src),'runner_sha256':sha(exe),'fit_rows':meta,'inputs_sha256':sha(inp),'fixture_sidecars':{n:sha(O/(n+'.f32')) for n in ('zero','nonzero')},'arms':['original','off','zero','nonzero'],'same_batch_off':'BIT_EXACT','same_batch_zero_rel_l2_max':1e-5,'cache_rel_l2_max':.02,'reset':'BIT_EXACT','rewind_same_shape':'relative L2 <=.02','context':2048,'chunk':32,'new_free_generation_requests':0,'scope':'technical teacher-forced native cache only; synthetic repeated admitted prefix for max context; not packed-vs-native trained sidecar numerical parity'}
 (O/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
 runs={};out={}
 def arm(n,mode,lib,side=None):
  e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE=mode,MT_R32_FFN_LOOP_MODE='off',LD_LIBRARY_PATH=str(lib.parent)+':'+str(B)+':'+str(C/'lib'))
  if side:e['MT_R38_LOOP_SIDECAR']=str(O/(side+'.f32'))
  else:e.pop('MT_R38_LOOP_SIDECAR',None)
  t0=time.monotonic();peak=0
  log=O/(n+'.log')
  with log.open('x') as h:
   p=subprocess.Popen([str(exe),str(model),str(inp),str(O/n),str(lib),'1' if n=='nonzero' else '0'],env=e,stdout=h,stderr=subprocess.STDOUT)
   try:
    while p.poll() is None:
     assert time.monotonic()-t0<180
     q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
     if q.returncode==0:peak=max(peak,int(q.stdout.strip().splitlines()[0]))
     time.sleep(.5)
    assert p.returncode==0,(n,p.returncode,str(log))
   finally:
    if p.poll() is None:p.terminate();p.wait(timeout=15)
  files=sorted((O/n).glob('*.f32'));assert len(files)==(9 if n=='nonzero' else 8)
  rows={}
  for f in files:
   x=np.fromfile(f,dtype='<f4');assert x.shape==(120832,) and np.isfinite(x).all();rows[f.stem]=x
  out[n]=rows
  runs[n]={'peak_sampled_mib':peak,'seconds':round(time.monotonic()-t0,3),'log_sha256':sha(log),'logits_hashes':{f.name:sha(f) for f in files},'actual_context2048':n=='nonzero','log_kv_lines':[l.strip() for l in log.read_text().splitlines() if ('KV' in l or 'kv cache' in l.lower()) and ('MiB' in l or 'size' in l.lower())][:12]}
  print('ARM',n,json.dumps(runs[n]),flush=True)
 def cmp(a,b):
  x=a.astype(np.float64);y=b.astype(np.float64)
  return {'relative_l2':float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)),'max_abs':float(np.max(np.abs(x-y))),'bit_exact':bool(a.tobytes()==b.tobytes()),'argmax_equal':bool(a.argmax()==b.argmax())}
 arm('original','off',original);arm('off','off',new);arm('zero','loop',new,'zero');arm('nonzero','loop',new,'nonzero')
 parity={n:[cmp(out['original'][f'{i}-chunk'],out[n][f'{i}-chunk']) for i in range(2)] for n in ('off','zero','nonzero')}
 cache={n:[{'row':i,'chunk_token':cmp(out[n][f'{i}-chunk'],out[n][f'{i}-token']),'token_rewind':cmp(out[n][f'{i}-token'],out[n][f'{i}-rewind']),'chunk_reset':cmp(out[n][f'{i}-chunk'],out[n][f'{i}-reset'])} for i in range(2)] for n in out}
 gates={'off_exact':all(x['bit_exact'] and x['argmax_equal'] for x in parity['off']),'zero_identity':all(x['relative_l2']<=1e-5 and x['argmax_equal'] for x in parity['zero']),'nonzero_effect':all(x['relative_l2']>1e-7 for x in parity['nonzero']),'cache':all(x['chunk_token']['relative_l2']<=.02 and x['token_rewind']['relative_l2']<=.02 and x['chunk_reset']['bit_exact'] for rows in cache.values() for x in rows),'memory':all(0<r['peak_sampled_mib']<=16384 for r in runs.values()),'full_context':runs['nonzero']['actual_context2048']}
 result={'status':'ACTUAL_NATIVE_TECHNICAL_WITNESS_PASS' if all(gates.values()) else 'ACTUAL_NATIVE_TECHNICAL_WITNESS_NEGATIVE','plan_sha256':sha(O/'plan.json'),'runs':runs,'parity':parity,'cache':cache,'gates':gates,'wall_seconds':round(time.monotonic()-t,3),'new_free_generation_requests':0,'quality':'NOT_RUN','trained_candidate':False,'native_vs_packed_numerical_parity':'NOT_RUN','limits':plan['scope']}
 (O/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print('RESULT',json.dumps({'status':result['status'],'gates':gates,'seconds':result['wall_seconds']}),flush=True)
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
