"""Bound per-arm runtime and gate collection. Launch remains disabled by the active controller."""
import pathlib as P,os,re,json,subprocess,sys,time,hashlib,signal
from complete_repair_controller import sha,write,output_identity,route_gate
from compare_route_audit import parse
def pin(R,x):
 p=R/x['path'];assert p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],str(p);return p
def environment(R,c,out):
 e=dict(os.environ)
 for k in list(e):
  if k.startswith(('MT_R','GGML_CUDA_','R38_T01_','LD_PRELOAD','LD_AUDIT')):e.pop(k)
 a=c['arm'];enabled=c['mode'] in ('trained','zero','reject')
 e.update(CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE='loop' if a.startswith('loop_') and enabled else 'off',MT_R32_FFN_LOOP_MODE='off',MT_R38_ENGRAM_MODE='on' if a.startswith('engram_') and enabled else 'off')
 libs=[R/c[k]['path'] for k in ('allocator','cuda','llama')]
 B=R/'r28-flex/build/bin';C=R/'r20-r1/conda/lib'
 dirs=list(dict.fromkeys([*(p.parent for p in libs if p.parent!=B),B,C]))
 for selected in libs:
  candidates=[d/selected.name for d in dirs if (d/selected.name).is_file()]
  assert candidates and candidates[0].resolve()==selected.resolve(),('library precedence',selected,candidates)
 e['LD_LIBRARY_PATH']=':'.join(map(str,dirs))
 if enabled and a.startswith('loop_'):
  assert len(c['assets'])==1
  e['MT_R38_LOOP_SIDECAR']=str(pin(R,next(iter(c['assets'].values()))))
 if enabled and a.startswith('engram_'):
  assets=[pin(R,x) for x in c['assets'].values()];assert len(assets)==3 and len({p.parent for p in assets})==1
  e['MT_R38_ENGRAM_ASSETS']=str(assets[0].parent)
  if c['observer']=='local_callback':e['MT_R38_BRIDGE_GATHER']=str(out/'gather.f32')
 if c['observer']=='none':e['R38_T01_CAUSAL_DIRECT']='1'
 return e
def command(R,c,out,causal_runner):
 r=pin(R,causal_runner if c['observer']=='none' else c['runner'])
 return [str(r),str(pin(R,c['model'])),str(pin(R,c['inputs'])),str(out/'outputs'),str(pin(R,c['llama'])),'1' if c['full_context'] else '0',str(pin(R,c['cuda'])),str(pin(R,c['allocator']))]
def gpu_mib():
 q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
 a=q.stdout.strip().splitlines();assert len(a)==1
 return int(a[0])
def monitor(proc,sample=gpu_mib,limit=16384,seconds=360,sleep=time.sleep,clock=time.monotonic):
 start=clock();peak=0;samples=0
 try:
  while proc.poll() is None:
   if clock()-start>seconds:raise RuntimeError('arm watchdog')
   m=sample();samples+=1;peak=max(peak,m)
   if m>limit:raise RuntimeError('VRAM limit')
   sleep(.25)
  if proc.returncode!=0:raise RuntimeError('model process exit '+str(proc.returncode))
  if not samples or not 0<peak<=limit:raise RuntimeError('no positive resource evidence')
 finally:
  if proc.poll() is None:
   proc.terminate()
   try:proc.wait(timeout=10)
   except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
 return {'peak_sampled_mib':peak,'samples':samples,'seconds':clock()-start}
def log_controls(log,c):
 txt=log.read_text();lines=txt.splitlines();assert lines.count('PASS')==1
 # Verify actual KV allocation per logical layer and total bytes, not just advertised model layers.
 loop=c['arm'].startswith('loop_') and c['mode']!='off';n=52 if loop else 48
 layers=[int(m[1]) for l in lines if (m:=re.search(r'llama_kv_cache: layer\s+(\d+): dev = CUDA0\s*$',l))]
 assert layers==list(range(n)),('KV layer evidence',layers)
 size=[float(m[1]) for l in lines if (m:=re.search(r'llama_kv_cache:.*CUDA0 KV buffer size =\s*([\d.]+) MiB',l))]
 assert size==[208.0 if loop else 192.0],size
 if c['mode'] in ('original','off'):assert not any(l.startswith(('R38_ENGRAM_ASSET ','R38_ENGRAM_LOOKUP ','R38_BRIDGE_INDEX ')) for l in lines)
 if c['arm'].startswith('engram_') and c['mode'] not in ('original','off'):
  assert any(l.startswith('R38_ENGRAM_LOOKUP ') for l in lines) or (c['observer']=='local_callback' and any(l.startswith('R38_BRIDGE_INDEX ') for l in lines))
 if c['full_context']:assert lines.count('MAX_CONTEXT 2048 complete')==1
 if c['observer']=='none':assert [l for l in lines if l.startswith('R38_CAUSAL_PASS ')]==[f'R38_CAUSAL_PASS {i} 16 32' for i in range(4)]
 return {'logical_kv_layers':n,'kv_mib':size[0],'causal_suffix_same_batch':c['observer']=='none','max_context':2048 if c['full_context'] else None,'off_no_engram_lookup_log':c['mode'] in ('original','off')}
def outputs(out,c,panel):
 from repair_direct_gates import expected,read
 fs={p.name:p for p in (out/'outputs').glob('*.f32')};assert set(fs)==expected(panel,c['full_context'])
 for p in fs.values():read(p)
 return {k:sha(p) for k,p in fs.items()}
def expected_batches(panel,full):
 # Frozen input row length from the actual panel records, never infer from logits positions.
 keys=set()
 for i,r in enumerate(panel['rows']):
  n=r['tokens'];assert isinstance(n,int) and n>=32
  for name,chunk,start in [('chunk',32,0),('token',1,0),('reset',32,0),('rewind',1,n-4)]:
   for p in range(start,n,chunk):keys.add((i,name,p,min(chunk,n-p)))
 if full:keys.update((4,'context',p,32) for p in range(0,2048,32))
 return keys
def gate(R,c,out,prior_root,panel):
 from repair_direct_gates import audit
 got=outputs(out,c,panel);controls=log_controls(out/'run.log',c);kind=c['id'].split('__')[0];a=c['arm'];direct=prior_root/('direct_repaired__'+a)
 if kind=='direct_repaired':
  if c['mode'] in ('original','off'):
   assert output_identity(got,c['historical_outputs'])['pass']
   base=out/'outputs' if c['mode']=='original' else prior_root/'direct_repaired__original/outputs'
   if c['mode']=='off':
    assert output_identity(got,json.loads((prior_root/'direct_repaired__original/result.json').read_text())['hashes'])['pass']
   g=audit(panel,out/'outputs',base,True);write(out/'numeric.json',g);assert g['pass']
  else:
   g=audit(panel,out/'outputs',prior_root/'direct_repaired__original/outputs',c['mode'] in ('zero','reject'));write(out/'numeric.json',g);assert g['pass']
   if c['mode']=='trained':
    baseline=json.loads((prior_root/'direct_repaired__original/result.json').read_text())['hashes']
    assert any(got[k]!=baseline[k] for k in baseline),'trained model unchanged'
 elif kind=='route_old':assert output_identity(got,c['historical_outputs'])['pass']
 else:assert output_identity(got,json.loads((direct/'result.json').read_text())['hashes'])['pass']
 if c['observer']=='host_route':
  with (out/'run.log').open() as f:t=parse(f)
  assert set(t)==expected_batches(panel,c['full_context'])
  if kind=='route_repaired':
   with (prior_root/('route_old__'+a)/'run.log').open() as f, (out/'run.log').open() as q:g=route_gate(f,q,a)
   write(out/'route.json',g);assert g['status']=='PASS_HOST_ROUTE_SCOPE'
 return {'hashes':got,'controls':controls,'local_bridge_required':c['observer']=='local_callback'}
