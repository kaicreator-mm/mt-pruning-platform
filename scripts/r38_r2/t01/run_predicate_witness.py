"""Exactly three newly admitted diagnostics; prior six are not repeated."""
import pathlib as P,hashlib,json,os,subprocess,time,sys
from parse_predicate_trace import decode,disposition
R=P.Path.home()/'.cache/mt-pruning';S=R/'r38-r2-t01-predicate-v1';V=R/'r38-r2-t01-wave2/witness-v1';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda';L=R/'r38-r1-l01-native-v1';N=R/'r38-r1-n02-v1';M=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,str(p)
def write(p,x):
 tmp=p.with_suffix('.tmp')
 with tmp.open('w') as f:json.dump(x,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def append(p,x):
 with p.open('a') as f:f.write(json.dumps(x)+'\n');f.flush();os.fsync(f.fileno())
def classify(routes,expected_route):
 stages=[]
 for row in routes:
  ev=[z for z in row['events'] if z.startswith('PRED ')]
  sub=[z for z in ev if z.startswith('PRED subgraph=')];shape=[z for z in ev if z.startswith('PRED shape=')];ranges=[z for z in ev if z.startswith('PRED range=')];mmvf=[z for z in ev if z.startswith('PRED mmvf=')];overlap=[z for z in ev if z.startswith('PRED overlap ')]
  assert len(sub)==1 and row['route']==expected_route
  assert 'names=ffn_gate-47,' in sub[0]
  pattern='names=ffn_gate-47,ffn_up-47,ffn_swiglu-47' in sub[0] and 'ops=MUL_MAT,MUL_MAT,GLU' in sub[0]
  if sub[0].startswith('PRED subgraph=0'):
   assert not shape and not ranges and not mmvf
   stage='SUBGRAPH' if pattern else 'PATTERN'
  else:
   assert pattern and len(shape)==1
   if shape[0]=='PRED shape=0':
    assert not ranges and not mmvf;stage='SHAPE'
   else:
    assert shape[0]=='PRED shape=1' and len(ranges)==1
    if ranges[0]=='PRED range=0':
     assert overlap and not mmvf;stage='MEMORY_RANGE'
    else:
     assert ranges[0]=='PRED range=1' and len(mmvf)==1
     assert mmvf[0] in ('PRED mmvf=0','PRED mmvf=1')
     stage='MMVF' if mmvf[0]=='PRED mmvf=0' else 'ELIGIBLE'
  stages.append(stage)
 assert len(stages)==6 and len(set(stages))==1
 return stages[0]
def run(O):
 assert not O.exists()
 contract=json.loads((S/'diagnostic-contract.json').read_text());assert contract['status']=='EXACT_DIAGNOSTIC_ONLY' and contract['prior_consumed']==6 and contract['diagnostic_max']==3 and contract['repair_reserved_not_authorized']==8
 pin(V/'plan.json',contract['previous_plan_sha256']);pin(V/'result.json',contract['previous_result_sha256']);pin(V/'witness',contract['previous_witness_sha256'])
 prior=json.loads((V/'plan.json').read_text());res0=json.loads((V/'result.json').read_text())
 assert res0['route_status']=='ACTUAL_HOST_DISPATCH_ROUTE_OBSERVED' and len(res0['arms'])==6
 for k in ('original','loop_zero','engram_zero'):
  assert res0['arms'][k]['historical_exact'] and res0['arms'][k]['hashes']==res0['arms'][k+'_observer']['hashes'] and len(res0['arms'][k]['hashes'])==325
 pin(M,prior['model_sha256'])
 panel=N/'prospective-panel';pin(panel/'plan.json',prior['panel_sha256']);pin(panel/'inputs.txt',prior['input_sha256'])
 pin(B/'libggml-cuda.so.1.1.0',prior['backend_sha256'][0])
 newcuda=S/'build-v1/libggml-cuda.so.1.1.0';build=json.loads((S/'build-v1/result.json').read_text());pin(S/'build-v1/plan.json',build['plan_sha256']);bp=json.loads((S/'build-v1/plan.json').read_text())
 assert bp['observer_source_sha256']==contract['observer_source_sha256'] and bp['source_sha256']==contract['source_sha256'] and build['original_objects_unchanged']==150 and build['original_source_and_lib_unchanged']
 pin(newcuda,build['observer_library_sha256'])
 libs={'original':B/'libllama.so.1.1.0','loop_zero':L/'build/libllama.so.1.1.0','engram_zero':N/'native-build/libllama.so.1.1.0'}
 for k,p in libs.items():pin(p,prior['libraries'][k])
 lzero=L/'prospective-native-v1/zero.f32';nz=N/'prospective-native-v1/zero-assets';pin(lzero,prior['zero_assets']['loop'])
 for k,h in prior['zero_assets']['engram'].items():pin(nz/k,h)
 O.mkdir(mode=0o700);plan={'contract_sha256':sha(S/'diagnostic-contract.json'),'build_result_sha256':sha(S/'build-v1/result.json'),'observer_backend_sha256':sha(newcuda),'previous_plan_sha256':sha(V/'plan.json'),'previous_result_sha256':sha(V/'result.json'),'same_witness_sha256':sha(V/'witness'),'prior_plan':prior,'arms':contract['arms'],'consumed_before':6,'new_max':3,'repair_reserved':8,'new_generation_requests':0,'new_updates':0}
 write(O/'plan.json',plan)
 result={'status':'ACTUAL_PARTIAL','plan_sha256':sha(O/'plan.json'),'arms':{},'consumed_before':6,'new_launched':0,'cumulative_consumed':6,'new_generation_requests':0,'new_updates':0,'repair_executed':False}
 def save():write(O/'result.json',result)
 save()
 for k,lib in libs.items():
  name=k+'_predicate_observer';assert name in contract['arms'] and result['new_launched']<3
  e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE='loop' if k=='loop_zero' else 'off',MT_R32_FFN_LOOP_MODE='off',MT_R38_ENGRAM_MODE='on' if k=='engram_zero' else 'off',LD_LIBRARY_PATH=':'.join(map(str,[newcuda.parent,lib.parent,B,C/'lib'])))
  for key in ('GGML_CUDA_DISABLE_FUSION','GGML_CUDA_CUBLAS_COMPUTE_TYPE','MT_R38_ENGRAM_ASSETS','MT_R38_LOOP_SIDECAR'):e.pop(key,None)
  if k=='loop_zero':e['MT_R38_LOOP_SIDECAR']=str(lzero)
  if k=='engram_zero':e['MT_R38_ENGRAM_ASSETS']=str(nz)
  cmd=[str(V/'witness'),str(M),str(panel/'inputs.txt'),str(O/name),str(lib),'0',str(newcuda)]
  result['new_launched']+=1;result['cumulative_consumed']+=1
  append(O/'launch-ledger.ndjson',{'arm':name,'count':result['cumulative_consumed'],'argv':cmd,'settings':{q:e[q] for q in e if q.startswith('MT_R') or q in ('CUDA_VISIBLE_DEVICES','LLAMA_EXPERT_USED_OVERRIDE','LD_LIBRARY_PATH')}});save()
  log=O/(name+'.log');t=time.monotonic();peak=0
  with log.open('x') as f:
   proc=subprocess.Popen(cmd,env=e,stdout=f,stderr=subprocess.STDOUT)
   try:
    while proc.poll() is None:
     if time.monotonic()-t>150:raise RuntimeError('arm timeout')
     q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
     if q.returncode==0:peak=max(peak,int(q.stdout.strip().splitlines()[0]))
     time.sleep(.5)
   finally:
    if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
  hashes={f.name:sha(f) for f in (O/name).glob('*.f32')};expected=res0['arms'][k]['hashes']
  a={'exit':proc.returncode,'peak_mib':peak,'seconds':time.monotonic()-t,'log_sha256':sha(log),'hashes':hashes,'same_arm_matches':sum(expected.get(n)==h for n,h in hashes.items()),'same_arm_exact':hashes==expected,'route_status':'NOT_ESTABLISHED'}
  result['arms'][name]=a
  try:
   routes=decode(log.read_text().splitlines());a['routes']=routes;a['route_status']=disposition(hashes,expected,routes)
   expected_route='FUSED_MMVF3' if k=='original' else 'ORDINARY'
   a['reject_stage']=classify(routes,expected_route)
   assert (a['reject_stage']=='ELIGIBLE')==(k=='original')
  except Exception as ex:a['route_status']='HOLD_PREDICATE_TRACE';a['trace_error']=repr(ex)
  save();print('ARM',name,proc.returncode,len(hashes),a['same_arm_matches'],a['route_status'],a.get('reject_stage'),flush=True)
  if proc.returncode!=0 or not a['same_arm_exact'] or not 0<peak<=16384 or a['route_status']!='ACTUAL_HOST_DISPATCH_ROUTE_OBSERVED':
   result['status']='HOLD_PARTIAL_OR_AMBIGUOUS';save();return
 result['status']='ACTUAL_THREE_PREDICATE_CONFIGURATIONS_MEASURED'
 result['predicate_status']='ACTUAL_COMMON_REJECTING_STAGE' if result['arms']['loop_zero_predicate_observer']['reject_stage']==result['arms']['engram_zero_predicate_observer']['reject_stage'] else 'HOLD_DIFFERENT_REJECTING_STAGES'
 save()
if __name__=='__main__':run(P.Path(sys.argv[1]))
