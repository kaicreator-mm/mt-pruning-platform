"""Actual historical tensor replay; no model load or new observation."""
import hashlib,json,pathlib as P,sys,subprocess,os
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(root,O):
 assert not O.exists();O.mkdir(mode=0o700)
 results={}
 for name,k,oldhash in [('loop','l01','626791cec0d8f1db2ab6f51ab596c12b2140e7a75050b7e6a7ea36aa6c12a2fe'),('engram','n02','0c3c50a01ded5c4b0122517b37bc602ce2ab56984fda999f35e0d8507219b024')]:
  S=root/('r38-r1-l01-native-v1' if k=='l01' else 'r38-r1-n02-v1')
  old=S/'trained-bridge-v1';out=O/name;out.mkdir(mode=0o700)
  evaluator=S/'evaluate_trained_bridge.py'
  assert sha(evaluator)=='efba0cda8f86af75674442485057ce4c1049e1638c820693595d949fef318efb'
  assert sha(S/'run_trained_bridge.py')=='0d96f3920a5adecf133ddb2c8148ffd2d0cbdb798bfdca93d53e546cd53f330f'
  assert sha(old/'bridge-evaluation.json')==oldhash
  for p in old.iterdir():
   if p.name not in ('bridge-evaluation.json','build','witness'):(out/p.name).symlink_to(p)
  with (O/(name+'.log')).open('x') as f:
   subprocess.run([sys.executable,'-B',str(evaluator),str(S),str(out),k],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
  x=json.loads((out/'bridge-evaluation.json').read_text());prior=json.loads((old/'bridge-evaluation.json').read_text())
  assert x==prior and x['local_bridge_pass']
  results[name]={'exact_previous_evaluation':True,'prior_sha256':oldhash,'new_sha256':sha(out/'bridge-evaluation.json'),'rows':sum(v['count'] for v in x['arms'].values()),'actual_access_count':sum(v['index_count'] for v in x['arms'].values()),'max_residual':max(v['max_residual_rel_l2'] for v in x['arms'].values()),'arms':{k:{j:v[j] for j in ('count','failed','observer_exact','active_both_directions','actual_access_indices_and_mask_exact','gather_exact')} for k,v in x['arms'].items()}}
 (O/'result.json').write_text(json.dumps({'status':'ACTUAL_HISTORICAL_BRIDGE_EVALUATOR_REPLAY_EXACT','results':results,'model_configs_new':0,'repaired_bridge_parity':'NOT_RUN','new_updates':0},indent=2)+'\n')
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
