"""Reuse the exact reviewed local residual evaluator for one observed arm at a time."""
import pathlib as P,json,hashlib,sys,subprocess,os
from complete_repair_controller import sha,write
def evaluate(R,module,mode,source,out,logits,expected_hashes):
 assert module in ('loop','engram') and mode in ('zero','reject','trained')
 assert not (module=='loop' and mode=='reject')
 k='l01' if module=='loop' else 'n02';S=R/('r38-r1-l01-native-v1' if k=='l01' else 'r38-r1-n02-v1')
 old=S/'trained-bridge-v1';ev=S/'evaluate_trained_bridge.py'
 assert sha(ev)=='efba0cda8f86af75674442485057ce4c1049e1638c820693595d949fef318efb'
 assert sha(S/'run_trained_bridge.py')=='0d96f3920a5adecf133ddb2c8148ffd2d0cbdb798bfdca93d53e546cd53f330f'
 assert sha(S/'engram_index.py')=='4d237582a0b7b0a6aae6aa184a7776098271e0a00378f71c77e46e7dcfb831f2' if k=='n02' else True
 assert {f.name:sha(f) for f in logits.glob('*.f32')}==expected_hashes
 assert len(expected_hashes)==325+int(mode=='trained')
 assert not out.exists();out.mkdir(mode=0o700)
 (out/mode).symlink_to(logits.resolve())
 (out/(mode+'.log')).symlink_to((source/'run.log').resolve())
 p=json.loads((old/'plan.json').read_text());p['arms']=[mode];write(out/'plan.json',p)
 rec={'observer_exact':True,'trace_hashes':{f.name:sha(f) for f in (logits/'bridge').glob('*.f32')},'log_sha256':sha(source/'run.log')}
 prior_capture=json.loads((old/'result.json').read_text())['arms'][mode]
 assert set(rec['trace_hashes'])==set(prior_capture['trace_hashes'])
 if k=='n02':
  (out/(mode+'-gather.f32')).symlink_to((source/'gather.f32').resolve());rec['gather_sha256']=sha(source/'gather.f32')
 write(out/'result.json',{'status':'ACTUAL_BRIDGE_OBSERVATIONS_CAPTURED','plan_sha256':sha(out/'plan.json'),'arms':{mode:rec},'observer_parity_all':True})
 # Only change the aggregate trained requirement to apply to a single selected arm.
 s=ev.read_text();a="and out['arms']['trained']['active_both_directions'])";b="and ('trained' not in out['arms'] or out['arms']['trained']['active_both_directions']))"
 assert s.count(a)==1
 script=out/'evaluate_one.py';script.write_text(s.replace(a,b))
 e=dict(os.environ,PYTHONPATH=str(S),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 with (out/'evaluator.log').open('x') as f:subprocess.run([sys.executable,'-B',str(script),str(S),str(out),k],env=e,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
 result=json.loads((out/'bridge-evaluation.json').read_text());assert result['local_bridge_pass'] and set(result['arms'])=={mode}
 a=result['arms'][mode];assert a['count']==206 and a['failed']==0 and a['observer_exact']
 if mode=='trained':assert a['active_both_directions']
 return result
def historical_replay(R,O):
 assert not O.exists();O.mkdir(mode=0o700);rows=[]
 for mod,modes in [('loop',('zero','trained')),('engram',('zero','reject','trained'))]:
  S=R/('r38-r1-l01-native-v1' if mod=='loop' else 'r38-r1-n02-v1')
  old=S/'trained-bridge-v1';prior=json.loads((old/'bridge-evaluation.json').read_text())
  hashes=json.loads((S/'prospective-native-v1/result.json').read_text())['arms']
  for mode in modes:
   tag=mod+'_'+mode;src=O/(tag+'-input');src.mkdir()
   (src/'run.log').symlink_to(old/(mode+'.log'))
   if mod=='engram':(src/'gather.f32').symlink_to(old/(mode+'-gather.f32'))
   x=evaluate(R,mod,mode,src,O/(tag+'-evaluation'),old/mode,hashes[mode]['logit_hashes'])
   assert x['arms'][mode]==prior['arms'][mode]
   rows.append({'arm':tag,'exact_historical_per_arm_result':True,'positions':x['arms'][mode]['count'],'index_count':x['arms'][mode]['index_count']})
 write(O/'result.json',{'status':'ACTUAL_SINGLE_ARM_EVALUATOR_REPLAY_PASS','rows':rows,'model_configurations':0,'repaired_model_qualification':False})
if __name__=='__main__':historical_replay(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
