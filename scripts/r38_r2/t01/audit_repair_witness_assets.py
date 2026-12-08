"""Read-only exact asset preflight. Never load model, launch inference or consume a configuration."""
import hashlib,json,pathlib as P,sys
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build/bin';L=R/'r38-r1-l01-native-v1';N=R/'r38-r1-n02-v1';C=R/'r38-r2-t01-allocator-repair-v1';V=R/'r38-r2-t01-wave2/witness-v1';M=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):
 a=sha(p);assert a==h,(str(p),a,h)
 return {'path':str(p.relative_to(R)),'sha256':a,'bytes':p.stat().st_size}
def run():
 prior=json.loads((V/'plan.json').read_text());pin(V/'plan.json','c93794cca9fa56eb67ae692ca3931aeeb78338c6c7c53d7262e9892397cb9379')
 pins={'model':pin(M,prior['model_sha256']),'candidate_base':pin(C/'build-v1/libggml-base.so.1.1.0','da15680a276a280fe2d090f1b8165d90a56fa842756984127a13250c4161a8e9'),'original_base':pin(B/'libggml-base.so.1.1.0','f5f23cb9ffd543a2b2571c6a038bf9d279f0a2eb8d0b0008d2e210406dad87bd'),'cuda':pin(B/'libggml-cuda.so.1.1.0','a6f737ab6b63d7bb608ddc38517b72fc480801f7fedecbe4d607c78f656e956e')}
 panel=N/'prospective-panel';pins['panel']=pin(panel/'plan.json',prior['panel_sha256']);pins['inputs']=pin(panel/'inputs.txt',prior['input_sha256'])
 p=json.loads((panel/'plan.json').read_text())
 keys={f'{i}-{s}-{j}.f32' for i,row in enumerate(p['rows']) for s in ('chunk','token','reset') for j in row['positions']}|{f'{i}-rewind-{j}.f32' for i,row in enumerate(p['rows']) for j in row['rewind_positions']}
 assert len(keys)==325 and sum(len(r['positions']) for r in p['rows'])==103
 arms=[];historical={};module_data={}
 for name,root,trained,lib,bridge_hash,hist_hash in [
 ('loop',L,R/'r38-r1-l01-packed-v1/trained-v2',L/'build/libllama.so.1.1.0','6c77b1b6daaac27f9dbe72bbc07b598f5e749b387600eaddd1554b2d995bcccf','01ecf2267cc19994973ffc115084a73f0a72609c206c2a70f7d87c305d8bba96'),
 ('engram',N,N/'trained-v2-final',N/'native-build/libllama.so.1.1.0','bc563e5193dc39598ede8ca9c1633b965217b98bbe5aaefe6acfaf219b9b5a00','759641db5534ff507f3fc9d62157cd4322a7d9ebcc8d3e313ffdfa270c8664b4')]:
  native=root/'prospective-native-v1';bp=root/'trained-bridge-v1';nr=json.loads((native/'result.json').read_text());np=json.loads((native/'plan.json').read_text());br=json.loads((bp/'result.json').read_text());be=json.loads((bp/'bridge-evaluation.json').read_text());bplan=json.loads((bp/'plan.json').read_text())
  assert np['panel_sha256']==p['input_sha256'] or np['panel_sha256']==pins['panel']['sha256']
  assert np['input_sha256']==pins['inputs']['sha256']
  hist={'result':pin(native/'result.json',hist_hash),'plan':pin(native/'plan.json',nr['plan_sha256']),'bridge_result':pin(bp/'result.json',be['capture_result_sha256']),'bridge_plan':pin(bp/'plan.json',br['plan_sha256']),'bridge_eval_sha256':sha(bp/'bridge-evaluation.json'),'bridge_library':pin(bp/'build/libllama.so.1.1.0',bridge_hash),'bridge_runner':pin(bp/'witness',bplan['runner_sha256']),'plain_runner':pin(native/'witness',np['runner_sha256']),'plain_library':pin(lib,prior['libraries'][name+'_zero'])}
  historical[name]=hist
  manifest=json.loads((trained/'manifest.json').read_text());assert manifest['base_sha256']==pins['model']['sha256']
  trainpins={n:pin(trained/n,v['sha256']) for n,v in manifest['assets'].items()};assert all(trainpins[n]['bytes']==v['bytes'] for n,v in manifest['assets'].items())
  pin(trained/'manifest.json',np['trained_manifest_sha256'])
  modes=['off','zero','trained'] if name=='loop' else ['off','zero','reject','trained']
  for mode in modes:
   a=nr['arms'][mode];expected=keys|({'4-context-2047.f32'} if mode=='trained' else set());assert set(a['logit_hashes'])==expected
   # rehash each retained full-vocabulary historical tensor; no inference
   for f,h in a['logit_hashes'].items():pin(native/mode/f,h)
   assets={}
   if mode=='trained':assets=trainpins
   elif mode=='zero' and name=='loop':assets={'zero.f32':pin(native/'zero.f32',np['derived_control_assets']['zero.f32'])}
   elif mode in ('zero','reject'):
    assets={n:pin(native/(mode+'-assets')/n,h) for n,h in np['derived_control_assets'][mode].items()}
   bridge=mode!='off'
   if bridge:
    z=br['arms'][mode];assert z['observer_exact'] and z['output_count']==len(expected)
    assert be['arms'][mode]['failed']==0
    for f,h in z['trace_hashes'].items():pin(bp/mode/'bridge'/f,h)
    if name=='engram':pin(bp/(mode+'-gather.f32'),z['gather_sha256'])
   arms.append({'arm':name+'_'+mode+'_repaired','plain_library':hist['plain_library'],'plain_runner':hist['plain_runner'],'assets':assets,'historical_outputs_verified':len(expected),'full_context':mode=='trained','bridge_required':bridge,'prior_bridge_exact_only_old_base':bridge,'prior_bridge_observed_tensors':len(br['arms'][mode]['trace_hashes']) if bridge else 0,'repaired_bridge_parity':'UNMEASURED' if bridge else 'NOT_APPLICABLE','mode':mode})
  if name=='loop':
   for f,h in nr['arms']['original']['logit_hashes'].items():pin(native/'original'/f,h)
   module_data['original_hashes']=nr['arms']['original']['logit_hashes']
  else:assert nr['arms']['original']['logit_hashes']==module_data['original_hashes']
 orig=pin(B/'libllama.so.1.1.0',prior['libraries']['original'])
 arms.insert(0,{'arm':'original_repaired','plain_library':orig,'plain_runner':historical['loop']['plain_runner'],'assets':{},'historical_outputs_verified':325,'full_context':False,'bridge_required':False,'repaired_bridge_parity':'NOT_APPLICABLE','mode':'original'})
 assert len(arms)==8 and sum(a['bridge_required'] for a in arms)==5
 return {'status':'ACTUAL_ASSET_PREFLIGHT_PASS_WITNESS_BINDING_HOLD','review':'#30/7533679272','candidate':'d2f1180b66ee1ee0a1c8e9cf7e84f36a6f272ea2','pins':pins,'historical_receipts':historical,'arms':arms,'historical_output_files_verified':sum(a['historical_outputs_verified'] for a in arms),'historical_bridge_tensors_verified':sum(a.get('prior_bridge_observed_tensors',0) for a in arms),'positions':103,'base_outputs_per_arm':325,'trained_context_extra':2,'prior_bridge_pair_required_arms':5,'repaired_nonperturbation_not_established':True,'model_configurations_new':0,'consumed':9,'cap':17,'reserved':8,'new_generation_requests':0,'new_updates':0,'model_execution_authorized':False,'blocker':'Actual bridge callback changes scheduler compute ranges; five local bridge arms require repaired same-arm observer control; old base parity cannot prove new allocator parity. No extra hidden variants. Unchanged original CUDA alone supplies no full model route audit. Exact observer/route protocol and scoped configuration reconciliation required before model dispatch.'}
if __name__=='__main__':P.Path(sys.argv[1]).write_text(json.dumps(run(),indent=2)+'\n')
