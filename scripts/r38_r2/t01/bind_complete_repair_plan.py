"""Read-only exact executable binding. Does not load or launch a model."""
import pathlib as P,json,hashlib,sys
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def verify(root,rec):
 p=root/rec['path'];assert p.is_file() and sha(p)==rec['sha256'] and p.stat().st_size==rec['bytes'],str(p);return rec
def record(root,p,h=None):
 x={'path':str(p.relative_to(root)),'sha256':sha(p),'bytes':p.stat().st_size}
 if h:assert x['sha256']==h,str(p)
 return x
def bind(root,d):
 matrix=json.loads((d/'matrix.json').read_text());assets=json.loads((d/'asset-preflight.json').read_text());build=json.loads((d/'witness-build.json').read_text())
 assert matrix['status']=='PROPOSED_NOT_ACTIVE' and not matrix['execution_authorized']
 assert matrix['asset_preflight_sha256']==sha(d/'asset-preflight.json')
 assert len(matrix['configurations'])==29 and matrix['consumed']==9 and matrix['proposed_cumulative_cap']==38
 assert build['model_configs']==0
 common={k:verify(root,v) for k,v in assets['pins'].items()}
 wdir=root/'r38-r2-t01-complete-witness-v1/build-v1'
 runner={k:record(root,wdir/k,v['executable_sha256']) for k,v in build['witnesses'].items()}
 observer=record(root,root/'r38-r2-t01-route-audit-v1/build-v1/libggml-cuda.so.1.1.0',matrix['observer_library_sha256'])
 receipt={k:{j:verify(root,v) for j,v in x.items() if isinstance(v,dict)} for k,x in assets['historical_receipts'].items()}
 ref_eval=record(root,root/'r38-r1-n02-v1/evaluate_trained_bridge.py','efba0cda8f86af75674442485057ce4c1049e1638c820693595d949fef318efb')
 dependencies=[record(root,root/'r38-r1-n02-v1'/n,h) for n,h in [('run_trained_bridge.py','0d96f3920a5adecf133ddb2c8148ffd2d0cbdb798bfdca93d53e546cd53f330f'),('engram_index.py','4d237582a0b7b0a6aae6aa184a7776098271e0a00378f71c77e46e7dcfb831f2')]]
 byarm={a['arm'].removesuffix('_repaired'):a for a in assets['arms']}
 configs=[]
 for x in matrix['configurations']:
  a=byarm[x['arm']];mod=x['arm'].split('_')[0];local=x['observer']=='local_callback'
  module='loop' if mod=='original' else mod
  assert x['outputs']==a['historical_outputs_verified']
  historical=json.loads((root/receipt[module]['result']['path']).read_text())['arms'][a['mode']]['logit_hashes']
  assert len(historical)==x['outputs']
  lib=receipt[mod]['bridge_library'] if local else verify(root,a['plain_library'])
  base=common['candidate_base' if x['base']=='candidate' else 'original_base']
  cuda=observer if x['observer']=='host_route' else common['cuda']
  cfg=dict(x,mode=a['mode'],module=module,runner=runner[mod+'_bridge' if local else 'direct'],llama=lib,allocator=base,cuda=cuda,model=common['model'],panel=common['panel'],inputs=common['inputs'],assets={k:verify(root,v) for k,v in a['assets'].items()},historical_outputs=historical,full_context=a['full_context'])
  configs.append(cfg)
 assert len({c['id'] for c in configs})==29
 return {'status':'EXACT_ASSETS_BOUND_PROPOSED_NOT_EXECUTION_AUTHORITY','matrix_sha256':sha(d/'matrix.json'),'witness_build_sha256':sha(d/'witness-build.json'),'candidate_head':matrix['candidate_head'],'consumed':9,'proposed_cap':38,'configs':configs,'bridge_evaluator':ref_eval,'bridge_dependencies':dependencies,'no_model_launch':True}
if __name__=='__main__':P.Path(sys.argv[3]).write_text(json.dumps(bind(P.Path(sys.argv[1]),P.Path(sys.argv[2])),indent=2)+'\n')
