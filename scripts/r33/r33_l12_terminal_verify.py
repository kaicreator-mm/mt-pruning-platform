"""Read-only L12 terminal verification and conditional L13 binding.
No inference, no fitting, no runtime modification. Invoke only on a terminal result.
"""
import collections as C, hashlib,json,math,pathlib as P,struct,sys
R=P.Path.home()/'.cache/mt-pruning'
O=R/'r33-evidence-v1/l12-trained-bridge-v1'
M=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf'
SRC=R/'r33-evidence-v1/l11-train-plan-v1'
RT=R/'r33-evidence-v1/block-loop-runtime-v1/libllama.so.1.1.0'
MASK=R/'r28-mask-design/out/mask-robust64.json'
TOK=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p,h):
 assert sha(p)==h,(str(p),h)
 return json.loads(p.read_text())
def main(result_pin):
 r=read(O/'result.json',result_pin)
 p=read(O/'training-plan.json',r['training_plan_sha256'])
 src=read(SRC/'plan.json','d4cab018962dbc3990f0d68678fbd06bfb2bf1799ce85511e95f72259beb5b8b')
 panel=read(SRC/'panel-audit.json','9fb6a2a53a1baa8723c19a50ee12e858f1b415eb355da7e25d999ae00aa033db')
 assert p['source_plan']==sha(SRC/'plan.json') and p['panel_audit']==sha(SRC/'panel-audit.json')
 assert p['preflight']==r['preflight_sha256']=='460d0e774135ff61d27312caeb49cf8b6b884092865005db7124a96ca57efb13'
 assert p['params']==18433 and p['fit_tokens']==856 and p['steps']==8 and p['arm_order']==['single','loop']
 by={x['id']:x for x in src['rows']}
 fit={i for i,x in by.items() if x['la2_role']=='fit'}
 held={i for i,x in by.items() if x['la2_role']=='selection'}
 assert len(fit)==16 and len(held)==8 and not fit&held
 assert C.Counter(i for pair in p['schedule'] for i in pair)==C.Counter(fit)
 assert all(len(pair)==2 and {by[i]['direction'] for i in pair}=={'zh-my','my-zh'} for pair in p['schedule'])
 artifacts={}
 for arm in ('single','loop'):
  a=r['arms'][arm];assert a['fit_tokens']==856 and len(a['steps'])==8
  for k,s in enumerate(a['steps']):
   assert s['step']==k+1 and [x['id'] for x in s['rows']]==p['schedule'][k]
   assert all(x['tokens']==len(by[x['id']]['input_ids'])-by[x['id']]['response_start'] for x in s['rows'])
   assert s['memory']['peak_reserved_mib']<=15000 and math.isfinite(s['grad_norm']) and s['grad_norm']>0
  assert sum(x['tokens'] for s in a['steps'] for x in s['rows'])==856
  m=read(O/(arm+'-manifest.json'),a['factors']['manifest_sha256'])
  f=O/(arm+'-adapter.f32')
  assert m['schema']=='r33-la2-rank4-bridge-v1' and m['arm']==arm and m['model_sha256']==p['model_sha256']==src['model_sha256']
  assert m['source_plan']==p['source_plan'] and m['training_plan']==r['training_plan_sha256']
  assert m['window']==[15,19] and m['rank']==4 and m['topk']==8 and m['mtp'] is False
  assert m['dtype']=='little-endian-f32' and m['shapes']==[['A',[4,2048]],['B',[2048,4]],['g',[2048]],['b',[]]]
  assert m['bytes']==f.stat().st_size==73732 and sha(f)==m['adapter_sha256']==a['factors']['adapter_sha256']
  vals=struct.unpack('<18433f',f.read_bytes());assert all(math.isfinite(v) for v in vals) and any(vals[8192:16384])
  assert {x['id'] for x in r['selection'][arm]}==held and len(r['selection'][arm])==8
  assert all(x['direction']==by[x['id']]['direction'] and x['tokens']==len(by[x['id']]['input_ids'])-by[x['id']]['response_start'] and all(math.isfinite(x[k]) for k in ('ce','base_ce','kl')) for x in r['selection'][arm])
  artifacts[arm]=dict(adapter_sha256=sha(f),manifest_sha256=a['factors']['manifest_sha256'],bytes=73732)
 comp={}
 for d in ('zh-my','my-zh'):
  a={x['id']:x for x in r['selection']['single'] if x['direction']==d}
  b={x['id']:x for x in r['selection']['loop'] if x['direction']==d}
  assert len(a)==4 and set(a)==set(b)
  assert all(a[i]['base_ce']==b[i]['base_ce'] for i in a)
  orig=[a[i]['base_ce'] for i in a];s=[a[i]['ce'] for i in a];l=[b[i]['ce'] for i in a]
  assert min(orig+s+l)>0
  def metrics(x,y):return dict(gain=1-sum(y)/sum(x),worst=max((v-u)/u for u,v in zip(x,y)),improved=sum(v<u for u,v in zip(x,y)))
  comp[d]=dict(single_vs_base=metrics(orig,s),loop_vs_base=metrics(orig,l),loop_vs_single=metrics(s,l))
  for k,v in comp[d].items():
   for j,w in v.items():assert abs(w-r['comparison'][d][k][j])<1e-10,(d,k,j,w)
 passed=all(v[k]['gain']>=.01 and v[k]['worst']<=.05 for v in comp.values() for k in ('loop_vs_base','loop_vs_single'))
 assert passed==r['local_gate_passed'] and r['status']=='ACTUAL_L12_MATCHED_TRAINING_SELECTION_'+('PASS' if passed else 'NEGATIVE')
 print(json.dumps(dict(status='VERIFIED_L12_TERMINAL',passed=passed,comparison=comp,artifacts=artifacts,result_sha256=result_pin),sort_keys=True))
 if not passed:
  print('L13_NOT_ADMITTED_NEGATIVE_SELECTION')
  return
 # Only positive L12 reaches native binding. The future isolated trained runtime
 # binary and config must also be pinned before any actual native inference.
 pins={'model':(M,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'),'mask':(MASK,'b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3'),'tokenizer':(TOK,'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7'),'base_runtime':(RT,'83b518440e0c5cd87cc2a5b90dfe8f459acff1dba3fc0830d19e2f21ffae69f4')}
 for k,(f,h) in pins.items():assert sha(f)==h,k
 print(json.dumps(dict(status='L13_INPUT_BINDING_VERIFIED_NOT_NATIVE_ADMISSION',pins={k:h for k,(f,h) in pins.items()},artifacts=artifacts,panel_sha256=panel['panel_sha256'],training_result_sha256=result_pin,configuration=dict(window=[15,19],passes=2,rank=4,topk=8,mtp=False),remaining=['isolated trained runtime build and SHA','exact off/zero-init native parity','same-prefix training/native delta bridge','prospective free generation and costs']),sort_keys=True))
if __name__=='__main__':assert len(sys.argv)==2;main(sys.argv[1])
