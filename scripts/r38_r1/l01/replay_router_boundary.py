"""Actual frozen fit hidden state, exact Fusion router weight CPU replay.
Selected layers 9,16,46 from prior largest my-zh error jumps.
Do not interpret approximate CPU route as unobserved native route.
"""
import hashlib,json,pathlib as P,sys,time
import numpy as np
from build_native_state import sha,pin
R=P.Path.home()/'.cache/mt-pruning'
def run(S):
 t=time.monotonic();D=S/'layer-trace';p=json.loads((D/'result.json').read_text())
 pin(D/'result.json','c32ba255eccd4bb31d16185e7691ea563dce66e92e4ec67bb620298394776701')
 assert p['observer_preserves_production'] and len(p['rows'])==2
 model=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf';pin(model,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
 mask=R/'r28-mask-design/out/mask-robust64.json';pin(mask,'b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3')
 banks=json.loads(mask.read_text())
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 weights={x.name:x for x in gguf.GGUFReader(model).tensors}
 def tensor(name):
  x=weights[name];y=gguf.quants.dequantize(x.data,x.tensor_type).astype(np.float64)
  assert np.isfinite(y).all()
  return y,{'type':x.tensor_type.name,'shape':[int(v) for v in x.shape],'raw_sha256':hashlib.sha256(x.data.tobytes()).hexdigest()}
 layouts={}
 for k in ('q','k','v','output'):
  name='blk.0.attn_'+k+'.weight'
  if name in weights:
   a=weights[name];layouts[name]={'type':a.tensor_type.name,'shape':[int(v) for v in a.shape]}
 rows=[];sources={}
 for layer in (9,16,46):
  w,wp=tensor(f'blk.{layer}.ffn_gate_inp.weight');b,bp=tensor(f'blk.{layer}.exp_probs_b')
  assert w.shape==(64,2048) and b.shape==(64,)
  sources[str(layer)]={'weight':wp,'bias':bp}
  for row in p['rows']:
   i=row['row'];ts=row['trace_comparisons'];vals={}
   for shape in ('chunk','token'):
    n=f'ffn_norm-{layer}';f=D/'raw'/f'{i}-{shape}'/(n+'.f32')
    pin(f,row['all_hashes'][shape][n]);x=np.fromfile(f,dtype='<f4').astype(np.float64);assert x.shape==(2048,)
    score=1/(1+np.exp(-np.clip(w@x,-80,80)))+b
    ix=np.argsort(-score,kind='stable');top=ix[:8]
    vals[shape]={'slots':top.tolist(),'original_ids':[banks[str(layer)][int(k)] for k in top],'boundary_margin':float(score[ix[7]]-score[ix[8]]),'score':score,'trace_sha256':sha(f)}
   a=set(vals['chunk']['slots']);z=set(vals['token']['slots'])
   delta=float(np.max(np.abs(vals['chunk'].pop('score')-vals['token'].pop('score'))))
   rows.append({'row':i,'layer':layer,'directions':('my-zh','zh-my')[i],'common':len(a&z),'chunk_only':sorted(a-z),'token_only':sorted(z-a),'max_abs_selection_score_delta':delta,'arms':vals,'native_layer_input_rel_l2':ts[f'ffn_norm-{layer}']['relative_l2'],'native_routed_output_rel_l2':ts[f'ffn_moe_out-{layer}']['relative_l2']})
 return {'status':'ACTUAL_ROUTER_CPU_REPLAY_OBSERVER_CONTROLLED_HIDDEN_STATES','model_sha256':sha(model),'trace_result_sha256':sha(D/'result.json'),'weight_sources':sources,'l0_projection_layouts':layouts,'rows':rows,'new_model_requests':0,'scope':'FP64 reconstructed sigmoid plus bias, stable top8 from exact native observed hidden states; diagnostic only, not a direct native slot observation or a fix','wall_seconds':round(time.monotonic()-t,3)}
if __name__=='__main__':print(json.dumps(run(P.Path(sys.argv[1])),indent=2,sort_keys=True))
