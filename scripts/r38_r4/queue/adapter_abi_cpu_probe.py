import pathlib,sys,json,torch,hashlib
p=pathlib.Path('/home/cc/.cache/mt-pruning')
sys.path.insert(0,str(p/'r38-r4-w1-memory-v1'))
sys.path.insert(0,str(p/'r38-r3-el03-executable-v7-deadline'))
from hierarchical_memory import HierarchicalMemory,indexed
from memory import Memory,addresses
from matched_loop import WindowAdapter
torch.set_num_threads(2)
g=torch.Generator().manual_seed(20261214)
h=torch.randn(1,8,2048,generator=g)
ids=[120,231,450,672,120,231,452,120025]
seed=20261211
root=p/'r38-r4-m02-memory-v1-01/worker'
raw=json.loads((root/'hierarchical-index.json').read_text())
slots=[{int(k):{int(t):int(n) for t,n in v.items()} for k,v in z.items()} for z in raw['slots']]
ix,mask=indexed(ids,slots,seed)
i=torch.tensor(ix,dtype=torch.long)[None];v=torch.tensor(mask,dtype=torch.bool)[None]
result=[]
with torch.inference_mode():
 for arm,cls,path in [('HIERARCHICAL',HierarchicalMemory,root/'HIERARCHICAL/12.pt'),('NGRAM',Memory,root/'NGRAM/12.pt'),('CE',Memory,p/'r38-r4-t01-error-ce-v1-01/worker/CE/12.pt'),('ERROR_CE',Memory,p/'r38-r4-t01-error-ce-v1-01/worker/ERROR_CE/12.pt')]:
  a=cls(seed=seed);a.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True);a.eval()
  if arm=='HIERARCHICAL':
   off=a(h,i,v,mode='off');z=a(h,i,torch.zeros_like(v));on=a(h,i,v)
   prefix_i,prefix_v=indexed(ids[:4],slots,seed)
   assert prefix_i==ix[:4] and prefix_v==mask[:4]
   assert torch.equal(z,h)
  else:
   ix2=addresses(ids,[0]*len(ids),seed=seed)[0];j=torch.tensor(ix2,dtype=torch.long)[None]
   assert addresses(ids[:4],[0]*4,seed=seed)[0]==ix2[:4]
   off=a(h,j,mode='off');on=a(h,j)
  assert torch.equal(off,h) and torch.isfinite(on).all() and on.shape==h.shape
  result.append(dict(arm=arm,strict_load=True,off_bitwise=True,finite=True,shape=list(on.shape),relative_delta=float((on-h).norm()/h.norm()),address_prefix=True))
 for arm in ('PAR_STATE','LOOP_STATE'):
  a=WindowAdapter(rank=4);a.load_state_dict(torch.load(p/'r38-r4-l01-loop-v1-01/worker'/arm/'12.pt',map_location='cpu',weights_only=True)['model'],strict=True);a.eval()
  anchor=h;u=h+.01
  def visit(z,j):return z+.01
  y,c=a.branch(anchor,u,visit,'parallel_nonrecurrent_branch' if arm=='PAR_STATE' else 'sequential_shared_block',True)
  assert y.shape==h.shape and torch.isfinite(y).all() and torch.isfinite(c).all()
  result.append(dict(arm=arm,strict_load=True,finite=True,shape=list(y.shape),mean_abs_gate=float(a.gate(u).abs().mean()),relative_delta=float((y-u).norm()/u.norm())))
print(json.dumps(dict(scope='CPU_ADAPTER_ABI_AUTHORED_IDS_DUMMY_HIDDEN_NOT_MODEL_EVALUATION',rows=result,torch=torch.__version__,cuda=torch.cuda.is_available(),matched_loop_sha=hashlib.sha256((p/'r38-r3-el03-executable-v7-deadline/matched_loop.py').read_bytes()).hexdigest())))
