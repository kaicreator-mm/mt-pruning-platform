import pathlib,sys,json,torch,hashlib,struct
p=pathlib.Path('/home/cc/.cache/mt-pruning')
sys.path.insert(0,str(p/'r38-r4-w1-memory-v1'))
from memory import Memory,OFFSETS,SIZES,HASH_PERSON
torch.set_num_threads(2)
g=torch.Generator().manual_seed(20261214);h=torch.randn(1,8,2048,generator=g)
ids=[120,231,450,672,120,231,452,120025];seed=20261211
def addr(ids):
 return [[o+int.from_bytes(hashlib.blake2b(struct.pack('<I',t),key=struct.pack('<II',seed,j),digest_size=8,person=HASH_PERSON).digest(),'little')%n for j,(o,n) in enumerate(zip(OFFSETS,SIZES))] for t in ids]
ix=addr(ids);i=torch.tensor(ix,dtype=torch.long)[None];assert addr(ids[:4])==ix[:4]
rows=[]
with torch.inference_mode():
 for arm in ('CE','ERROR_CE'):
  ck=torch.load(p/'r38-r4-t01-error-ce-v1-01/worker'/arm/'12.pt',map_location='cpu',weights_only=True)
  a=Memory(seed=seed);a.load_state_dict(ck['model'],strict=True);a.eval()
  y=a(h,i);off=a(h,i,mode='off')
  assert torch.equal(off,h) and torch.isfinite(y).all() and y.shape==h.shape
  rows.append(dict(arm=arm,step=ck['step'],strict_load=True,off_bitwise=True,finite=True,shape=list(y.shape),relative_delta=float((y-h).norm()/h.norm()),address_prefix=True,nonzero_selected_table_entries=int((a.table[i]!=0).sum())))
print(json.dumps(dict(scope='CPU_ABI_EXACT_T01_ADDRESS_GEOMETRY_AUTHORED_IDS_ONLY',rows=rows,cuda=torch.cuda.is_available())))
