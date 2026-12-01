"""Derive the router-LoRA base trainer from the pinned K64 NF4 feasibility trainer.

Adds a rank-8 LoRA (Ar random, Br zero) on each MoE layer's router weight so the
gating weights of the kept experts become trainable while top-8 selection stays
non-differentiable and the router weight itself stays frozen. Everything else is
byte-identical to nf4-feasibility-v3.py. Writes docs/research/r30-capability-validation-v1/reviewed-v2/nf4-v3-router.py.
"""
import hashlib,pathlib
SRC=pathlib.Path(__file__).resolve().parents[2]/"r29-k64-nf4-feasibility-v1"/"nf4-feasibility-v3.py"
DST=pathlib.Path(__file__).resolve().parent/"nf4-v3-router.py"
s=SRC.read_bytes().decode().replace("\r\n","\n")
assert hashlib.sha256(s.encode()).hexdigest()=="277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4","source pin"
def rep(old,new):
    global s
    assert s.count(old)==1,"anchor count "+old[:40]
    s=s.replace(old,new)
rep('"""Mechanical K64 NF4/LoRA feasibility, original HF checkpoint + exact robust64 mask.',
    '"""K64 NF4/LoRA base + rank-8 router LoRA (derived from nf4-feasibility-v3.py by make-router-base.py).\nOriginal HF checkpoint + exact robust64 mask; router weights frozen, Ar/Br adapters trainable.')
rep("H=2048; D=128; HEADS=32; KV=4; K=64; RANK=8","H=2048; D=128; HEADS=32; KV=4; K=64; RANK=8; ROUTER_SCALE=1.0")
rep("""  self.shared=MLP(r,p+".shared_mlp",True,quant)
 def forward(self,x):
  shape=x.shape;v=x.reshape(-1,H);p=F.linear(v.float(),self.router).sigmoid();ids=(p+self.bias).topk(8,dim=-1,sorted=False).indices""",
"""  self.shared=MLP(r,p+".shared_mlp",True,quant)
  # Router LoRA: delta logits = v @ (Br @ Ar).T; Ar random, Br zero (zero initial delta, Br gradient live).
  self.Ar=nn.Parameter(torch.empty(RANK,H,device="cuda",dtype=torch.float32));nn.init.kaiming_uniform_(self.Ar,a=math.sqrt(5));self.Br=nn.Parameter(torch.zeros(len(ids),RANK,device="cuda",dtype=torch.float32))
 def forward(self,x):
  shape=x.shape;v=x.reshape(-1,H);p=F.linear(v.float(),self.router+(self.Br@self.Ar)*ROUTER_SCALE).sigmoid();ids=(p+self.bias).topk(8,dim=-1,sorted=False).indices""")
DST.write_bytes(s.encode())
print("wrote",DST.name,"sha256",hashlib.sha256(s.encode()).hexdigest(),"bytes",len(s))
