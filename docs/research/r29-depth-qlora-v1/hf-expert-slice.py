"""Stream original HF safetensors into a physically pruned HF-format checkpoint.
Preserves original expert order via supplied per-layer mask; no dequantization,
GGUF conversion, model loading or training. This is a checkpoint preparation step.
"""
import argparse, hashlib, json, math, pathlib, re, shutil, struct
P=pathlib.Path
EX=re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
RO=re.compile(r"model\.layers\.(\d+)\.mlp\.(router\.gate\.weight|expert_bias)$")
DT={"BF16":2,"F16":2,"F32":4,"F64":8,"I64":8,"I32":4,"I16":2,"I8":1,"U8":1,"BOOL":1}
def need(v,m):
 if not v:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def header(p):
 with p.open("rb") as f:
  raw=f.read(8);need(len(raw)==8,"header size");n=struct.unpack("<Q",raw)[0];need(0<n<100_000_000,"header bound");h=json.loads(f.read(n))
 start=n+8;out={}
 for name,v in h.items():
  if name=="__metadata__":continue
  a,b=v["data_offsets"];need(0<=a<=b and b-a==math.prod(v["shape"])*DT[v["dtype"]] and start+b<=p.stat().st_size,"tensor bounds")
  out[name]=(v["dtype"],v["shape"],start+a,b-a)
 return out
def plan(src,mask):
 cfg=json.loads((src/"config.json").read_bytes());idx=json.loads((src/"model.safetensors.index.json").read_bytes())["weight_map"];n=cfg["num_experts"];layers=list(range(cfg["first_k_dense_replace"],cfg["num_hidden_layers"]));need(set(mask)==set(map(str,layers)),"layer coverage")
 K=len(mask[str(layers[0])]);need(1<=cfg["num_experts_per_tok"]<=K<=n,"width")
 mapping={}
 for l in layers:
  ids=mask[str(l)];need(len(ids)==K and ids==sorted(set(ids)) and all(type(i) is int and 0<=i<n for i in ids),"sorted original IDs");mapping[l]={i:j for j,i in enumerate(ids)}
 out=[];seen=set();router=set();expert=set()
 for shard in sorted(set(idx.values())):
  need(P(shard).name==shard,"shard filename");path=src/shard;h=header(path);need(set(h)=={k for k,v in idx.items() if v==shard},"exact index shard")
  records=[]
  for name,(dtype,shape,off,size) in h.items():
   m=EX.fullmatch(name);r=RO.fullmatch(name);new=name;ranges=[(off,size)]
   if m:
    l,i=int(m[1]),int(m[2]);need(l in mapping and 0<=i<n,"expert identity");expert.add((l,i,m[3]))
    if i not in mapping[l]:continue
    new=f"model.layers.{l}.mlp.experts.{mapping[l][i]}.{m[3]}.weight"
   elif r:
    l=int(r[1]);need(l in mapping and shape[0]==n and size%n==0,"router axis");router.add((l,r[2]));stride=size//n
    ranges=[(off+i*stride,stride) for i in mask[str(l)]];shape=[K,*shape[1:]]
   else:need(".mlp.experts." not in name,"unknown expert tensor")
   need(new not in seen,"destination duplicate");seen.add(new);records.append((new,dtype,shape,ranges))
  if records:out.append((path,records))
 need(expert=={(l,i,p) for l in layers for i in range(n) for p in ("gate_proj","up_proj","down_proj")},"expert tensor coverage")
 need(router=={(l,t) for l in layers for t in ("router.gate.weight","expert_bias")},"router coverage")
 cfg["num_experts"]=K
 return cfg,out
def write(src,dest,mask):
 cfg,shards=plan(src,mask);need(not dest.exists(),"fresh output");size=sum(n for _,rs in shards for _,_,_,ranges in rs for _,n in ranges);need(shutil.disk_usage(dest.parent).free>=size+2*2**30,"disk")
 dest.mkdir();idx={};files={}
 for j,(p,rs) in enumerate(shards,1):
  name=f"model-{j:05d}-of-{len(shards):05d}.safetensors";h={"__metadata__":{"format":"pt"}};offset=0
  for k,dtype,shape,ranges in rs:
   n=sum(n for _,n in ranges);h[k]=dict(dtype=dtype,shape=shape,data_offsets=[offset,offset+n]);offset+=n;idx[k]=name
  raw=canon(h);raw+=b" "*((-len(raw))%8);target=dest/name
  with p.open("rb") as i,target.open("xb") as o:
   o.write(struct.pack("<Q",len(raw)));o.write(raw)
   for _,_,_,ranges in rs:
    for off,n in ranges:
     i.seek(off)
     while n:
      b=i.read(min(n,8<<20));need(bool(b),"source truncated");o.write(b);n-=len(b)
  actual=header(target);need(set(actual)==set(h)-{"__metadata__"},"written header")
  # Verify copied tensor bytes against original selected ranges.
  with p.open("rb") as i,target.open("rb") as o:
   for k,_,_,ranges in rs:
    o.seek(actual[k][2])
    for off,n in ranges:
     i.seek(off)
     while n:
      ksize=min(n,8<<20);need(i.read(ksize)==o.read(ksize),"slice byte equality");n-=ksize
  files[name]=sha(target)
 (dest/"config.json").write_bytes(canon(cfg)+b"\n");(dest/"model.safetensors.index.json").write_bytes(canon(dict(metadata={"total_size":size},weight_map=idx))+b"\n")
 for p in src.iterdir():
  if p.is_file() and (p.name.startswith("tokenizer") or p.name in ("special_tokens_map.json","chat_template.jinja","generation_config.json","README.md","LICENSE","LICENSE.txt","NOTICE")):shutil.copyfile(p,dest/p.name)
 receipt=dict(status="HF_PHYSICAL_SLICE_BYTE_VERIFIED_NOT_TRAINING_QUALIFIED",experts=cfg["num_experts"],tensors=len(idx),tensor_bytes=size,mask_sha256=hashlib.sha256(canon(mask)).hexdigest(),files=files,source_index_sha256=sha(src/"model.safetensors.index.json"))
 (dest/"slice-receipt.json").write_bytes(canon(receipt)+b"\n");return receipt
def selftest():
 import tempfile
 with tempfile.TemporaryDirectory() as d:
  src=P(d)/"src";src.mkdir();dest=P(d)/"out";cfg=dict(num_experts=4,num_hidden_layers=2,first_k_dense_replace=1,num_experts_per_tok=2)
  (src/"config.json").write_bytes(canon(cfg));data={}
  for i in range(4):
   for p in ("gate_proj","up_proj","down_proj"):data[f"model.layers.1.mlp.experts.{i}.{p}.weight"]=([2,2],bytes([i+1])*8)
  data["model.layers.1.mlp.router.gate.weight"]=([4,2],bytes(range(16)));data["model.layers.1.mlp.expert_bias"]=([4],bytes(range(8)));data["other.weight"]=([2],b"abcd")
  h={};o=0
  for n,(shape,b) in data.items():h[n]=dict(dtype="F16",shape=shape,data_offsets=[o,o+len(b)]);o+=len(b)
  b=canon(h);b+=b" "*((-len(b))%8);(src/"model.safetensors").write_bytes(struct.pack("<Q",len(b))+b+b"".join(v[1] for v in data.values()));(src/"model.safetensors.index.json").write_bytes(canon({"weight_map":{k:"model.safetensors" for k in data}}))
  r=write(src,dest,{"1":[1,3]});assert r["experts"]==2 and r["tensors"]==9
  p=dest/"model-00001-of-00001.safetensors";h=header(p)
  with p.open("rb") as f:
   f.seek(h["model.layers.1.mlp.router.gate.weight"][2]);assert f.read(8)==bytes([4,5,6,7,12,13,14,15])
   f.seek(h["model.layers.1.mlp.experts.1.up_proj.weight"][2]);assert f.read(8)==bytes([4])*8
  print("PASS streaming tensor slice, expert reindex, router/bias rows, exact bytes; synthetic only")
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--source",type=P);p.add_argument("--mask",type=P);p.add_argument("--output",type=P);p.add_argument("--plan-only",action="store_true");a=p.parse_args()
 if a.selftest:selftest()
 else:
  x=json.loads(a.mask.read_bytes());mask=x.get("kept",x)
  if a.plan_only:
   cfg,s=plan(a.source,mask);print(json.dumps(dict(experts=cfg["num_experts"],tensors=sum(len(rs) for _,rs in s),tensor_bytes=sum(n for _,rs in s for _,_,_,ranges in rs for _,n in ranges))))
  else:print(json.dumps(write(a.source,a.output,mask)))
