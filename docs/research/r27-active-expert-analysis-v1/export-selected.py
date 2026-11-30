import pathlib,json,array,struct,hashlib,sys,math,gzip
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning/r27-mechanism-runs-v1/r27cpu48-label-20261130T182737Z-9d21186b")
Q=P("/opt/mt-pruning/r27-label-successor/package/queue.json")
b=(R/"complete.json").read_bytes();assert hashlib.sha256(b).hexdigest()=="8c9b6bbcc68bbec40876e9756759935a8a90f40882b0a41f32c398bb3b5969ba"
c=json.loads(b);q=json.loads(Q.read_bytes());out=[]
for r in q["runs"]:
 if not r["observer"] or r["path"] not in ("full128","compact96"):continue
 rid=r["run_id"];st=r["steps"][-1];name=f"step-{st['step']}.bin";raw=(R/"traces"/rid/name).read_bytes()
 h=hashlib.sha256(raw).hexdigest();assert h==c["records"][rid]["files"][name]
 magic,pos,n,v,nt=struct.unpack_from("<Iiiii",raw);assert (magic,pos,n,v,nt)==(0x52323731,st["position"],1,120832,330)
 off=20+4*n*v;vals={}
 for _ in range(nt):
  ln=struct.unpack_from("<I",raw,off)[0];off+=4
  key=raw[off:off+ln].decode("ascii");off+=ln
  ty,*dims,count=struct.unpack_from("<iqqqqQ",raw,off);off+=44
  end=off+8*count;assert end<=len(raw)
  if key.startswith(("ffn_moe_probs_biased-","ffn_moe_probs-","ffn_moe_topk-","ffn_moe_weights_scaled-")):
   a=array.array("d");a.frombytes(raw[off:end]);vals[key]=a
  off=end
 assert off==len(raw) and len(vals)==188
 for l in range(1,48):
  f=lambda n:vals[f"ffn_moe_{n}-{l}"]
  p,s=f("probs"),f("probs_biased");ids=[int(i) for i in f("topk")];w=list(f("weights_scaled"))
  assert len(ids)==len(set(ids))==len(w)==8 and all(0<=i<len(p) for i in ids)
  assert min(s[i] for i in ids)>=max(s[i] for i in range(len(s)) if i not in ids)-1e-6
  den=max(math.fsum(p[i] for i in ids),6.103515625e-5)
  assert all(abs(x-p[i]/den*2.826)<=1e-6 for i,x in zip(ids,w))
  out.append([rid,l,h,ids,[s[i] for i in ids],[p[i] for i in ids],w])
assert len(out)==564
sys.stdout.buffer.write(gzip.compress(json.dumps(out,separators=(",",":")).encode(),compresslevel=1,mtime=0))
