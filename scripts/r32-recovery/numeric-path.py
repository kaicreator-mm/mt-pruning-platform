"""R32 bounded numeric path diagnostic. Scores enumerated paths, not total semantic probability."""
import pathlib as P,json,hashlib,sys,struct,math
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";W=D/"boundary-weighted-pilot-v1";M=D/"boundary-margin-v1";O=D/"numeric-path-v1"
H=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p):return json.loads(p.read_text())
def check(p,h):assert sha(p)==h,str(p)
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
models={"base":"de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d","ce":"e162e85133bf7f6f17fbcd12fdcb97c937c20b450ebc7a2043fa87937d334db7","boundary_ce":"49a2d3c4e5c92e8d9516b7cd322296f00cff853df81a16e5a01e0e51934c86ae","teacher":"5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"}
cases={"441735.5181":("189",["1","61"]),"202041.12825":("66",["6","60"]),"73440.1405":("360",["320"]),"9058.8162":("18",["19"])}
def prepare():
 from tokenizers import Tokenizer
 check(W/"plan.json","095d91bc25873bdbb1da14f435bc5f6ca1f2c7b93097d50d699ca8d5b59a0182")
 check(M/"plan.json","98506c50b00d52bdea261408ff2c51678216fc77a475a84803a103cc1ed6b6c3")
 check(M/"result.json","6fa8aa8b45245d262dbe62f84189b0765b61a0ddfb02c8de5c4feb9cd2865f9b")
 t=Tokenizer.from_file(str(H));p={r["id"]:r for r in rd(W/"plan.json")["rows"]["train"]};q={r["id"]:r for r in rd(M/"plan.json")["rows"]}
 def paths(s):
  if not s:return [[]]
  a=[]
  for k in range(1,len(s)+1):
   i=t.token_to_id(s[:k])
   if i is not None and t.decode([i])==s[:k]:
    a.extend([[i]+x for x in paths(s[k:])])
  return a
 out=[]
 for k,(correct,wrong) in cases.items():
  i="t:SNT."+k;r=p[i];m=q[i];j=m["first_divergence"]["boundary_ce"]["index"];s=r["response_start"]+j;ids=r["input_ids"];pre=ids[:s]
  assert t.decode([ids[s]])==correct
  suffix=ids[s+1];suffix_text=t.decode([suffix]);assert suffix_text and "�" not in suffix_text and not suffix_text[0].isdecimal()
  rawpre=t.decode(ids[r["response_start"]:s]);assert "�" not in rawpre
  for num in [correct]+wrong:
   for a in paths(num):
    assert t.decode(a)==num and t.decode(ids[r["response_start"]:s]+a+[suffix])==rawpre+num+suffix_text
    out.append(dict(id=i,number=num,is_correct=num==correct,number_tokens=a,suffix=suffix,suffix_text=suffix_text,prompt=pre,forced=a+[suffix]))
 assert len(out)<=64 and len(out)==len({(r["id"],tuple(r["forced"])) for r in out})
 O.mkdir(mode=0o700)
 with (O/"inputs.txt").open("x") as f:
  f.write(str(len(out))+"\n")
  for r in out:f.write(f'{len(r["prompt"])} {len(r["forced"])}\n'+" ".join(map(str,r["prompt"]+r["forced"]))+"\n")
 print("NUMERIC_PLAN",save(O/"plan.json",{"status":"BOUNDED_NUMERIC_PATHS_NOT_TRAINING","models":models,"tokenizer_sha256":sha(H),"source_margin_sha256":sha(M/"result.json"),"input_sha256":sha(O/"inputs.txt"),"rows":out,"limits":"Four known fitted numeric errors. Enumerated ASCII digit-only token partitions plus one identical teacher suffix token; no other valid tokenizations, whitespace or merged boundary tokens, so logsumexp is partial path mass not full semantic probability. No free generation. Same partial-offload no-hook runtime for all, teacher Q4 vs student MP confounded."}),"INPUT",sha(O/"inputs.txt"),"PATHS",len(out),flush=True)
def analyze():
 p=rd(O/"plan.json");assert p["models"]==models;check(O/"inputs.txt",p["input_sha256"])
 files={};rows=[];prefixes={}
 def trace(f,r,width):
  b=f.read_bytes();s=len(r["prompt"]);k=len(r["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,width,0)
  pos=0;o=24;out=[]
  while True:
   a=struct.unpack_from("<i",b,o)[0];o+=4
   if a==-1:break
   n,nt=struct.unpack_from("<2i",b,o);o+=8;assert a==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1);pos+=n
   x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).copy();o+=120832*4;assert np.isfinite(x).all()
   if pos>=s:out.append(x)
  assert pos==s+k and o==len(b) and len(out)==k+1
  return out[:-1]
 for j,r in enumerate(p["rows"]):
  z={k:r[k] for k in ("id","number","is_correct","number_tokens","suffix")}
  for m in models:
   f=O/m/f"{j}-0.bin";files[str(f.relative_to(O))]=sha(f);v=trace(f,r,128 if m=="teacher" else 64);ls=[];ranks=[];tops=[]
   for k,(x,t) in enumerate(zip(v,r["forced"])):
    key=(m,r["id"],tuple(r["forced"][:k]));dig=hashlib.sha256(x.tobytes()).hexdigest()
    if key in prefixes:assert prefixes[key]==dig,("nonrepeat prefix",key)
    else:prefixes[key]=dig
    a=x.astype(np.float64);ls.append(float(a[t]-a.max()-np.log(np.exp(a-a.max()).sum())));ranks.append(int((a>a[t]).sum())+1);tops.append(int(a.argmax()))
   z[m]={"step_logp":ls,"ranks":ranks,"argmax":tops,"number_logp":sum(ls[:-1]),"with_suffix_logp":sum(ls)}
  rows.append(z)
 groups={}
 for k,(correct,wrong) in cases.items():
  i="t:SNT."+k;groups[i]={}
  for m in models:
   g={}
   for num in [correct]+wrong:
    a=[r[m]["with_suffix_logp"] for r in rows if r["id"]==i and r["number"]==num];mx=max(a);g[num]={"paths":len(a),"partial_log_mass":mx+math.log(sum(math.exp(x-mx) for x in a)),"best_path_logp":mx}
   groups[i][m]=g
 print("NUMERIC_RESULT",save(O/"result.json",{"status":"ACTUAL_ENUMERATED_NUMERIC_PATH_DIAGNOSTIC","plan_sha256":sha(O/"plan.json"),"files":files,"rows":rows,"groups":groups,"limits":p["limits"]}),json.dumps(groups),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
