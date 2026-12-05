"""I03: minimal source-grounded contrast paths from actual training diagnostics.
Teacher vs deployed student, and existing A/F component interventions.
First divergence and remaining path are separate; no training or quality promotion."""
import pathlib as P,hashlib,json,sys,struct
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i03-task-path-v1";C=D/"component-intervention-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def put(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
models={
 "teacher":(R/"r30-fast-teacher-v1/k128-q4_k_m.gguf","5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619",128),
 "0":(R/"r30-distill-v3/delivery/r30-distill-v3-lr1e4-s214/k64-q4mp.gguf","e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956",64),
 "A":(C/"attention.gguf","a7c03fb9217629581c59f01ae492fd1f9d40d035720011a181aa514dc37698c2",64),
 "F":(C/"ffn.gguf","a25e442403b4bef8aba3c8605d74969384b625c4ddd40c0ae72ee0e13b2d9b5b",64),
 "AF":(D/"anchor-fusion-v1/k64-q4mp.gguf","a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170",64)}
pairs=[
 ("zh-my-001453","time","ဆယ်နာရီ","ဆယ့်တစ်နာရီ"),
 ("zh-my-000272","fraction","လေးပုံတစ်ပုံ","တစ်ဝက်"),
 ("my-zh-000252","action","熨完衣服后","通电后"),
 ("my-zh-000462","role","前50位顾客赠送礼物","首位顾客赠送50份礼物")]
def prepare():
 from tokenizers import Tokenizer
 old=rd(D/"p0-risk-source-panel-v1/paired-result.json","b7e4db85cfb6976bc3d30667b8815754f40a0089b4d3658ec841af5853394e51")
 i01=rd(D/"i01-source-target-v1/result.json","c3faa4110c19885f2151e802ef023cb48254c7e3a624794b3e66583c209eb363")
 p=D/"i01-source-target-v1/train.jsonl";assert sha(p)==i01["files"]["train.jsonl"]
 tr={r["id"]:r for r in map(json.loads,p.read_text().splitlines())}
 by={r["id"]:r for r in old["rows"]}
 tokfile=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(tokfile)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(tokfile))
 rows=[]
 for id,kind,a,b in pairs:
  k="gemini-scale01-"+id;t=tr[k];r=by[k];correct=t["target"]
  assert correct.count(a)==1,(k,correct,a)
  wrong=correct.replace(a,b,1);aa=tok.encode(correct,add_special_tokens=False).ids;bb=tok.encode(wrong,add_special_tokens=False).ids
  assert tok.decode(aa)==correct and tok.decode(bb)==wrong
  n=next((j for j,(x,y) in enumerate(zip(aa,bb)) if x!=y),min(len(aa),len(bb)));assert n<min(len(aa),len(bb))
  prompt=t["input_ids"][:t["response_start"]]+aa[:n];assert len(prompt)+max(len(aa)-n,len(bb)-n)+1<=512
  for label,txt,ids in (("correct",correct,aa),("contrast",wrong,bb)):
   rows.append(dict(id=k,direction=t["direction"],kind=kind,label=label,text=txt,source=t["source"],source_sha256=t["source_sha256"],prompt=prompt,forced=ids[n:]+[120025],common_answer_tokens=n,actual_fusion=r["fusion"],actual_teacher=r["teacher_k128"]))
 O.mkdir(mode=0o700)
 with (O/"inputs.txt").open("x") as f:
  f.write(str(len(rows))+"\n")
  for r in rows:f.write(f'{len(r["prompt"])} {len(r["forced"])}\n'+" ".join(map(str,r["prompt"]+r["forced"]))+"\n")
 print("PLAN",put(O/"plan.json",dict(rows=rows,input_sha256=sha(O/"inputs.txt"),models={k:[str(p),h,w] for k,(p,h,w) in models.items()},limits="Four source-confirmed train-split contrast paths, one canonical path per side. Explicit minimal semantic edits, not actual full Fusion paths. Teacher Q4 vs student MP, off-hook partial-offload. A/F/AF factorial from actual s214, not whole-model causal map. No gold or general quality.")),flush=True)
def analyze():
 p=rd(O/"plan.json");assert sha(O/"inputs.txt")==p["input_sha256"];rows=p["rows"];out=[];files={}
 for i,r in enumerate(rows):
  v={}
  for arm,(_,_,width) in models.items():
   f=O/arm/f"{i}-0.bin";files[str(f.relative_to(O))]=sha(f);b=f.read_bytes();s=len(r["prompt"]);k=len(r["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,width,0)
   pos=0;o=24;lp=[];rank=[]
   while True:
    a,=struct.unpack_from("<i",b,o);o+=4
    if a==-1:break
    n,nt=struct.unpack_from("<2i",b,o);o+=8;assert a==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1);pos+=n
    x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4;assert np.isfinite(x).all()
    if s<=pos<s+k:
     t=r["forced"][pos-s];z=x-x.max();lp.append(float(z[t]-np.log(np.exp(z).sum())));rank.append(int((x>x[t]).sum())+1)
   assert pos==s+k and o==len(b) and len(lp)==k
   v[arm]=dict(logp=sum(lp),first=lp[0],suffix=sum(lp[1:-1]),eos=lp[-1],first_rank=rank[0],tokens=k)
  out.append(dict(id=r["id"],kind=r["kind"],label=r["label"],scores=v))
 result=[]
 for a,b in zip(out[::2],out[1::2]):
  assert a["id"]==b["id"] and a["label"]=="correct" and b["label"]=="contrast"
  z={m:{k:a["scores"][m][k]-b["scores"][m][k] for k in ("logp","first","suffix","eos")} for m in models}
  result.append(dict(id=a["id"],kind=a["kind"],margins=z,first_interaction=z["AF"]["first"]-z["A"]["first"]-z["F"]["first"]+z["0"]["first"]))
 assert len(files)==40
 print("RESULT",put(O/"result.json",dict(status="ACTUAL_I03_TASK_PATH_CONTRAST",plan_sha256=sha(O/"plan.json"),files=files,paths=out,margins=result,limits=p["limits"])),json.dumps(result),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
