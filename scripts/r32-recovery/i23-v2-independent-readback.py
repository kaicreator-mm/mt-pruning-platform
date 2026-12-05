"""Independent readback of I23 V2 raw captures; standard library only.
Does not import the V2 scorer. From raw bytes it recomputes, per file, the
plan prefix key, the common-prefix logits digest, and the first-decision and
EOS log probabilities/ranks, then compares them with the V2 result.
Usage: python3 -I -B - <output-dir> <result.json>  (script on stdin)
"""
import hashlib,json,math,struct,sys,pathlib
V=120832;WIDTH={"teacher":128,"fusion":64}
def token_stats(block,t):
 v=struct.unpack("<%df"%V,block)
 assert all(math.isfinite(x) for x in v),"nonfinite logits"
 m=max(v);lse=m+math.log(sum(math.exp(x-m) for x in v))
 return dict(logp=v[t]-lse,rank=sum(x>v[t] for x in v)+1,lse_minus_token=lse-v[t])
def scan(path,q,w):
 raw=path.read_bytes();n=len(q["prompt"]);k=len(q["forced"])
 assert struct.unpack_from("<6i",raw)==(0x52333231,V,n,n+k,w,0),"header"
 off=24;pos=0;h=hashlib.sha256();chunks=0;steps=0;marks={}
 while True:
  a,=struct.unpack_from("<i",raw,off);off+=4
  if a==-1:break
  c,nt=struct.unpack_from("<2i",raw,off);off+=8
  assert a==pos and nt==0 and c==(min(32,n-pos) if pos<n else 1),"record layout"
  pos+=c;block=raw[off:off+V*4];off+=V*4
  # Record at cumulative position pos holds the logits of its last token, which
  # predict token index pos: the last prefill record (pos==n) scores forced[0].
  if pos<=n:h.update(block);chunks+=1
  else:steps+=1
  if n<=pos<n+k and pos-n in (0,k-1):marks["first" if pos==n else "eos"]=token_stats(block,q["forced"][pos-n])
 assert off==len(raw) and pos==n+k and chunks==(n+31)//32 and steps==k,"file layout"
 return dict(file_sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),prefill_chunks=chunks,decode_steps=steps,prefix_logits_sha256=h.hexdigest(),**marks)
def main(o,res):
 o=pathlib.Path(o);res=pathlib.Path(res);r=json.loads(res.read_text());rows=json.loads((o/"plan.json").read_text())["rows"]
 assert r["status"]=="ACTUAL_I23_FACT_ALIGNED_DECISION_PATH_BASELINE_V2" and len(rows)==32 and r["plan_sha256"]==hashlib.sha256((o/"plan.json").read_bytes()).hexdigest()
 out=[];comparisons=0;max_err=0.0;total_bytes=0;files=pairs=distinct=0
 for i,x in enumerate(r["rows"]):
  a,b=rows[2*i:2*i+2];assert a["id"]==b["id"]==x["id"] and a["prompt"]==b["prompt"] and a["prefix_sha256"]==b["prefix_sha256"]
  for q in (a,b):assert hashlib.sha256(struct.pack("<%di"%len(q["prompt"]),*q["prompt"])).hexdigest()==q["prefix_sha256"],"plan prefix key"
  row=dict(id=x["id"],direction=x["direction"],role=x["role"],kind=x["kind"],prompt_tokens=len(a["prompt"]),prefix_sha256=a["prefix_sha256"],arms={});digests={}
  for arm,w in WIDTH.items():
   s=[]
   for j,q in ((2*i,a),(2*i+1,b)):
    z=scan(o/arm/("%d-0.bin"%j),q,w)
    assert z["file_sha256"]==r["files"]["%s/%d-0.bin"%(arm,j)],"result file hash"
    assert z["prefill_chunks"]==(len(q["prompt"])+31)//32 and z["decode_steps"]==len(q["forced"]),"file step counts"
    total_bytes+=z["bytes"];files+=1;s.append(z)
   want=x["arms"][arm]
   assert s[0]["prefix_logits_sha256"]==s[1]["prefix_logits_sha256"]==want["reference"]["prefix_logits_sha256"]==want["contrast"]["prefix_logits_sha256"],"common prefix digest"
   pairs+=1;checks={}
   for lab,z in zip(("reference","contrast"),s):
    assert z["first"]["rank"]==want[lab]["first_rank"],"first rank"
    for key in ("first","eos"):
     err=abs(z[key]["logp"]-want[lab][key]);max_err=max(max_err,err);comparisons+=1
     assert err<1e-6,(x["id"],arm,lab,key,z[key]["logp"],want[lab][key])
     checks[lab+"_"+key]=dict(recomputed=z[key]["logp"],scorer=want[lab][key],abs_error=err)
   digests[arm]=s[0]["prefix_logits_sha256"];row["arms"][arm]=dict(reference=s[0],contrast=s[1],checks=checks)
  assert digests["teacher"]!=digests["fusion"],"teacher and Fusion share prefix logits"
  distinct+=1;out.append(row)
 sys.stdout.buffer.write((json.dumps(dict(status="I23_V2_INDEPENDENT_RAW_READBACK",result_sha256=hashlib.sha256(res.read_bytes()).hexdigest(),raw_files=files,source_pairs=len(out),prefix_digest_equal_model_pairs=pairs,models_distinct_pairs=distinct,logp_comparisons=comparisons,max_abs_logp_error=max_err,raw_bytes_total=total_bytes,rows=out),ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode("utf-8"))
if __name__=="__main__":main(sys.argv[1],sys.argv[2])
