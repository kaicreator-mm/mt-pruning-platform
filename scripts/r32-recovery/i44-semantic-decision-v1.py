"""I44: actual per-token source interaction and bounded propagation witness selection.
No cross-path token alignment after divergence. Each token contribution is
a difference across sources on the exact same target path, signed by label.
"""
import pathlib as P,json,hashlib,math,sys
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i43-semantic-span-source-v1";O=D/"i44-semantic-decision-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h):
 assert sha(p)==h,str(p);return json.loads(p.read_bytes())
def dump(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
 return sha(p)
def analyze():
 p=rd(I/"plan.json","e944310526a7f902beb27520d622e4ff3ec28f7dece337f6b2fbadc834898142")
 r=rd(I/"result.json","a5091b0bc216dc007f2e1202f0b3a7572e5c7c53b50dd42e9e498a6432face91")
 w=rd(I/"span-partition-result-v1.json","5044a8c4bc92683cb080e2881801d4b7197e5d7751b915ba588622a509cb9ed7")
 assert r["plan_sha256"]==sha(I/"plan.json") and w["source_result_sha256"]==sha(I/"result.json")
 assert len(r["files"])==32 and all(sha(I/n)==h for n,h in r["files"].items())
 tf=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(tf)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(tf))
 rows=[];witnesses=[];inputs=[]
 for i,c in enumerate(p["cases"]):
  rr=r["rows"][i];ww=w["rows"][i];n=c["common_target_prefix_tokens"];assert rr["id"]==ww["id"]==c["id"]
  q={(v,l):p["rows"][4*i+2*j+k] for j,v in enumerate(("context","paraphrase")) for k,l in enumerate(("correct","contrast"))}
  ids={l:q["context",l]["forced"] for l in ("correct","contrast")}
  assert all(ids[l]==q["paraphrase",l]["forced"] for l in ids)
  z=next(j for j,(a,b) in enumerate(zip(ids["correct"],ids["contrast"])) if a!=b)
  assert z<min(map(len,ids.values()))-1
  out=dict(id=c["id"],role=c["role"],first_distinct_offset=z,first_distinct_target_index=n+z,first_distinct_tokens={l:ids[l][z] for l in ids},arms={})
  for arm,ar in rr["arms"].items():
   events=[];first={}
   for label,sign in (("correct",1),("contrast",-1)):
    u,v=[ar[s]["paths"][label]["logprobs"] for s in ("context","paraphrase")]
    a,b=ww["arms"][arm]["paths"]["context"][label]["window_token_range"];a-=n;b-=n
    assert len(u)==len(v)==len(ids[label]) and a<=z<b
    first[label]=[u[z],v[z]]
    for j in range(a,b):
     h=q["context",label]["prompt"][-n:]+ids[label][:j+1]
     events.append(dict(label=label,offset=j,target_index=n+j,token=ids[label][j],display=tok.decode(h)[-30:],context_lp=u[j],paraphrase_lp=v[j],signed_interaction=sign*(v[j]-u[j])))
   # Shared candidate prefix contributes exactly zero; compare distinct token odds.
   fd=(first["correct"][1]-first["contrast"][1])-(first["correct"][0]-first["contrast"][0])
   total=math.fsum(e["signed_interaction"] for e in events);assert math.isclose(total,ww["arms"][arm]["partition"]["source_interaction"]["local_window"],abs_tol=1e-8)
   norm=math.fsum(abs(e["signed_interaction"]) for e in events)
   ranked=sorted(events,key=lambda e:(-abs(e["signed_interaction"]),e["label"],e["offset"]))
   out["arms"][arm]=dict(local_interaction=total,first_distinct_interaction=fd,first_distinct_margin=[first["correct"][j]-first["contrast"][j] for j in range(2)],absolute_mass=norm,top3_absolute_share=math.fsum(abs(e["signed_interaction"]) for e in ranked[:3])/max(norm,1e-30),top_events=ranked[:6],events=events)
  rows.append(out)
  # Freeze one actual distinct common-prefix decision per source, regardless of magnitude.
  # This is not an outcome-selected expert or a claim of semantic recovery.
  for variant in ("context","paraphrase"):
   a,b=q[variant,"correct"],q[variant,"contrast"];assert a["prompt"]==b["prompt"]
   prefix=a["prompt"]+ids["correct"][:z];assert prefix==b["prompt"]+ids["contrast"][:z]
   inputs.append(dict(id=c["id"],role=c["role"],variant=variant,prompt=prefix,forced=[ids["correct"][z]],correct=ids["correct"][z],contrast=ids["contrast"][z],i43_row=4*i+2*("context","paraphrase").index(variant),first_distinct_offset=z))
 assert len(rows)==4 and len(inputs)==8
 O.mkdir(mode=0o700)
 with (O/"inputs.txt").open("x") as f:
  f.write(str(len(inputs))+"\n")
  for q in inputs:f.write(f'{len(q["prompt"])} 1\n'+" ".join(map(str,q["prompt"]+q["forced"]))+"\n")
 h=dump(O/"result.json",dict(status="ACTUAL_I44_TOKEN_INTERACTION_NOT_CAUSAL",rows=rows,verified_raw_files=32,source_result_sha256=sha(I/"result.json"),partition_sha256=sha(I/"span-partition-result-v1.json"),witnesses=inputs,inputs_sha256=sha(O/"inputs.txt"),limits="Signed same-path cross-source differences only, no cross-path alignment after divergence. Four exposed cases; first distinct token may be partial Unicode, not semantic decision alone. No expert ranking or promotion."))
 print("RESULT",h,sha(O/"inputs.txt"),flush=True)
 for x in rows:print(json.dumps(dict(id=x["id"],role=x["role"],first_distinct_offset=x["first_distinct_offset"],first_distinct_target_index=x["first_distinct_target_index"],first_distinct_tokens=x["first_distinct_tokens"],arms={a:{k:v[k] for k in ("local_interaction","first_distinct_interaction","first_distinct_margin","absolute_mass","top3_absolute_share","top_events")} for a,v in x["arms"].items()}),ensure_ascii=False),flush=True)
if __name__=="__main__":analyze()
