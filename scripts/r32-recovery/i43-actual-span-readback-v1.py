"""Read actual I43 paths and partition scored local semantic windows.
No new inference, no semantic acceptance from conditional probabilities."""
import pathlib as P,json,hashlib,importlib.util,math
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i43-semantic-span-source-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h):
 assert sha(p)==h,str(p);return json.loads(p.read_bytes())
spec=importlib.util.spec_from_file_location("partition",D/"i43_span_partition.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
t=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(t)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(t))
p=rd(O/"plan.json","e944310526a7f902beb27520d622e4ff3ec28f7dece337f6b2fbadc834898142")
r=rd(O/"result.json","a5091b0bc216dc007f2e1202f0b3a7572e5c7c53b50dd42e9e498a6432face91")
assert r["plan_sha256"]==sha(O/"plan.json") and sha(O/"inputs.txt")==p["inputs_sha256"] and len(r["files"])==32
assert all(sha(O/n)==h for n,h in r["files"].items())
rows=[]
for i,c in enumerate(p["cases"]):
 a=r["rows"][i];assert a["id"]==c["id"];n=c["common_target_prefix_tokens"]
 start=c["semantic_start_chars"];out=dict(id=c["id"],role=c["role"],arms={})
 for arm,v in a["arms"].items():
  paths={};path_ids={}
  for j,source in enumerate(("context","paraphrase")):
   paths[source]={}
   for k,label in enumerate(("correct","contrast")):
    q=p["rows"][4*i+2*j+k];assert (q["id"],q["variant"],q["label"])==(c["id"],source,label)
    natural=(label=="correct")==c["natural_correct"];text=c["natural_text" if natural else "edited_text"];term=c["local_edit"][0 if natural else 1]
    assert text[start:start+len(term)]==term
    ids=q["prompt"][-n:]+q["forced"];lp=v[source]["paths"][label]["logprobs"]
    if label in path_ids:assert ids==path_ids[label]
    else:path_ids[label]=ids
    z=m.partition(ids,lp,text,start,start+len(term),tok.decode,n)
    assert math.isclose(math.fsum(z["parts"].values()),v[source]["paths"][label]["sequence"],abs_tol=1e-8)
    paths[source][label]=z
  s=m.interaction(paths["context"],paths["paraphrase"])
  assert math.isclose(math.fsum(s["source_interaction"].values()),v["source_interaction"]["sequence"],abs_tol=1e-8)
  out["arms"][arm]=dict(paths=paths,partition=s,original_delta={k:v[k]["delta"] for k in ("context","paraphrase")},original_interaction=v["source_interaction"])
 rows.append(out)
o=O/"span-partition-result-v1.json"
with o.open("x") as f:json.dump(dict(status="ACTUAL_I43_LOCAL_WINDOW_PARTITION_NOT_SEMANTIC_ACCEPTANCE",source_result_sha256=sha(O/"result.json"),module_sha256=sha(D/"i43_span_partition.py"),verified_raw_files=32,rows=rows,limits="Local window includes tokens crossing edit boundary; conditional path score, not free generation. Fixed target paths across source forms."),f,ensure_ascii=False,sort_keys=True,allow_nan=False)
print("RESULT",sha(o))
for row in rows:
 print(json.dumps(dict(id=row["id"],role=row["role"],arms={k:dict(partition=v["partition"],whole=v["original_interaction"],window={label:{key:z[key] for key in ("window_tokens","boundary_overhang_chars","window_text")} for label,z in v["paths"]["context"].items()}) for k,v in row["arms"].items()}),ensure_ascii=False))
