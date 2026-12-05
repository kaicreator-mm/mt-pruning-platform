"""I10 preservation data probe: only frozen TRAIN sources, no dev/native targets.
Deterministic source-only selection, eight per direction, no new training yet.
"""
import pathlib as P,json,hashlib,unicodedata as U,regex as re,sys
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";O=D/"i10-retention-source-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):
 assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def jsonl(p,h):
 assert sha(p)==h,str(p)
 return list(map(json.loads,p.read_text().splitlines()))
def norm(s):return re.sub(r"[\p{Z}\p{P}\p{C}]","",U.normalize("NFKC",s)).casefold()
def grams(s):
 s=norm(s);return {s[i:i+3] for i in range(max(0,len(s)-2))} or {s}
def sim(a,b):return len(a&b)/max(1,len(a|b))
def main():
 q=rd(D/"i09-difference-only-v1/paired-result.json","4e281247d2b41102aab3a096177d430af0ab47b975c080a59b55fbd9f9ac51e3")
 assert not any(q["automatic_thresholds"].values())
 tr=jsonl(F/"train-lineage.jsonl","81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018")
 dv=jsonl(F/"dev-lineage.jsonl","d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0")
 assert len(tr)==2000 and len(dv)==400
 n=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")["rows"]
 i01=jsonl(D/"i01-source-target-v1/train.jsonl","255a56d11b1bee44b7fc015d682db530cd6e292f14f11a801cf706194b737472")
 old=rd(D/"p0-risk-source-panel-v1/paired-result.json","b7e4db85cfb6976bc3d30667b8815754f40a0089b4d3658ec841af5853394e51")["rows"]
 prior=[]
 for folder,h in (("ngram-fusion-structure-v1","f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87"),("ngram-shadow-direction-decode-v1","80a1804ccaa18959044a94a98914b89923663c45b04a98c661dba35359f61df7"),("ngram-fact-numeric-holdout-v1","83556fe9508f4b8fa52ca75b69f4d5954eb1756f35d2aab8dce577875c368672"),("ffn-loop-actual-v1","20875e121bec003ec67885b58fcf7d9ac040dd75e14d8113a9efdfd25a35a266")):
  prior+=rd(D/folder/"plan.json",h)["rows"]
 prior+=rd(D/"ngram-student-rollout-v1/result.json","ae34947ee8c677dffc864c017225ab81047c7d69502e30855b63265d9a44fe09")["rows"]
 blocked=dv+n+i01+old+prior
 groups={r.get("article",r.get("group")) for r in blocked};exact={norm(r["source"]) for r in blocked if "source" in r}
 bg=[grams(r["source"]) for r in blocked if "source" in r]
 rows=[];counts={}
 for direction in ("zh-my","my-zh"):
  pool=[r for r in tr if r["direction"]==direction and r["article"] not in groups and norm(r["source"]) not in exact and not r["review_evidence"].get("risk") and 1<=r["response_start"]<len(r["input_ids"])<=512]
  pool.sort(key=lambda r:(r["response_start"],hashlib.sha256(("i10-retain:"+r["id"]).encode()).hexdigest()))
  assert len(pool)>=8
  counts[direction]=len(pool)
  # Deterministic strata; prioritize length coverage, no output-dependent selection.
  for j in range(8):
   subset=pool[j*len(pool)//8:(j+1)*len(pool)//8]
   center=len(subset)//2
   for k in sorted(range(len(subset)),key=lambda k:(abs(k-center),k)):
    r=subset[k]
    if r["article"] in groups:continue
    g=grams(r["source"]);near=max(sim(g,x) for x in bg)
    if near>=.8:continue
    assert hashlib.sha256(r["source"].encode()).hexdigest()==r["source_sha256"]
    rows.append(dict(id=r["id"],direction=direction,article=r["article"],source=r["source"],reference=r["target"],prompt_ids=r["input_ids"][:r["response_start"]],source_sha256=r["source_sha256"],domain=r["domain"],stratum=j,max_blocked_source_trigram_jaccard=near,split="train_retention_probe"))
    bg.append(g);groups.add(r["article"]);break
   else:raise ValueError((direction,j,"no eligible row"))
 assert len(rows)==16 and len({r["article"] for r in rows})==16
 O.mkdir(mode=0o700)
 p=O/"panel.json"
 with p.open("x") as f:json.dump(dict(rows=rows,scope="I10 train-only retention probe",counts=counts,limits="Source-only selection from frozen train split; no native/dev training labels; no known near duplicates per finite trigram guard. Actual Fusion outputs need source adequacy review before use as retention targets. Not independent gold or quality test."),f,ensure_ascii=False,indent=2,sort_keys=True)
 print("PANEL",sha(p),json.dumps(counts),flush=True)
if __name__=="__main__":main()
