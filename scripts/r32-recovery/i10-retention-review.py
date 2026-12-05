"""Freeze builder-reviewed retention paths from actual Fusion responses.
No dev/native training labels; no independent human-gold claim.
"""
import pathlib as P,hashlib,json,sys
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i10-retention-source-v1";E=R/"r32-i10-retention-probe-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):
 assert sha(p)==h,str(p)
 return json.loads(p.read_text())
# Conservative: hold even plausible output when a meaningful term is uncertain.
review={
"zh-my-000604":("HOLD","pear and cough rendered incorrectly"),
"zh-my-000557":("RETAIN","supplier cannot deliver this week; conditional activation of fallback preserved"),
"zh-my-001430":("HOLD","30 percent became 70 percent"),
"zh-my-001012":("HOLD","socket and plug relation corrupted"),
"zh-my-000428":("RETAIN","annual supply agreement expires at month end, renewal discussion two weeks before; awkward wording but core relation retained"),
"zh-my-000335":("RETAIN","grouped maritime cargo, next Tuesday berthing and advance customs broker contact preserved; LCL terminology approximate, no strong contradiction"),
"zh-my-001344":("HOLD","corporate account, opening bank and seal-change terminology uncertain/wrong"),
"zh-my-000630":("HOLD","coal store and enamel cup details corrupted"),
"my-zh-001351":("HOLD","call back rendered as call back someone/叫回来"),
"my-zh-000403":("RETAIN","kitchen gas cylinder exhausted, new one already ordered"),
"my-zh-001811":("HOLD","basket/container detail omitted; conservative"),
"my-zh-001856":("HOLD","hail rendered as rain drops"),
"my-zh-001132":("RETAIN","closing time, cashier daily revenue reconciliation with accountant retained"),
"my-zh-001121":("RETAIN","white silicone reseals gap between kitchen sink and wall to stop ingress"),
"my-zh-001041":("HOLD","lights broadened to power; conservative"),
"my-zh-000171":("RETAIN","autumn morning mountain town fog and fresh flower scent from market retained")}
def main():
 p=rd(O/"panel.json","6d396bad8a871e282780a6dd22d9dfcc070ac997f7e5e2411518307f81482924")
 q=rd(E/"result.json","95b38d9579f7f49a20873d65472c8a68da18184cbd9a6047ed57a78179f891a7")
 assert q["metrics"]["fusion"]["model_sha256"]=="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
 j=E/"fusion/runs.jsonl";assert sha(j)==q["metrics"]["fusion"]["journal_sha256"]=="6a1877486e8cf48922a53fdf8d6b0110ebe967c4d1f60c0720804e3247254586"
 runs=list(map(json.loads,j.read_text().splitlines()));assert len(runs)==18
 by={r["id"]:r for r in runs if not r["repeat"]};assert len(by)==16
 tokfile=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(tokfile)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(tokfile))
 rows=[];recs=[];raw={}
 for a in runs:
  for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):
   f=E/"fusion"/a["request_directory"]/n;assert sha(f)==a[k];raw[str(f.relative_to(R))]=a[k]
 for r in p["rows"]:
  a=by[r["id"]];d=E/"fusion"/a["request_directory"];req=json.loads((d/"request.json").read_text());resp=json.loads((d/"response.json").read_text())
  assert req["prompt"]==r["prompt_ids"] and resp["content"]==a["text"] and resp["tokens"]==a["raw_tokens"] and r["direction"]==a["direction"]
  assert hashlib.sha256(r["source"].encode()).hexdigest()==r["source_sha256"]
  decision,reason=review[r["id"].removeprefix("gemini-scale01-")]
  rec=dict(id=r["id"],direction=r["direction"],decision=decision,reason=reason,source=r["source"],actual=a["text"],finish=a["finish"],request_sha256=a["request_sha256"],response_sha256=a["response_sha256"],source_sha256=r["source_sha256"])
  if decision=="RETAIN":
   assert a["finish"]=="eos"
   ids=tok.encode(a["text"],add_special_tokens=False).ids
   assert tok.decode(ids)==a["text"] and 120025 not in ids and len(ids)>=4
   seq=r["prompt_ids"]+ids+[120025];assert len(seq)<=512
   # Canonical re-tokenized actual output, not necessarily exact generation token IDs.
   rows.append(dict(id=r["id"],article=r["article"],direction=r["direction"],source=r["source"],target=a["text"],input_ids=seq,response_start=len(r["prompt_ids"]),source_sha256=r["source_sha256"],target_origin="actual_fusion_builder_reviewed",raw_tokens_equal_canonical=a["raw_tokens"] in (ids,ids+[120025]),response_sha256=a["response_sha256"]))
  recs.append(rec)
 assert len(rows)==7 and len(raw)==54
 f=O/"retain.jsonl"
 with f.open("x") as out:
  for r in rows:out.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n")
 result=dict(status="SCOPED_BUILDER_REVIEWED_RETENTION",rows=rows,review=recs,raw=raw,retain_sha256=sha(f),direction_counts={d:sum(r["direction"]==d for r in rows) for d in ("zh-my","my-zh")},response_tokens={d:sum(len(r["input_ids"])-r["response_start"] for r in rows if r["direction"]==d) for d in ("zh-my","my-zh")},limits="Seven scoped builder-screened actual Fusion targets, not human gold; 9 HOLD. Retention cache must use same frozen training representation prior to update. No dev/native labels, no training yet.")
 out=O/"review-result.json"
 with out.open("x") as g:json.dump(result,g,ensure_ascii=False,indent=2,sort_keys=True)
 print("RESULT",sha(out),json.dumps({k:v for k,v in result.items() if k not in ("rows","review","raw")}),flush=True)
if __name__=="__main__":main()
