"""I23 V2 actual baseline stratified by historical teacher-fact eligibility.
Reads committed evidence only: V2 scorer result, frozen manifest and the
historical free-generation fact audit. Forced-path preference is a local
probability diagnostic, not free generation quality, training admission or
candidate promotion."""
import json,hashlib,sys,pathlib
KEYS=("first","suffix","eos","sequence","mean");ARMS=("teacher","fusion");SIDES=("reference","contrast")
ROUTES=("teacher_fact_candidate","source_target_required","incumbent_protection","diagnostic_only")
FREE={"recovery":"wrong","protection":"retained","diagnostic":"uncertain"}
def sha(p):return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()  # git blob bytes on any checkout
def agg(z):
 out=dict(n=len(z))
 for a in ARMS:
  d=[r["delta"][a] for r in z]
  out[a]=dict(n=len(z),**{k+"_positive":sum(x[k]>0 for x in d) for k in KEYS},first_sequence_disagree=sum((x["first"]>0)!=(x["sequence"]>0) for x in d),sequence_delta_sum=sum(x["sequence"] for x in d),sequence_delta_min=min((x["sequence"] for x in d),default=None),sequence_delta_max=max((x["sequence"] for x in d),default=None))
 return out
def main(result,manifest,audit):
 r=json.loads(result.read_text());assert r["status"]=="ACTUAL_I23_FACT_ALIGNED_DECISION_PATH_BASELINE_V2" and len(r["rows"])==16 and len(r["files"])==64
 m={q["id"]:q for q in json.loads(manifest.read_text())["rows"]};e=json.loads(audit.read_text());assert e["manifest_blob"]=="3c0a7012bcd8d8dfe1c404f57a22632b01fce477"
 v={q["id"]:q for q in e["rows"]};assert set(m)==set(v)=={x["id"] for x in r["rows"]}
 rows=[]
 for x in r["rows"]:
  q,a=m[x["id"]],v[x["id"]]
  assert (x["direction"],x["role"],x["kind"])==(q["direction"],q["role"],q["kind"]) and (x["direction"],x["role"])==(a["direction"],a["role"]),"row labels"
  assert a["fusion_fact"]==FREE[x["role"]],"historical free-generation fact label"
  d={k:x["arms"][k]["delta"] for k in ARMS}
  rows.append(dict(id=x["id"],direction=x["direction"],role=x["role"],kind=x["kind"],route=a["route"],edited_fact=a["edited_fact"],teacher_free_fact=a["teacher_fact"],fusion_free_fact=a["fusion_fact"],tokens={k:{l:x["arms"][k][l]["tokens"] for l in SIDES} for k in ARMS},first_rank={k:{l:x["arms"][k][l]["first_rank"] for l in SIDES} for k in ARMS},prefix_logits_sha256={k:{l:x["arms"][k][l]["prefix_logits_sha256"] for l in SIDES} for k in ARMS},delta=d,sequence_gap_teacher_minus_fusion=d["teacher"]["sequence"]-d["fusion"]["sequence"],forced_vs_free="FORCED_"+("REFERENCE" if d["fusion"]["sequence"]>0 else "CONTRAST")+"_FREE_"+x["role"].upper(),teacher_complete_path="REFERENCE" if d["teacher"]["sequence"]>0 else "CONTRAST"))
 g=lambda f:[y for y in rows if f(y)];groups={"all":agg(rows),"zh-my":agg(g(lambda y:y["direction"]=="zh-my")),"my-zh":agg(g(lambda y:y["direction"]=="my-zh"))}
 for t in ROUTES:
  groups[t]=agg(g(lambda y,t=t:y["route"]==t))
  for d in ("zh-my","my-zh"):groups[d+"/"+t]=agg(g(lambda y,t=t,d=d:y["route"]==t and y["direction"]==d))
 forced={t:dict(forced_vs_free={c:sum(y["route"]==t and y["forced_vs_free"]==c for y in rows) for c in sorted({y["forced_vs_free"] for y in rows if y["route"]==t})},teacher_complete_path={c:sum(y["route"]==t and y["teacher_complete_path"]==c for y in rows) for c in ("REFERENCE","CONTRAST")}) for t in ROUTES}
 sys.stdout.buffer.write((json.dumps(dict(status="I23_V2_ACTUAL_ROUTE_STRATIFIED_SUMMARY",result_sha256=sha(result),manifest_sha256=sha(manifest),audit_sha256=sha(audit),route_counts={t:sum(y["route"]==t for y in rows) for t in ROUTES},prefix_guard_equal_within_model=sum(y["prefix_logits_sha256"][a]["reference"]==y["prefix_logits_sha256"][a]["contrast"] for y in rows for a in ARMS),prefix_guard_distinct_between_models=sum(y["prefix_logits_sha256"]["teacher"]["reference"]!=y["prefix_logits_sha256"]["fusion"]["reference"] for y in rows),forced_vs_free=forced,groups=groups,rows=rows,limits="16 historical TRAIN development sources with canonical forced paths. Sequence preference carries token length and wording bias. Forced-path preference is a local probability diagnostic, not free-generation quality; historical free outputs are not independent gold. No training admission, mask selection or candidate promotion."),ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf-8"))
if __name__=="__main__":main(*map(pathlib.Path,sys.argv[1:4]))
