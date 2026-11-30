"""Prospective research decision preparation. No dataset access or model execution."""
import math,sys
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
CATS=("meaning_reversal","omission","addition","number_entity","wrong_language","semantic_repetition","truncation","other")
HARD=("empty","truncated","digit","severe")
def need(v,m):
 if not v:raise ValueError(m)
def check(records,*,expected_groups=None,phase="main"):
 need(phase in ("main","confirmation","validation","test"),"phase")
 size=32 if phase=="main" else 16 if phase=="confirmation" else len(expected_groups or [])
 need(size>=120 if phase in ("validation","test") else size in (16,32),"group count")
 need(len(records)==size*6,"aligned rows")
 pairs={(r["group"],r["direction"]) for r in records};groups={r["group"] for r in records}
 need(len(groups)==size and pairs=={(g,d) for g in groups for d in DIRS} and len(pairs)==len(records),"aligned matrix")
 need(len({r["id"] for r in records})==size*6,"unique IDs")
 if expected_groups is not None:need(len(expected_groups)==size and set(expected_groups)==groups,"frozen groups")
 elif phase!="main":raise ValueError("frozen group inventory required")
 for r in records:
  need(type(r["id"]) is str and type(r["group"]) is str and math.isfinite(r["sentence_loss"]),"row identity")
  need(r["new_major_category"] is None or r["new_major_category"] in CATS,"adjudicated category")
  for role in ("teacher","candidate"):
   need(set(r[role])==set(HARD) and all(type(v) is bool for v in r[role].values()),"hard flag coverage")
 return sorted(groups)
def hard_gate(records,*,expected_groups=None,phase="main"):
 """Stricter prospective proposal: no new per-group event, even if counts net out."""
 check(records,expected_groups=expected_groups,phase=phase);out={}
 for d in DIRS:
  rows=[r for r in records if r["direction"]==d];out[d]={}
  for k in HARD:
   t=sum(r["teacher"][k] for r in rows);c=sum(r["candidate"][k] for r in rows)
   new=sorted(r["group"] for r in rows if r["candidate"][k] and not r["teacher"][k])
   out[d][k]=dict(teacher=t,candidate=c,new_groups=new,pass_gate=c<=t and not new)
 return dict(pass_gate=all(v["pass_gate"] for d in out.values() for v in d.values()),directions=out)
def diagnostics(records,delta):
 check(records);need(set(delta)==set(DIRS) and all(math.isfinite(x) for x in delta.values()),"direction scores")
 triggers=[]
 for d in DIRS:
  rows=[r for r in records if r["direction"]==d]
  losses=[r for r in rows if r["sentence_loss"]>=5]
  cats={c:[r for r in rows if r["new_major_category"]==c] for c in CATS}
  if delta[d]<-1 and len(losses)>=4:triggers.extend(losses)
  for c in CATS:
   if len(cats[c])>=3:triggers.extend(cats[c])
 # Exact order, one row per aligned group; prioritise semantic major over score-only.
 candidates=sorted({r["id"]:r for r in triggers}.values(),key=lambda r:(r["new_major_category"] is None,-r["sentence_loss"],DIRS.index(r["direction"]),r["id"]))
 selected=[];used=set()
 for r in candidates:
  if r["group"] not in used and len(selected)<8:selected.append(r);used.add(r["group"])
 if not selected:return dict(status="STOP_NO_ACTIONABLE_RECURRENT_FAILURE",loss_ids=[],protection_ids=[])
 # Protection rows: unaffected directions first; minimal loss, one group per direction.
 protect=[]
 for d in sorted(DIRS,key=lambda d:(any(r["direction"]==d for r in selected),DIRS.index(d))):
  rows=sorted((r for r in records if r["direction"]==d and r["group"] not in used and r["new_major_category"] is None and r["sentence_loss"]<=0 and not any(r["candidate"][k] and not r["teacher"][k] for k in HARD)),key=lambda r:(r["id"],))
  if rows:protect.append(rows[0]);used.add(rows[0]["group"])
  if len(protect)==4:break
 if len(protect)!=4:return dict(status="STOP_INSUFFICIENT_PROTECTION",loss_ids=[r["id"] for r in selected],protection_ids=[r["id"] for r in protect])
 return dict(status="DIAGNOSTIC_PROPOSAL_ONLY",loss_ids=[r["id"] for r in selected],protection_ids=[r["id"] for r in protect],maximum_intervention_trajectories=6*(len(selected)+len(protect)),limits="4 interventions+2 controls per row, no retry. Actual intervention IDs and backend agreement separately frozen/reviewed.")
def selftest():
 z={k:False for k in HARD};rows=[dict(group=f"g{i:02}",direction=d,id=f"{d}:{i:02}",sentence_loss=0.,new_major_category=None,teacher=dict(z),candidate=dict(z)) for i in range(32) for d in DIRS];delta={d:0. for d in DIRS}
 assert hard_gate(rows)["pass_gate"] and diagnostics(rows,delta)["status"].startswith("STOP")
 delta["zh-my"]=-2.
 for r in rows:
  if r["direction"]=="zh-my" and r["group"]<"g04":r["sentence_loss"]=6.
 a=diagnostics(rows,delta);assert len(a["loss_ids"])==4 and len(a["protection_ids"])==4 and a==diagnostics(rows[::-1],delta)
 rows[0]["candidate"]["digit"]=True;rows[6]["teacher"]["digit"]=True;assert not hard_gate(rows)["pass_gate"]
 try:check(rows[:-1])
 except ValueError:pass
 else:raise AssertionError("missing group accepted")
 print("PASS synthetic deterministic loss/protection selection, hard paired event gate, missing matrix negative. Proposed stricter gate; no historical reclassification.")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
