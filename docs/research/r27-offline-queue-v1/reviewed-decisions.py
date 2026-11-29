"""Offline P1-02 integration: exact reviewed score, adjudication and intervention inputs.
Trust pins are external independent receipt identities, not locally issued approvals."""
import pathlib,importlib.util,hashlib,json,math,sys
P=pathlib.Path
def mod(n,f):
 s=importlib.util.spec_from_file_location(n,P(__file__).with_name(f));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
s=mod("stats","statistical-ranking.py");d=mod("decision","decision-policy.py");m=mod("mask","mask-proposals.py")
def need(v,msg):
 if not v:raise ValueError(msg)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=False).encode()).hexdigest()
def bind(value,expected):need(digest(value)==expected,"external receipt pin")
def quality(freeze,stats,judgments,review,pins):
 for n,x in (("freeze",freeze),("stats",stats),("judgments",judgments),("review",review)):bind(x,pins[n])
 need(review["verdict"]=="ACCEPT_SCORING_INPUTS" and review["independent"] is True and review["freeze_sha256"]==pins["freeze"] and review["stats_sha256"]==pins["stats"] and review["judgments_sha256"]==pins["judgments"],"review binding")
 phase=freeze["phase"];groups=freeze["groups"];need(len(groups)==len(set(groups)) and (phase=="main" and len(groups)==32 or phase=="confirmation" and len(groups)==16),"phase groups")
 need(stats["signature"]==s.SIGNATURE and stats["group_order"]==groups and set(stats["models"])==set(judgments["models"]) and "teacher" in stats["models"],"stats/judgment inventory")
 need(stats["raw_journal_sha256"]==judgments["raw_journal_sha256"]==review["raw_journal_sha256"],"same raw evidence")
 need(set(freeze["rows"])=={g+"/"+direction for g in groups for direction in s.DIRS},"row matrix")
 for name,ds in judgments["models"].items():
  need(set(ds)==set(freeze["rows"]),"judgment matrix")
  for row,x in ds.items():
   need(x["row_id"]==freeze["rows"][row] and x["adjudication_status"]=="FINAL" and x["severity"] in ("none","minor","major","critical") and x["category"] in (None,*d.CATS),"adjudication")
   need(set(x["raw_flags"])=={"empty","truncated","digit"} and all(type(v) is bool for v in x["raw_flags"].values()),"raw flags")
 result=s.evaluate(dict(signature=s.SIGNATURE,groups=groups),stats["models"])
 gates={}
 def flags(x):return dict(x["raw_flags"],severe=x["severity"] in ("major","critical"))
 for name in result["models"]:
  rows=[]
  for g in groups:
   for direction in s.DIRS:
    k=g+"/"+direction;u=judgments["models"]["teacher"][k];v=judgments["models"][name][k]
    tf,cf=flags(u),flags(v)
    loss=s.score(stats["models"]["teacher"][direction][g])-s.score(stats["models"][name][direction][g])
    rows.append(dict(group=g,direction=direction,id=freeze["rows"][k],sentence_loss=loss,new_major_category=v["category"] if cf["severe"] and (not tf["severe"] or v["category"]!=u["category"]) else None,teacher=tf,candidate=cf))
  gates[name]=d.hard_gate(rows,expected_groups=groups,phase=phase)
  if phase=="main":gates[name]["diagnostics"]=d.diagnostics(rows,result["models"][name]["delta"])
  gates[name]["quality_pass"]=gates[name]["pass_gate"] and result["models"][name]["research_numeric_pass"]
 return dict(status="REVIEW_BOUND_RESEARCH_EVALUATION_NOT_FORMAL_ACCEPTANCE",phase=phase,inputs=pins,statistics=result,gates=gates)
def proposals(original,registry,evidence,review,pins,*,original_digest):
 for k,v in (("registry",registry),("evidence",evidence),("review",review)):bind(v,pins[k])
 need(m.digest(original)==original_digest==registry["original_sha256"],"original mask")
 need(review["verdict"]=="ACCEPT_INTERVENTION_EVIDENCE" and review["independent"] is True and review["registry_sha256"]==pins["registry"] and review["evidence_sha256"]==pins["evidence"],"intervention review")
 loss=registry["loss_groups"];prot=registry["protection_groups"];ids=registry["interventions"]
 need(len(ids)<=4 and len(set(ids))==len(ids) and set(evidence)==set(ids),"intervention inventory")
 rows=registry["rows"];need(set(rows)==set(loss)|set(prot) and len({x["row_id"] for x in rows.values()})==len(rows),"group binding")
 values=[]
 for k,v in ids.items():
  e=evidence[k];need(e["swap"]==v and set(e["rows"])==set(rows),"swap receipt")
  rr={}
  for group,x in e["rows"].items():
   row=rows[group];need(x["row"]==row and row["target_token"]!=row["competing_token"] and len(row["prefix_sha256"])==64,"frozen target/control")
   need(x["backend_pair_status"]=="VERIFIED" and set(x["paths"])=={"cpu","native"},"backend pair")
   for pair in x["paths"].values():need(set(pair)=={"control","intervention"} and all(len(z["receipt_sha256"])==64 and math.isfinite(z["target"]) and math.isfinite(z["competing"]) for z in pair.values()),"raw margin evidence")
   def delta(p):return (p["intervention"]["target"]-p["intervention"]["competing"])-(p["control"]["target"]-p["control"]["competing"])
   rr[group]=dict(cpu_margin_delta=delta(x["paths"]["cpu"]),native_margin_delta=delta(x["paths"]["native"]),same_backend_pair_verified=True)
  values.append(dict(**v,rows=rr))
 out=m.propose(original,loss,prot,values);need(all(x["mask_sha256"]!=original_digest for x in out["masks"]),"distinct from original")
 return dict(inputs=pins,proposal=out)
def selftest():
 # Full confirmation hard gate with a new event, and frozen missing-group negative.
 z=dict(empty=False,truncated=False,digit=False,severe=False);groups=[str(i) for i in range(16)]
 rows=[dict(group=g,direction=k,id=g+"/"+k,sentence_loss=0.,new_major_category=None,teacher=dict(z),candidate=dict(z)) for g in groups for k in d.DIRS]
 assert d.hard_gate(rows,phase="confirmation",expected_groups=groups)["pass_gate"]
 rows[0]["candidate"]["digit"]=True;assert not d.hard_gate(rows,phase="confirmation",expected_groups=groups)["pass_gate"]
 try:d.hard_gate(rows[:-1],phase="confirmation",expected_groups=groups)
 except ValueError:pass
 else:raise AssertionError("missing row")
 orig={str(i):list(range(96)) for i in range(1,48)}
 gs=list("abcdefg");reg=dict(original_sha256=m.digest(orig),loss_groups=gs[:3],protection_groups=gs[3:],interventions={"x":dict(layer=1,remove=0,add=96)},rows={g:dict(row_id=g,target_token=1,competing_token=2,prefix_sha256="a"*64) for g in gs})
 def pair(g):return dict(control=dict(target=0.,competing=0.,receipt_sha256="1"*64),intervention=dict(target=1. if g in gs[:3] else 0.,competing=0.,receipt_sha256="2"*64))
 ev={"x":dict(swap=reg["interventions"]["x"],rows={g:dict(row=reg["rows"][g],backend_pair_status="VERIFIED",paths={b:pair(g) for b in ("cpu","native")}) for g in gs})}
 pins=dict(registry=digest(reg),evidence=digest(ev));rev=dict(verdict="ACCEPT_INTERVENTION_EVIDENCE",independent=True,registry_sha256=pins["registry"],evidence_sha256=pins["evidence"]);pins["review"]=digest(rev)
 assert len(proposals(orig,reg,ev,rev,pins,original_digest=m.digest(orig))["proposal"]["masks"])==1
 ev["x"]["rows"]["a"]["paths"]["cpu"]["intervention"]["target"]=9.
 try:proposals(orig,reg,ev,rev,pins,original_digest=m.digest(orig))
 except ValueError:pass
 else:raise AssertionError("evidence tamper")
 print("PASS frozen confirmation hard gate, intervention identity/margin derivation and tamper negatives; actual reviewer evidence NOT_RUN")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
