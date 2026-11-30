"""Offline P1-02 integration: exact reviewed score, adjudication and intervention inputs.
Trust pins are external independent receipt identities, not locally issued approvals."""
import pathlib,importlib.util,hashlib,json,math,sys,re
P=pathlib.Path
def mod(n,f):
 s=importlib.util.spec_from_file_location(n,P(__file__).with_name(f));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
s=mod("stats","statistical-ranking.py");d=mod("decision","decision-policy.py");m=mod("mask","mask-proposals.py")
def need(v,msg):
 if not v:raise ValueError(msg)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=False).encode()).hexdigest()
def hex64(x):return isinstance(x,str) and re.fullmatch(r"[0-9a-f]{64}",x) is not None
def bind(value,expected):need(hex64(expected) and digest(value)==expected,"external receipt pin")
def model_inventory(freeze):
 models=freeze["models"];need(isinstance(models,dict) and "teacher" in models and all(hex64(x) for x in models.values()) and len(set(models.values()))==len(models),"model identities")
 if freeze["phase"]=="confirmation":
  need(freeze["winner"]!="teacher" and set(models)=={"teacher",freeze["winner"]} and hex64(freeze["winner_review_sha256"]),"exact frozen winner")
 else:
  masks=freeze["frozen_candidates"];need(len(masks)<=2 and len(set(masks))==len(masks) and all(hex64(x) for x in masks) and set(models)=={"teacher","original96",*masks},"exact main candidates")
 return models
def journal_binding(freeze,stats,judgments,journal_bytes,review):
 models=model_inventory(freeze);h=hashlib.sha256(journal_bytes).hexdigest()
 need(h==stats["raw_journal_sha256"]==judgments["raw_journal_sha256"]==review["raw_journal_sha256"],"actual journal bytes")
 need(review["model_inventory_sha256"]==digest(models) and review["freeze_receipt_sha256"]==freeze["freeze_receipt_sha256"] and hex64(freeze["freeze_receipt_sha256"]),"reviewed frozen inventory")
 if freeze["phase"]=="confirmation":need(review["winner_review_sha256"]==freeze["winner_review_sha256"],"winner receipt")
 need(set(models)==set(stats["models"])==set(judgments["models"]),"exact model matrix")
 j=json.loads(journal_bytes);need(j["phase"]==freeze["phase"] and set(j["models"])==set(models),"journal phase")
 for name,rows in j["models"].items():
  need(set(rows)==set(freeze["rows"]),"journal rows")
  for k,v in rows.items():
   need(v["row_id"]==freeze["rows"][k] and v["model_sha256"]==models[name] and hex64(v["native_record_sha256"]),"journal identity")
   g,direction=k.rsplit("/",1);x=judgments["models"][name][k]
   need(v["stats"]==stats["models"][name][direction][g] and v["raw_flags"]==x["raw_flags"] and x["native_record_sha256"]==v["native_record_sha256"] and hex64(x["adjudication_receipt_sha256"]),"journal/stat/adjudication binding")
 return models
def quality(freeze,stats,judgments,review,pins,*,journal_bytes,bridge_inputs):
 bridge=mod("quality_bridge","quality-bridge.py")
 need(review["bridge_authority_sha256"]==digest(bridge_inputs["authority"]),"independent bridge authority")
 derived=bridge.derive(freeze,**bridge_inputs)
 need(derived["journal_bytes"]==journal_bytes and derived["stats"]==stats and derived["judgments"]==judgments,"raw capture derived scoring")
 return _quality(freeze,stats,judgments,review,pins,journal_bytes=journal_bytes)
def _quality(freeze,stats,judgments,review,pins,*,journal_bytes):
 for n,x in (("freeze",freeze),("stats",stats),("judgments",judgments),("review",review)):bind(x,pins[n])
 need(review["verdict"]=="ACCEPT_SCORING_INPUTS" and review["independent"] is True and review["freeze_sha256"]==pins["freeze"] and review["stats_sha256"]==pins["stats"] and review["judgments_sha256"]==pins["judgments"],"review binding")
 journal_binding(freeze,stats,judgments,journal_bytes,review)
 phase=freeze["phase"];groups=freeze["groups"];need(len(groups)==len(set(groups)) and (phase=="main" and len(groups)==32 or phase=="confirmation" and len(groups)==16),"phase groups")
 need(stats["signature"]==s.SIGNATURE and stats["group_order"]==groups and set(stats["models"])==set(judgments["models"]) and "teacher" in stats["models"],"stats/judgment inventory")
 need(stats["raw_journal_sha256"]==judgments["raw_journal_sha256"]==review["raw_journal_sha256"],"same raw evidence")
 need(set(freeze["rows"])=={g+"/"+direction for g in groups for direction in s.DIRS},"row matrix")
 for name,ds in judgments["models"].items():
  need(set(ds)==set(freeze["rows"]),"judgment matrix")
  for row,x in ds.items():
   need(x["row_id"]==freeze["rows"][row] and x["adjudication_status"]=="FINAL" and x["severity"] in ("none","minor","major","critical") and x["category"] in (None,*d.CATS) and (x["category"] is None)==(x["severity"]=="none"),"adjudication")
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
def proposals(original,registry,evidence,review,pins,*,original_digest,diagnostics,receipts):
 for k,v in (("registry",registry),("evidence",evidence),("review",review),("diagnostics",diagnostics)):bind(v,pins[k])
 need(registry["diagnostics_sha256"]==pins["diagnostics"]==review["diagnostics_sha256"] and diagnostics["status"]=="DIAGNOSTIC_PROPOSAL_ONLY","frozen diagnostic selection")
 need(hex64(registry["driver_sha256"]) and registry["driver_sha256"]==review["driver_sha256"],"diagnostic driver")
 need(0<len(receipts)<=72 and all(hex64(k) and hashlib.sha256(raw).hexdigest()==k for k,raw in receipts.items()),"trajectory receipt bytes and global budget")
 referenced=set();trajectory_ids=set()
 need(m.digest(original)==original_digest==registry["original_sha256"],"original mask")
 need(review["verdict"]=="ACCEPT_INTERVENTION_EVIDENCE" and review["independent"] is True and review["registry_sha256"]==pins["registry"] and review["evidence_sha256"]==pins["evidence"],"intervention review")
 loss=registry["loss_groups"];prot=registry["protection_groups"];ids=registry["interventions"]
 need(len(ids)<=4 and len(set(ids))==len(ids) and set(evidence)==set(ids),"intervention inventory")
 rows=registry["rows"];need(set(rows)==set(loss)|set(prot) and len({x["row_id"] for x in rows.values()})==len(rows),"group binding")
 need([rows[g]["row_id"] for g in loss]==diagnostics["loss_ids"] and [rows[g]["row_id"] for g in prot]==diagnostics["protection_ids"],"frozen diagnostic IDs")
 values=[]
 for k,v in ids.items():
  e=evidence[k];need(e["swap"]==v and set(e["rows"])==set(rows),"swap receipt")
  rr={}
  for group,x in e["rows"].items():
   row=rows[group];need(x["row"]==row and row["target_token"]!=row["competing_token"] and len(row["prefix_sha256"])==64,"frozen target/control")
   need(x["backend_pair_status"]=="VERIFIED" and set(x["paths"])=={"cpu","native"},"backend pair")
   for backend,pair in x["paths"].items():
    need(set(pair)=={"control","intervention"},"raw margin evidence")
    for phase,z in pair.items():
     h=z["receipt_sha256"];need(hex64(h) and h in receipts,"receipt bytes")
     rec=json.loads(receipts[h]);need(rec["driver_sha256"]==registry["driver_sha256"] and rec["row"]==row and rec["group"]==group and rec["backend"]==backend and rec["phase"]==phase and rec["intervention_id"]==(None if phase=="control" else k),"receipt identity")
     need(rec["target"]==z["target"] and rec["competing"]==z["competing"] and all(math.isfinite(rec[t]) for t in ("target","competing")),"raw margin")
     if h not in referenced:need(rec["trajectory_id"] not in trajectory_ids,"trajectory replay");trajectory_ids.add(rec["trajectory_id"])
     referenced.add(h)
   def delta(p):return (p["intervention"]["target"]-p["intervention"]["competing"])-(p["control"]["target"]-p["control"]["competing"])
   rr[group]=dict(cpu_margin_delta=delta(x["paths"]["cpu"]),native_margin_delta=delta(x["paths"]["native"]),same_backend_pair_verified=True)
  values.append(dict(**v,rows=rr))
 need(referenced==set(receipts),"complete trajectory inventory")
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
 di=dict(status="DIAGNOSTIC_PROPOSAL_ONLY",loss_ids=gs[:3],protection_ids=gs[3:]);reg["diagnostics_sha256"]=digest(di);reg["driver_sha256"]="a"*64
 receipts={}
 def pair(g,b):
  out={}
  for phase in ("control","intervention"):
   z=dict(driver_sha256=reg["driver_sha256"],row=reg["rows"][g],group=g,backend=b,phase=phase,intervention_id=None if phase=="control" else "x",trajectory_id=f"{g}/{b}/{phase}",target=1. if g in gs[:3] and phase=="intervention" else 0.,competing=0.)
   raw=json.dumps(z,sort_keys=True).encode();h=hashlib.sha256(raw).hexdigest();receipts[h]=raw;out[phase]=dict(target=z["target"],competing=z["competing"],receipt_sha256=h)
  return out
 ev={"x":dict(swap=reg["interventions"]["x"],rows={g:dict(row=reg["rows"][g],backend_pair_status="VERIFIED",paths={b:pair(g,b) for b in ("cpu","native")}) for g in gs})}
 pins=dict(registry=digest(reg),evidence=digest(ev),diagnostics=digest(di));rev=dict(verdict="ACCEPT_INTERVENTION_EVIDENCE",independent=True,registry_sha256=pins["registry"],evidence_sha256=pins["evidence"],diagnostics_sha256=pins["diagnostics"],driver_sha256=reg["driver_sha256"]);pins["review"]=digest(rev)
 args=dict(original_digest=m.digest(orig),diagnostics=di,receipts=receipts)
 assert len(proposals(orig,reg,ev,rev,pins,**args)["proposal"]["masks"])==1
 ev["x"]["rows"]["a"]["paths"]["cpu"]["intervention"]["target"]=9.
 try:proposals(orig,reg,ev,rev,pins,**args)
 except ValueError:pass
 else:raise AssertionError("evidence tamper")
 f=dict(phase="confirmation",winner="original96",winner_review_sha256="a"*64,freeze_receipt_sha256="b"*64,models={"teacher":"c"*64,"original96":"d"*64},rows={"g/zh-my":"r"})
 v=dict(row_id="r",model_sha256="c"*64,native_record_sha256="e"*64,stats=[1,1,1]*8,raw_flags=dict(empty=False,truncated=False,digit=False))
 j=dict(phase="confirmation",models={"teacher":{"g/zh-my":v},"original96":{"g/zh-my":dict(v,model_sha256="d"*64)}});raw=json.dumps(j).encode();h=hashlib.sha256(raw).hexdigest()
 st=dict(raw_journal_sha256=h,models={n:{"zh-my":{"g":v["stats"]}} for n in j["models"]});ju=dict(raw_journal_sha256=h,models={n:{"g/zh-my":dict(raw_flags=v["raw_flags"],native_record_sha256="e"*64,adjudication_receipt_sha256="f"*64)} for n in j["models"]})
 rr=dict(raw_journal_sha256=h,model_inventory_sha256=digest(f["models"]),freeze_receipt_sha256="b"*64,winner_review_sha256="a"*64)
 assert journal_binding(f,st,ju,raw,rr)==f["models"]
 for ff,ss,bb in ((dict(f,models=dict(f["models"],extra="1"*64)),st,raw),(f,dict(st,raw_journal_sha256="not-a-digest"),raw),(f,st,raw+b" ")):
  try:journal_binding(ff,ss,ju,bb,rr)
  except ValueError:pass
  else:raise AssertionError("unfrozen candidate or journal accepted")
 print("PASS frozen confirmation hard gate, intervention identity/margin derivation and tamper negatives; actual reviewer evidence NOT_RUN")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
