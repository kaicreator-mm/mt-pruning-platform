"""Durable budget reservation bound to externally reviewed events, synthetic tests."""
import hashlib,json,sqlite3,pathlib,importlib.util,tempfile,sys,re
P=pathlib.Path
s=importlib.util.spec_from_file_location("budget",P(__file__).with_name("request-budget.py"));b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
def need(v,m):
 if not v:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=False).encode()
def dig(x):return hashlib.sha256(canon(x)).hexdigest()
def hex64(x):return isinstance(x,str) and re.fullmatch(r"[0-9a-f]{64}",x) is not None
def module(n,f):
 sp=importlib.util.spec_from_file_location(n,P(__file__).with_name(f));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def sha(raw):return hashlib.sha256(raw).hexdigest()
ORIG="23d615b5f6e33af73c008729a34b3a0dbe9713508a5fd299b72ee9559180e8e7"
class Authority:
 def __init__(self,path,anchor):
  need(path==path.resolve() and str(path)==anchor["registry_path"] and anchor["scope"]=="R27_NATIVE_CALIBRATION_SINGLE_BUDGET","canonical registry")
  self.scope=anchor["scope"];self.task=anchor["task_sha256"];need(hex64(self.task),"task digest");self.db=sqlite3.connect(path,isolation_level=None,timeout=5)
  self.db.execute("PRAGMA synchronous=FULL")
  self.db.execute("CREATE TABLE IF NOT EXISTS budgets(scope TEXT PRIMARY KEY, task TEXT NOT NULL)")
  self.db.execute("CREATE TABLE IF NOT EXISTS events(scope TEXT, seq INTEGER, digest TEXT UNIQUE, payload TEXT, PRIMARY KEY(scope,seq))")
  self.db.execute("CREATE TABLE IF NOT EXISTS receipts(digest TEXT PRIMARY KEY, payload BLOB NOT NULL)")
  self.db.execute("CREATE TABLE IF NOT EXISTS event_receipts(event_digest TEXT, kind TEXT, receipt_digest TEXT, PRIMARY KEY(event_digest,kind))")
  self.db.execute("INSERT OR IGNORE INTO budgets VALUES(?,?)",(self.scope,self.task))
  need(self.db.execute("SELECT task FROM budgets WHERE scope=?",(self.scope,)).fetchone()[0]==self.task,"different task reuse")
 def receipt(self,h):
  row=self.db.execute("SELECT payload FROM receipts WHERE digest=?",(h,)).fetchone()
  need(row is not None and sha(row[0])==h,"stored receipt identity");return row[0]
 def store(self,event_hash,kind,raw):
  h=sha(raw);self.db.execute("INSERT OR IGNORE INTO receipts VALUES(?,?)",(h,raw))
  need(self.receipt(h)==raw,"receipt collision")
  self.db.execute("INSERT INTO event_receipts VALUES(?,?,?)",(event_hash,kind,h))
 def verified_quality(self,events,quality_inputs,quality_bytes):
  need(quality_inputs is not None and quality_bytes is not None,"quality evidence required")
  d=module("decisions","reviewed-decisions.py");freeze=quality_inputs["freeze"];bridge=quality_inputs["bridge_inputs"]
  need(freeze["phase"]=="main","main quality only")
  passed={e["wave"].split("/",1)[1]:e for e in events if e["type"]=="finish" and e["status"]=="PASS" and e["wave"].startswith("main/")}
  need(set(passed)==set(freeze["models"])==set(bridge["waves"]),"admitted model coverage")
  for name,end in passed.items():
   rb=self.receipt(end["replay_sha256"]);start=bridge["waves"][name]["event"]
   need(json.loads(rb)["reservation_sha256"]==dig(start) and start["attempt_sha256"]==end["attempt_sha256"] and start["model_sha256"]==freeze["models"][name] and dig(json.loads(rb))==bridge["authority"]["wave_pins"][name],"admitted raw replay chain")
  result=d.quality(**quality_inputs)
  need(canon(result)==quality_bytes,"actual quality result")
  return result
 def append(self,event,review,expected_review_sha,expected_previous,*,replay_bytes=None,evidence_bytes=None,mechanism_bytes=None,wave_inputs=None,quality_inputs=None,quality_bytes=None,proposal_inputs=None):
  need(dig(review)==expected_review_sha and review["event_sha256"]==dig(event) and review["task_sha256"]==self.task and review["independent"] is True and review["verdict"]=="ACCEPT_EXACT_EVENT","reviewed event")
  if event["type"] in ("freeze_masks","freeze_winner"):
   field="evidence_sha256" if event["type"]=="freeze_masks" else "ranking_sha256"
   for k in (field,"review_sha256"):need(hex64(event[k]) and review[k]==event[k],"frozen evidence identity")
   need(evidence_bytes is not None and hashlib.sha256(evidence_bytes).hexdigest()==event[field],"actual frozen evidence bytes")
   evidence=json.loads(evidence_bytes)
   need(quality_bytes is not None and sha(quality_bytes)==evidence["quality_receipt_sha256"]==review["quality_receipt_sha256"],"actual quality bytes")
  if event["type"]=="start":
   need(all(hex64(event[k]) and review[k]==event[k] for k in ("driver_sha256","plan_sha256","input_sha256","model_sha256","attempt_sha256")),"exact wave")
   if event["wave"].split("/",1)[1]!="teacher":
    need(review.get("mechanism_verdict")=="ACCEPT_SCOPED_REAL_MASK_EQUIVALENCE" and hex64(review.get("mechanism_receipt_sha256")) and mechanism_bytes is not None and hashlib.sha256(mechanism_bytes).hexdigest()==review["mechanism_receipt_sha256"]==event["mechanism_receipt_sha256"],"candidate mechanism")
    mech=json.loads(mechanism_bytes);name=event["wave"].split("/",1)[1]
    need(mech["verdict"]=="ACCEPT_SCOPED_REAL_MASK_EQUIVALENCE" and mech["model_sha256"]==event["model_sha256"] and mech["independent"] is True and mech["mask_sha256"]==(ORIG if name=="original96" else name) and type(mech["model_bytes"]) is int and mech["model_bytes"]>0,"exact model mechanism receipt")
  if event["type"]=="finish":
   need(replay_bytes is not None and hashlib.sha256(replay_bytes).hexdigest()==event["replay_sha256"]==review["replay_sha256"],"actual replay receipt")
   replay=json.loads(replay_bytes);need(isinstance(replay.get("records"),list) and len(replay["records"])==event["requests"],"complete replay records");need(replay["status"]=="NATIVE_WAVE_RECORDS_REPLAYED_NOT_QUALITY" and replay["journal_sha256"]==event["receipt_sha256"] and replay["requests"]==event["requests"] and hex64(replay["plan_sha256"]),"replay result")
   need(hex64(event["receipt_sha256"]) and hex64(event["attempt_sha256"]) and review["attempt_sha256"]==event["attempt_sha256"] and review["journal_sha256"]==event["receipt_sha256"] and review["actual_requests"]==event["requests"],"journal receipt")
  self.db.execute("BEGIN IMMEDIATE")
  try:
   rows=self.db.execute("SELECT seq,digest,payload FROM events WHERE scope=? ORDER BY seq",(self.scope,)).fetchall()
   need(all(seq==i and dig(json.loads(raw))==h for i,(seq,h,raw) in enumerate(rows)),"registry integrity")
   need((rows[-1][1] if rows else None)==expected_previous,"stale event")
   events=[json.loads(raw) for _,_,raw in rows]
   if event["type"]=="finish":
    starts=[e for e in events if e["type"]=="start"];need(starts and starts[-1]["attempt_sha256"]==event["attempt_sha256"] and replay["reservation_sha256"]==dig(starts[-1]),"exact attempt finish")
    need(wave_inputs is not None and set(wave_inputs)=={"plan","panel_bytes"},"actual wave inputs")
    c=module("calibration","calibration-wave.py");_,proto=c.modules();plan=wave_inputs["plan"];panel=wave_inputs["panel_bytes"]
    fresh=c.verify_native_wave(P(plan["destination"]),plan,starts[-1],panel,proto)
    need(canon(fresh)==replay_bytes,"exact raw replay result")
    for old in (e for e in events if e["type"]=="finish"):
     need(old["replay_sha256"]!=event["replay_sha256"],"reused replay")
   if event["type"] in ("freeze_masks","freeze_winner"):
    quality=self.verified_quality(events,quality_inputs,quality_bytes)
    if event["type"]=="freeze_masks":
     diag=quality["gates"]["original96"]["diagnostics"]
     if diag["status"]=="DIAGNOSTIC_PROPOSAL_ONLY":
      need(proposal_inputs is not None,"reviewed intervention evidence")
      d=module("decisions","reviewed-decisions.py")
      need(proposal_inputs["diagnostics"]==diag and proposal_inputs["original_digest"]==ORIG,"frozen diagnostic input")
      proposed=d.proposals(**proposal_inputs)
      masks=[x["mask_sha256"] for x in proposed["proposal"]["masks"]]
     else:masks=[]
     need(evidence["masks"]==event["masks"]==masks,"derived candidate freeze")
    else:
     candidates=[];names={}
     for name,gate in quality["gates"].items():
      end=next(e for e in events if e["type"]=="finish" and e["wave"]=="main/"+name and e["status"]=="PASS")
      start=next(e for e in events if e["type"]=="start" and e["attempt_sha256"]==end["attempt_sha256"])
      mech=json.loads(self.receipt(start["mechanism_receipt_sha256"]))
      mask=mech["mask_sha256"];names[mask]=name
      candidates.append(dict(mask_sha256=mask,delta=quality["statistics"]["models"][name]["delta"],hard_pass=gate["pass_gate"],bytes=mech["model_bytes"],mechanism_accepted=True))
     rank=module("rank","statistical-ranking.py").rank(candidates)
     need(rank["freeze_candidate"] is not None and names[rank["freeze_candidate"]]==event["winner"]==evidence["freeze_candidate"] and evidence["ranking"]==rank,"deterministic winner")
   if event["type"]=="start":
    need(not any(e["type"]=="start" and e["attempt_sha256"]==event["attempt_sha256"] for e in events),"attempt replay")
    if event["wave"].startswith("confirm/"):
     main="main/"+event["wave"].split("/",1)[1];prior=[e for e in events if e["type"]=="start" and e["wave"]==main]
     need(prior and prior[-1]["model_sha256"]==event["model_sha256"],"frozen confirmation model")
   result=b.verify(events+[event])
   eh=dig(event)
   self.db.execute("INSERT INTO events VALUES(?,?,?,?)",(self.scope,len(rows),eh,canon(event).decode()))
   for kind,raw in (("review",canon(review)),("replay",replay_bytes),("evidence",evidence_bytes),("mechanism",mechanism_bytes),("quality",quality_bytes)):
    if raw is not None:self.store(eh,kind,raw)
   if wave_inputs is not None:
    self.store(eh,"plan",canon(wave_inputs["plan"]));self.store(eh,"panel",wave_inputs["panel_bytes"])
   if quality_inputs is not None:
    bridge=quality_inputs["bridge_inputs"]
    self.store(eh,"scoring_review",canon(quality_inputs["review"]));self.store(eh,"bridge_authority",canon(bridge["authority"]))
    for k in ("freeze","stats","judgments","pins"):self.store(eh,"quality:"+k,canon(quality_inputs[k]))
    self.store(eh,"normalized_journal",quality_inputs["journal_bytes"])
   if proposal_inputs is not None:
    for k in ("original","registry","evidence","review","pins","diagnostics"):self.store(eh,"proposal:"+k,canon(proposal_inputs[k]))
    for k,v in proposal_inputs["receipts"].items():self.store(eh,"intervention:"+k,v)
   if quality_inputs is not None:
    for kind,raw in [("judgment:"+k,v) for k,v in bridge["adjudications"].items()]+[("qualification:"+k,v) for k,v in bridge["qualifications"].items()]:self.store(eh,kind,raw)
   self.db.execute("COMMIT");return dict(reserved_durably=True,event_sha256=dig(event),state=result,quality_accepted=False)
  except BaseException:self.db.execute("ROLLBACK");raise
 def close(self):self.db.close()
def selftest():
 h="a"*64
 with tempfile.TemporaryDirectory() as d:
  p=P(d).resolve()/"registry.sqlite";a=dict(registry_path=str(p),scope="R27_NATIVE_CALIBRATION_SINGLE_BUDGET",task_sha256=h)
  x=Authority(p,a);e=dict(type="start",wave="main/teacher",retry=False,reserved=198,driver_sha256=h,plan_sha256=h,input_sha256=h,model_sha256=h,attempt_sha256=h)
  r=dict(event_sha256=dig(e),task_sha256=h,independent=True,verdict="ACCEPT_EXACT_EVENT",driver_sha256=h,plan_sha256=h,input_sha256=h,model_sha256=h,attempt_sha256=h)
  bad=dict(e,driver_sha256="not-a-hash");br=dict(r,event_sha256=dig(bad),driver_sha256="not-a-hash")
  try:x.append(bad,br,dig(br),None)
  except ValueError:pass
  else:raise AssertionError("invalid digest")
  assert x.append(e,r,dig(r),None)["state"]["reserved_requests"]==198
  malformed=canon(dict(status="NATIVE_WAVE_RECORDS_REPLAYED_NOT_QUALITY",requests=198,records=[],journal_sha256=h,plan_sha256=h,reservation_sha256=dig(e)))
  f=dict(type="finish",wave=e["wave"],status="PASS",requests=198,receipt_sha256=h,attempt_sha256=h,replay_sha256=sha(malformed))
  fr=dict(event_sha256=dig(f),task_sha256=h,independent=True,verdict="ACCEPT_EXACT_EVENT",attempt_sha256=h,journal_sha256=h,actual_requests=198,replay_sha256=sha(malformed))
  try:x.append(f,fr,dig(fr),dig(e),replay_bytes=malformed)
  except ValueError:pass
  else:raise AssertionError("empty replay accepted")
  x.close()
  x=Authority(p,a)
  for prev in (None,dig(e)):
   try:x.append(e,r,dig(r),prev)
   except ValueError:pass
   else:raise AssertionError("duplicate/replay")
  try:Authority(p,dict(a,task_sha256="b"*64))
  except ValueError:pass
  else:raise AssertionError("different task")
  x.close()
 print("PASS persistent budget reserve-before-wave, restart/replay and alternate task rejection; external authority and actual native driver NOT_RUN")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
