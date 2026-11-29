"""Durable budget reservation bound to externally reviewed events, synthetic tests."""
import hashlib,json,sqlite3,pathlib,importlib.util,tempfile,sys,re
P=pathlib.Path
s=importlib.util.spec_from_file_location("budget",P(__file__).with_name("request-budget.py"));b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
def need(v,m):
 if not v:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def dig(x):return hashlib.sha256(canon(x)).hexdigest()
def hex64(x):return isinstance(x,str) and re.fullmatch(r"[0-9a-f]{64}",x) is not None
class Authority:
 def __init__(self,path,anchor):
  need(path==path.resolve() and str(path)==anchor["registry_path"] and anchor["scope"]=="R27_NATIVE_CALIBRATION_SINGLE_BUDGET","canonical registry")
  self.scope=anchor["scope"];self.task=anchor["task_sha256"];need(hex64(self.task),"task digest");self.db=sqlite3.connect(path,isolation_level=None,timeout=5)
  self.db.execute("PRAGMA synchronous=FULL")
  self.db.execute("CREATE TABLE IF NOT EXISTS budgets(scope TEXT PRIMARY KEY, task TEXT NOT NULL)")
  self.db.execute("CREATE TABLE IF NOT EXISTS events(scope TEXT, seq INTEGER, digest TEXT UNIQUE, payload TEXT, PRIMARY KEY(scope,seq))")
  self.db.execute("INSERT OR IGNORE INTO budgets VALUES(?,?)",(self.scope,self.task))
  need(self.db.execute("SELECT task FROM budgets WHERE scope=?",(self.scope,)).fetchone()[0]==self.task,"different task reuse")
 def append(self,event,review,expected_review_sha,expected_previous,*,replay_bytes=None,evidence_bytes=None,mechanism_bytes=None):
  need(dig(review)==expected_review_sha and review["event_sha256"]==dig(event) and review["task_sha256"]==self.task and review["independent"] is True and review["verdict"]=="ACCEPT_EXACT_EVENT","reviewed event")
  if event["type"] in ("freeze_masks","freeze_winner"):
   field="evidence_sha256" if event["type"]=="freeze_masks" else "ranking_sha256"
   for k in (field,"review_sha256"):need(hex64(event[k]) and review[k]==event[k],"frozen evidence identity")
   need(evidence_bytes is not None and hashlib.sha256(evidence_bytes).hexdigest()==event[field],"actual frozen evidence bytes")
   evidence=json.loads(evidence_bytes)
   if event["type"]=="freeze_masks":need(evidence["masks"]==event["masks"],"frozen masks evidence")
   else:need(evidence["freeze_candidate"]==event["winner"] and evidence["quality_pass"] is True and hex64(evidence["quality_receipt_sha256"]),"frozen ranking/winner")
  if event["type"]=="start":
   need(all(hex64(event[k]) and review[k]==event[k] for k in ("driver_sha256","plan_sha256","input_sha256","model_sha256","attempt_sha256")),"exact wave")
   if event["wave"].split("/",1)[1]!="teacher":
    need(review.get("mechanism_verdict")=="ACCEPT_SCOPED_REAL_MASK_EQUIVALENCE" and hex64(review.get("mechanism_receipt_sha256")) and mechanism_bytes is not None and hashlib.sha256(mechanism_bytes).hexdigest()==review["mechanism_receipt_sha256"]==event["mechanism_receipt_sha256"],"candidate mechanism")
    mech=json.loads(mechanism_bytes);need(mech["verdict"]=="ACCEPT_SCOPED_REAL_MASK_EQUIVALENCE" and mech["model_sha256"]==event["model_sha256"] and mech["independent"] is True,"exact model mechanism receipt")
  if event["type"]=="finish":
   need(replay_bytes is not None and hashlib.sha256(replay_bytes).hexdigest()==event["replay_sha256"]==review["replay_sha256"],"actual replay receipt")
   replay=json.loads(replay_bytes);need(replay["status"]=="NATIVE_WAVE_RECORDS_REPLAYED_NOT_QUALITY" and replay["journal_sha256"]==event["receipt_sha256"] and replay["requests"]==event["requests"] and hex64(replay["plan_sha256"]),"replay result")
   need(hex64(event["receipt_sha256"]) and hex64(event["attempt_sha256"]) and review["attempt_sha256"]==event["attempt_sha256"] and review["journal_sha256"]==event["receipt_sha256"] and review["actual_requests"]==event["requests"],"journal receipt")
  self.db.execute("BEGIN IMMEDIATE")
  try:
   rows=self.db.execute("SELECT seq,digest,payload FROM events WHERE scope=? ORDER BY seq",(self.scope,)).fetchall()
   need(all(seq==i and dig(json.loads(raw))==h for i,(seq,h,raw) in enumerate(rows)),"registry integrity")
   need((rows[-1][1] if rows else None)==expected_previous,"stale event")
   events=[json.loads(raw) for _,_,raw in rows]
   if event["type"]=="finish":
    starts=[e for e in events if e["type"]=="start"];need(starts and starts[-1]["attempt_sha256"]==event["attempt_sha256"] and replay["reservation_sha256"]==dig(starts[-1]),"exact attempt finish")
   if event["type"]=="start":
    need(not any(e["type"]=="start" and e["attempt_sha256"]==event["attempt_sha256"] for e in events),"attempt replay")
    if event["wave"].startswith("confirm/"):
     main="main/"+event["wave"].split("/",1)[1];prior=[e for e in events if e["type"]=="start" and e["wave"]==main]
     need(prior and prior[-1]["model_sha256"]==event["model_sha256"],"frozen confirmation model")
   result=b.verify(events+[event])
   self.db.execute("INSERT INTO events VALUES(?,?,?,?)",(self.scope,len(rows),dig(event),canon(event).decode()))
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
  assert x.append(e,r,dig(r),None)["state"]["reserved_requests"]==198;x.close()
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
