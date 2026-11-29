"""Prospective request-event validation. No translation, no protected access."""
import re,sys
HEX=re.compile(r"[0-9a-f]{64}\Z")
def need(v,m):
 if not v:raise ValueError(m)
def verify(events):
 # Each start reserves the entire wave budget even if it fails. No refunds.
 done=set();failed=None;retry_used=False;started=None;spent=0;masks=None;winner=None;confirmation=False;terminal=False
 for e in events:
  need(not terminal,"after terminal")
  typ=e["type"]
  if typ=="freeze_masks":
   need(started is None and failed is None and done=={"main/teacher","main/original96"} and masks is None,"mask freeze order")
   masks=e["masks"];need(len(masks)<=2 and len(set(masks))==len(masks) and all(HEX.fullmatch(m) for m in masks),"mask identities")
   need(all(HEX.fullmatch(e[k]) for k in ("evidence_sha256","review_sha256")),"mask receipts")
  elif typ=="freeze_winner":
   need(started is None and failed is None and masks is not None and winner is None and done=={"main/teacher","main/original96"}|{"main/"+m for m in masks},"winner order")
   need(e["winner"] in ["original96"]+masks and e["main_pass"] is True and HEX.fullmatch(e["ranking_sha256"]) and HEX.fullmatch(e["review_sha256"]),"winner qualification")
   winner=e["winner"]
  elif typ=="start":
   need(started is None,"overlap")
   wave=e["wave"];retry=e["retry"];need(type(retry) is bool,"retry flag")
   if failed is not None:
    need(retry and not retry_used and wave==failed and not confirmation and HEX.fullmatch(e["retry_review_sha256"]),"retry gate");retry_used=True
   else:need(not retry and wave not in done,"duplicate")
   if wave.startswith("main/"):
    allowed=["main/teacher","main/original96"]+["main/"+m for m in (masks or [])]
    need(not confirmation and winner is None and wave in allowed,"main scope")
    if wave!="main/teacher":need("main/teacher" in done,"teacher first")
    if wave not in allowed[:2]:need("main/original96" in done and masks is not None,"new masks freeze")
    limit=198
   else:
    need(winner is not None and wave in ("confirm/teacher","confirm/"+winner) and not retry,"confirmation scope")
    if wave!="confirm/teacher":need("confirm/teacher" in done,"confirm teacher first")
    confirmation=True;limit=102
   need(e["reserved"]==limit,"wave reservation");spent+=limit;need(spent<=1194,"global budget");started=wave
  elif typ=="finish":
   need(started is not None and e["wave"]==started and HEX.fullmatch(e["receipt_sha256"]),"wave receipt")
   need(type(e["requests"]) is int and 0<=e["requests"]<=(102 if started.startswith("confirm/") else 198),"actual count")
   need(e["status"] in ("PASS","FAIL"),"status")
   if e["status"]=="PASS":
    need(e["requests"]==(102 if started.startswith("confirm/") else 198),"complete wave");done.add(started);failed=None
   else:
    failed=started
    if confirmation or retry_used:terminal=True
   started=None
  elif typ=="stop":
   need(started is None,"active stop");terminal=True
  else:raise ValueError("unknown event")
 return dict(reserved_requests=spent,completed=sorted(done),retry_used=retry_used,active=started,failed=failed,frozen_masks=masks,winner=winner,terminal=terminal,confirmation_complete=winner is not None and {"confirm/teacher","confirm/"+winner}<=done)
def selftest():
 h="a"*64
 def wave(name,n=198,status="PASS",retry=False):
  return [dict(type="start",wave=name,retry=retry,reserved=n,retry_review_sha256=h),dict(type="finish",wave=name,status=status,requests=n,receipt_sha256=h)]
 base=wave("main/teacher")+wave("main/original96")
 frozen=[dict(type="freeze_masks",masks=["b"*64,"c"*64],evidence_sha256=h,review_sha256=h)]
 allmain=base+frozen+wave("main/"+"b"*64)+wave("main/"+"c"*64)
 confirm=[dict(type="freeze_winner",winner="b"*64,main_pass=True,ranking_sha256=h,review_sha256=h)]+wave("confirm/teacher",102)+wave("confirm/"+"b"*64,102)
 assert verify(allmain+confirm)["reserved_requests"]==996 and verify(allmain+confirm)["confirmation_complete"]
 retried=wave("main/teacher",status="FAIL")+wave("main/teacher",retry=True)+wave("main/original96")+frozen+wave("main/"+"b"*64)+wave("main/"+"c"*64)+confirm
 assert verify(retried)["reserved_requests"]==1194
 for bad in (base+wave("main/"+"b"*64),allmain+confirm+wave("confirm/teacher",102),wave("main/teacher",status="FAIL")+wave("main/original96",retry=True),allmain+[dict(type="freeze_winner",winner="b"*64,main_pass=False,ranking_sha256=h,review_sha256=h)]):
  try:verify(bad)
  except ValueError:pass
  else:raise AssertionError("bad wave accepted")
 print("PASS synthetic exact 996/1194 reservation, freeze and retry constraints +4 negatives; actual requests zero")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
