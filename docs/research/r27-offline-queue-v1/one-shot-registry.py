"""Custodian authority registry primitives. Synthetic only, no protected data."""
import sqlite3,pathlib,re,tempfile,threading,sys
P=pathlib.Path;HEX=re.compile(r"[0-9a-f]{64}\Z")
def need(v,m):
 if not v:raise ValueError(m)
def connect(p):
 db=sqlite3.connect(p,timeout=5,isolation_level=None)
 db.execute("PRAGMA synchronous=FULL")
 db.execute("CREATE TABLE IF NOT EXISTS draws(task TEXT PRIMARY KEY, ledger TEXT NOT NULL, commitment TEXT NOT NULL, uid INTEGER NOT NULL, state TEXT NOT NULL, sealed TEXT)")
 return db
def register(db,task,ledger,commitment,uid):
 need(isinstance(task,str) and bool(task) and HEX.fullmatch(ledger) and HEX.fullmatch(commitment) and type(uid) is int and uid>0,"identity")
 # Task registration is globally unique in THIS authority database.
 db.execute("INSERT INTO draws VALUES(?,?,?,?,?,NULL)",(task,ledger,commitment,uid,"PRECOMMITTED_NOT_DRAWN"))
def transition(db,task,ledger,commitment,uid,old,new,sealed=None):
 need((old,new) in {("PRECOMMITTED_NOT_DRAWN","DRAW_RESERVED"),("DRAW_RESERVED","SEALED"),("DRAW_RESERVED","FAILED")},"transition")
 need((new=="SEALED" and isinstance(sealed,str) and HEX.fullmatch(sealed)) or (new!="SEALED" and sealed is None),"seal identity")
 db.execute("BEGIN IMMEDIATE")
 try:
  cur=db.execute("UPDATE draws SET state=?, sealed=? WHERE task=? AND ledger=? AND commitment=? AND uid=? AND state=?",(new,sealed,task,ledger,commitment,uid,old))
  need(cur.rowcount==1,"stale or mismatched draw");db.execute("COMMIT")
 except BaseException:db.execute("ROLLBACK");raise
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=P(d)/"authority.sqlite";a=connect(p);key=("task-1","a"*64,"b"*64,1001);register(a,*key)
  outcomes=[];bar=threading.Barrier(2)
  def reserve():
   db=connect(p);bar.wait()
   try:transition(db,*key,"PRECOMMITTED_NOT_DRAWN","DRAW_RESERVED");outcomes.append(True)
   except ValueError:outcomes.append(False)
   finally:db.close()
  ts=[threading.Thread(target=reserve) for _ in range(2)]
  for t in ts:t.start()
  for t in ts:t.join()
  assert sorted(outcomes)==[False,True]
  transition(a,*key,"DRAW_RESERVED","SEALED","c"*64)
  for fn in (lambda:register(a,*key),lambda:transition(a,*key,"PRECOMMITTED_NOT_DRAWN","DRAW_RESERVED"),lambda:transition(a,*key,"DRAW_RESERVED","FAILED")):
   try:fn()
   except (ValueError,sqlite3.IntegrityError):pass
   else:raise AssertionError("redraw accepted")
  key2=("task-2","a"*64,"d"*64,1001);register(a,*key2);transition(a,*key2,"PRECOMMITTED_NOT_DRAWN","DRAW_RESERVED")
  a.close();a=connect(p)
  try:transition(a,*key2,"PRECOMMITTED_NOT_DRAWN","DRAW_RESERVED")
  except ValueError:pass
  else:raise AssertionError("crash redraw")
  transition(a,*key2,"DRAW_RESERVED","FAILED");a.close()
 print("PASS synthetic atomic single-draw contention, crash reservation, terminal seal; external authority/ACL deployment NOT_RUN")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
