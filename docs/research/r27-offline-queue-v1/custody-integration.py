"""Independent-custodian integration, production CLI intentionally disabled.
No real corpus is read by this module's selftest. Authority deployment is separate."""
import pathlib,hashlib,json,sqlite3,os,stat,sys,importlib.util,tempfile,copy
P=pathlib.Path
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def dig(x):return sha(canon(x))
MANIFEST="e516cc92a805eb3273c9376741ba5b4f24229d03d7189f0275d2829de848b901"
CATALOG="bf8a863b6de95d00950b9cd1e90e93f184b2b2b603ba47860119826df7d2f830"
RELEASE="FLORES-200-Meta-2022-07-14"
SCOPE="R27_DEV_MAIN32_CONFIRM16_SINGLE_DRAW"
def original_ids(manifest):
 # Exact original manifest schema must be verified by actual custodian;
 # no count-only substitute, unknown schema blocks.
 out=set()
 need(bool(manifest["indices"]),"original indices")
 for lang,d in manifest["indices"].items():
  for phase,indices in d.items():
   need(phase in ("calibration","validation","test") and isinstance(indices,list),"original phase")
   split="dev" if phase=="calibration" else "devtest"
   need(all(type(i) is int and 0<=i<(997 if split=="dev" else 1012) for i in indices),"original line")
   out|={(RELEASE,split,i) for i in indices}
 need(sum(k[1]=="dev" for k in out)>=69,"original coverage")
 return out
def reconcile(manifest_bytes,catalog_bytes,ledger,review,pins,*,manifest_pin=MANIFEST,catalog_pin=CATALOG):
 need(sha(manifest_bytes)==manifest_pin and sha(catalog_bytes)==catalog_pin,"pinned sources")
 need(dig(ledger)==pins["ledger"] and dig(review)==pins["review"],"external receipt")
 need(ledger["source_manifest_sha256"]==manifest_pin and ledger["catalog_sha256"]==catalog_pin and ledger["release"]==RELEASE,"ledger identity")
 need(review["verdict"]=="ACCEPT_COMPLETE_HISTORICAL_EXPOSURE_LEDGER" and review["independent"] is True and review["ledger_sha256"]==pins["ledger"] and review["catalog_sha256"]==catalog_pin,"review scope")
 expected=original_ids(json.loads(manifest_bytes));groups={tuple(x) for x in ledger["used_groups"]}
 need(len(groups)==len(ledger["used_groups"]) and expected<=groups,"exact original membership")
 sources=ledger["sources"];need(set(sources)==set(review["required_sources"]) and "original_manifest" in sources,"source inventory")
 union=set()
 for k,v in sources.items():
  need(v["sha256"]==review["required_sources"][k] and v["complete"] is True and len(v["sha256"])==64,"source hash/completeness")
  rows=v["exposures"];need(isinstance(rows,list),"exposure ledger")
  for x in rows:
   g=tuple(x["group"]);need(len(g)==3 and g[0]==RELEASE and g[1] in ("dev","devtest") and type(g[2]) is int and 0<=g[2]<(997 if g[1]=="dev" else 1012),"group identity")
   need(x["phase"] in ("calibration","pilot","validation","test","fit","holdout","fresh","diagnostic") and x["state"] in ("complete","partial","failed") and x["direction"] in ("zh-my","my-zh","zh-en","en-zh","en-my","my-en","aligned"),"exposure classification")
   union.add(g)
  if k=="original_manifest":need(v["sha256"]==manifest_pin and expected<={tuple(x["group"]) for x in rows},"manifest exposure mapping")
 need(union==groups,"source-to-group reconciliation")
 return groups
def draw_core(dbpath,private,anchor,ledger,dev,protected,nonce,selector,*,scope=SCOPE):
 # This core is only called by an independent authority after authenticating pins.
 # Scope is unique across tasks within canonical database. No reroll after crash.
 need(anchor["scope"]==scope and anchor["db_path"]==str(dbpath) and dbpath==dbpath.resolve(),"canonical registry")
 need(anchor["private"]==str(private) and private==private.resolve() and private.is_dir() and stat.S_IMODE(private.stat().st_mode)==0o700,"private store")
 need(dig(nonce)==anchor["nonce_commitment"] and dig(ledger)==anchor["ledger_sha256"],"nonce/ledger commitment")
 need(len(dev)==997 and len(protected)==1012 and [x["line"] for x in dev]==list(range(997)) and [x["line"] for x in protected]==list(range(1012)),"complete aligned inventory")
 db=sqlite3.connect(dbpath,isolation_level=None,timeout=5);db.execute("PRAGMA synchronous=FULL")
 try:
  db.execute("CREATE TABLE IF NOT EXISTS draws_v2(scope TEXT PRIMARY KEY, task TEXT NOT NULL, ledger TEXT NOT NULL, commitment TEXT NOT NULL, state TEXT NOT NULL, seal TEXT)")
  db.execute("BEGIN IMMEDIATE")
  try:
   db.execute("INSERT INTO draws_v2 VALUES(?,?,?,?,?,NULL)",(scope,anchor["task"],anchor["ledger_sha256"],anchor["nonce_commitment"],"DRAW_RESERVED"));db.execute("COMMIT")
  except BaseException:db.execute("ROLLBACK");raise
  try:
   a,b,receipt=selector.select(dev,protected,ledger,custodian_nonce=nonce)
   need(len(a)==32 and len(b)==16 and receipt["nonce_commitment"]==anchor["nonce_commitment"],"selection")
   seal=dict(scope=scope,task=anchor["task"],ledger_sha256=anchor["ledger_sha256"],nonce_commitment=anchor["nonce_commitment"],selection=receipt)
   for name,x in (("confirmation.json",b),("main.json",a),("seal.json",seal)):
    fd=os.open(private/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:f.write(canon(x)+b"\n");f.flush();os.fsync(f.fileno())
   fd=os.open(private,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
   need(db.execute("UPDATE draws_v2 SET state='SEALED',seal=? WHERE scope=? AND state='DRAW_RESERVED'",(dig(seal),scope)).rowcount==1,"terminal seal")
   return dict(status="SEALED_PRIVATE_REVIEW_REQUIRED",seal_sha256=dig(seal),main_count=32,confirmation_count=16)
  except BaseException:
   db.execute("UPDATE draws_v2 SET state='FAILED' WHERE scope=? AND state='DRAW_RESERVED'",(scope,));raise
 finally:db.close()
def selftest():
 # Independent synthetic IDs, deliberately not real manifest or protected text.
 manifest=canon(dict(indices={"zh":dict(calibration=list(range(69)),validation=[0],test=[1])}));cat=canon(dict(synthetic=True));mp=sha(manifest);cp=sha(cat)
 groups=sorted(original_ids(json.loads(manifest)));ex=[dict(group=list(g),phase="calibration" if g[1]=="dev" else "validation",state="complete",direction="aligned") for g in groups]
 l=dict(source_manifest_sha256=mp,catalog_sha256=cp,release=RELEASE,used_groups=[list(g) for g in groups],sources={"original_manifest":dict(sha256=mp,complete=True,exposures=ex)})
 def check(ll):
  r=dict(verdict="ACCEPT_COMPLETE_HISTORICAL_EXPOSURE_LEDGER",independent=True,ledger_sha256=dig(ll),catalog_sha256=cp,required_sources={"original_manifest":mp})
  return reconcile(manifest,cat,ll,r,dict(ledger=dig(ll),review=dig(r)),manifest_pin=mp,catalog_pin=cp)
 assert check(l)==set(groups)
 bad=copy.deepcopy(l);bad["used_groups"]=[[RELEASE,"dev",i] for i in range(928,997)]
 try:check(bad)
 except ValueError:pass
 else:raise AssertionError("count-only ledger accepted")
 class Fake:
  @staticmethod
  def select(a,b,l,custodian_nonce):return a[:32],a[32:48],dict(nonce_commitment=dig(custodian_nonce))
 with tempfile.TemporaryDirectory() as d:
  p=P(d).resolve();priv=p/"private";priv.mkdir(mode=0o700);db=p/"canonical.sqlite"
  a=dict(scope=SCOPE,db_path=str(db),private=str(priv),nonce_commitment=dig("synthetic"),ledger_sha256=dig(l),task="task")
  rows=[dict(line=i) for i in range(997)];prot=[dict(line=i) for i in range(1012)]
  for path,nonce in ((p/"alternate.sqlite","synthetic"),(db,"wrong")):
   try:draw_core(path,priv,a,l,rows,prot,nonce,Fake)
   except ValueError:pass
   else:raise AssertionError("alternate registry/nonce")
  assert draw_core(db,priv,a,l,rows,prot,"synthetic",Fake)["status"].startswith("SEALED")
  try:draw_core(db,priv,dict(a,task="different"),l,rows,prot,"synthetic",Fake)
  except sqlite3.IntegrityError:pass
  else:raise AssertionError("alternate task redraw")
 print("PASS exact original membership/source mapping and canonical single-draw seal; fake selector only, actual authority/corpus NOT_RUN")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
