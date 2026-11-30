"""Independent-custodian integration, production CLI intentionally disabled.
No real corpus is read by this module's selftest. Authority deployment is separate."""
import pathlib,hashlib,json,sqlite3,os,stat,sys,importlib.util,tempfile,copy,re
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
def selector_module():
 p=P(__file__).resolve().parents[1]/"r27-remediation-v1/selector.py"
 if not p.is_file():p=P(__file__).with_name("pinned-selector.py")
 need(sha(p.read_bytes())=="42598706307325281249d1398d84b294ecacdf77b60d527bd2d373811f4f30df","exact selector")
 return mod("selector",p)
def validate_selection(a,b,receipt,dev,protected,ledger,nonce,selector):
 need(len(a)==32 and len(b)==16,"selection sizes")
 pool={selector.key(r):r for r in dev};universe={selector.key(r):r for r in dev+protected}
 used={tuple(k) for k in ledger["used_groups"]}
 seen=set().union(*(selector.hashes(r) for r in protected+[universe[k] for k in used]))
 ids=set()
 for r in a+b:
  k=selector.key(r);need(k in pool and r==pool[k] and k not in used and k not in ids,"eligible unique selected row")
  h=selector.hashes(r);need(not h&seen,"normalized duplicate");seen|=h;ids.add(k)
 need(receipt["ledger_sha256"]==dig(ledger) and receipt["nonce_commitment"]==dig(nonce),"receipt ledger/nonce")
 need([tuple(k) for k in receipt["main_ids"]]==[selector.key(r) for r in a] and receipt["main_group_hashes"]==[dig(r) for r in a],"main commitment")
 need(receipt["confirmation_commitment"]==dig([nonce,b]) and receipt["protected_inventory_commitment"]==dig(protected),"private commitments")
def draw_core(dbpath,private,anchor,ledger,dev,protected,nonce,manifest_bytes,catalog_bytes,review,pins,*,scope=SCOPE,synthetic=False):
 # This core is only called by an independent authority after authenticating pins.
 # Scope is unique across tasks within canonical database. No reroll after crash.
 need(scope==SCOPE,"fixed scope")
 mp=sha(manifest_bytes) if synthetic else MANIFEST;cp=sha(catalog_bytes) if synthetic else CATALOG
 reconcile(manifest_bytes,catalog_bytes,ledger,review,pins,manifest_pin=mp,catalog_pin=cp)
 need(anchor["review_sha256"]==pins["review"] and anchor["ledger_sha256"]==pins["ledger"],"reconciled authority")
 selector=selector_module()
 need(anchor["scope"]==scope and anchor["db_path"]==str(dbpath) and dbpath==dbpath.resolve(),"canonical registry")
 need(anchor["private"]==str(private) and private==private.resolve() and private.is_dir() and private.stat().st_uid==os.getuid() and stat.S_IMODE(private.stat().st_mode)==0o700,"private store")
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
   validate_selection(a,b,receipt,dev,protected,ledger,nonce,selector)
   seal=dict(scope=scope,task=anchor["task"],ledger_sha256=anchor["ledger_sha256"],nonce_commitment=anchor["nonce_commitment"],selection=receipt,main_file_sha256=sha(canon(a)+b"\n"),confirmation_file_sha256=sha(canon(b)+b"\n"))
   for name,x in (("confirmation.json",b),("main.json",a),("seal.json",seal)):
    fd=os.open(private/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:f.write(canon(x)+b"\n");f.flush();os.fsync(f.fileno())
   fd=os.open(private,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
   need(db.execute("UPDATE draws_v2 SET state='SEALED',seal=? WHERE scope=? AND state='DRAW_RESERVED'",(dig(seal),scope)).rowcount==1,"terminal seal")
   return dict(status="SEALED_PRIVATE_REVIEW_REQUIRED",seal_sha256=dig(seal),main_count=32,confirmation_count=16)
  except BaseException:
   db.execute("UPDATE draws_v2 SET state='FAILED' WHERE scope=? AND state='DRAW_RESERVED'",(scope,));raise
 finally:db.close()
def export_main(dbpath,private,anchor,review,review_pin):
 need(str(dbpath)==anchor["db_path"] and str(private)==anchor["private"] and dbpath==dbpath.resolve() and private==private.resolve(),"canonical export")
 need(dig(review)==review_pin and review["verdict"]=="ACCEPT_PRIVATE_CUSTODY_SEAL" and review["independent"] is True,"export review")
 seal=json.loads((private/"seal.json").read_bytes())
 db=sqlite3.connect(f"file:{dbpath}?mode=ro",uri=True)
 try:row=db.execute("SELECT task,ledger,commitment,state,seal FROM draws_v2 WHERE scope=?",(SCOPE,)).fetchone()
 finally:db.close()
 need(row==(anchor["task"],anchor["ledger_sha256"],anchor["nonce_commitment"],"SEALED",dig(seal)) and review["seal_sha256"]==dig(seal),"terminal registry/receipt")
 main=(private/"main.json").read_bytes();need(sha(main)==seal["main_file_sha256"] and sha((private/"confirmation.json").read_bytes())==seal["confirmation_file_sha256"],"sealed file identity")
 return main
def selftest():
 # Independent synthetic IDs, deliberately not real manifest or protected text.
 manifest=canon(dict(indices={"zh":dict(calibration=list(range(69)),validation=[0],test=[1])}));cat=canon(dict(synthetic=True));mp=sha(manifest);cp=sha(cat)
 groups=sorted(original_ids(json.loads(manifest)));ex=[dict(group=list(g),phase="calibration" if g[1]=="dev" else "validation",state="complete",direction="aligned") for g in groups]
 l=dict(status="RECONCILED_BY_INDEPENDENT_CUSTODIAN",normalization="NFKC-whitespace-casefold-v1",coverage_complete=True,source_manifest_sha256=mp,catalog_sha256=cp,release=RELEASE,used_groups=[list(g) for g in groups],sources={"original_manifest":dict(sha256=mp,complete=True,exposures=ex)})
 def check(ll):
  r=dict(verdict="ACCEPT_COMPLETE_HISTORICAL_EXPOSURE_LEDGER",independent=True,ledger_sha256=dig(ll),catalog_sha256=cp,required_sources={"original_manifest":mp})
  return reconcile(manifest,cat,ll,r,dict(ledger=dig(ll),review=dig(r)),manifest_pin=mp,catalog_pin=cp)
 assert check(l)==set(groups)
 bad=copy.deepcopy(l);bad["used_groups"]=[[RELEASE,"dev",i] for i in range(928,997)]
 try:check(bad)
 except ValueError:pass
 else:raise AssertionError("count-only ledger accepted")
 r=dict(verdict="ACCEPT_COMPLETE_HISTORICAL_EXPOSURE_LEDGER",independent=True,ledger_sha256=dig(l),catalog_sha256=cp,required_sources={"original_manifest":mp});pins=dict(ledger=dig(l),review=dig(r))
 def rows(n,split):return [dict(line=i,split=split,texts={k:f"{split} {k} synthetic {i}" for k in ("zh","en","my")}) for i in range(n)]
 dev=rows(997,"dev");prot=rows(1012,"devtest");nonce="b"*64
 with tempfile.TemporaryDirectory() as d:
  p=P(d).resolve();priv=p/"private";priv.mkdir(mode=0o700);db=p/"canonical.sqlite"
  a=dict(scope=SCOPE,db_path=str(db),private=str(priv),nonce_commitment=dig(nonce),ledger_sha256=dig(l),review_sha256=dig(r),task="task")
  def draw(path,anchor,nn):return draw_core(path,priv,anchor,l,dev,prot,nn,manifest,cat,r,pins,synthetic=True)
  for path,nn in ((p/"alternate.sqlite",nonce),(db,"a"*64)):
   try:draw(path,a,nn)
   except ValueError:pass
   else:raise AssertionError("alternate registry/nonce")
  result=draw(db,a,nonce);assert result["status"].startswith("SEALED")
  rr=dict(verdict="ACCEPT_PRIVATE_CUSTODY_SEAL",independent=True,seal_sha256=result["seal_sha256"])
  main=export_main(db,priv,a,rr,dig(rr));assert len(json.loads(main))==32
  try:draw(db,dict(a,task="different"),nonce)
  except sqlite3.IntegrityError:pass
  else:raise AssertionError("alternate task redraw")
  sel=selector_module();x,y,rec=sel.select(dev,prot,l,custodian_nonce=nonce)
  try:validate_selection([dev[0]]*32,[dev[0]]*16,rec,dev,prot,l,nonce,sel)
  except ValueError:pass
  else:raise AssertionError("exposed duplicate accepted")
  (priv/"main.json").write_bytes(b"tamper")
  try:export_main(db,priv,a,rr,dig(rr))
  except ValueError:pass
  else:raise AssertionError("tampered export")
 print("PASS exact original membership/source mapping and canonical single-draw seal; actual pinned selector on 997/1012 artificial rows, duplicate and export negatives; real authority/corpus NOT_RUN")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
