"""Pure production-custody boundary validation, no corpus/secret access or selection."""
import hashlib,json,re,sys
HEX=re.compile(r"[0-9a-f]{64}\Z")
MANIFEST="e516cc92a805eb3273c9376741ba5b4f24229d03d7189f0275d2829de848b901"
RELEASE="FLORES-200-Meta-2022-07-14"
def need(v,m):
 if not v:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def validate(ledger,review,registry,anchor,dev_ids,protected_ids):
 """All anchors supplied by independent authenticated authority; pure validation cannot authenticate it."""
 need(sha(canon(ledger))==anchor["ledger_sha256"] and sha(canon(review))==anchor["review_sha256"] and sha(canon(registry))==anchor["registry_sha256"],"receipt anchor")
 need(ledger["source_manifest_sha256"]==MANIFEST and ledger["release"]==RELEASE and ledger["coverage_complete"] is True,"ledger source")
 need(review["verdict"]=="ACCEPT_COMPLETE_HISTORICAL_EXPOSURE_LEDGER" and review["ledger_sha256"]==anchor["ledger_sha256"] and review["independent"] is True,"review scope")
 need(registry["state"]=="PRECOMMITTED_NOT_DRAWN" and registry["task_id"]==anchor["task_id"] and registry["ledger_sha256"]==anchor["ledger_sha256"] and registry["draw_count"]==0 and HEX.fullmatch(registry["nonce_commitment"]),"single draw registry")
 need(registry["custodian_uid"]==ledger["custodian_uid"] and type(ledger["custodian_uid"]) is int and ledger["custodian_uid"]>0,"custodian")
 need(list(dev_ids)==list(range(997)) and list(protected_ids)==list(range(1012)),"complete inventory")
 sources=ledger["sources"];need(bool(sources) and len({s["id"] for s in sources})==len(sources),"source inventory")
 need(set(s["id"] for s in sources)==set(review["required_source_ids"]),"reviewed source completeness")
 for s in sources:need(HEX.fullmatch(s["sha256"]) and s["reconciled"] is True,"source digest/reconciliation")
 groups=ledger["used_groups"];ids={tuple(g) for g in groups};need(len(ids)==len(groups),"duplicate historical group")
 need(all(len(g)==3 and g[0]==RELEASE and g[1] in ("dev","devtest") and type(g[2]) is int and 0<=g[2]<(997 if g[1]=="dev" else 1012) for g in groups),"historical group identity")
 need(sum(g[1]=="dev" for g in ids)>=69,"known lower bound")
 return dict(status="CUSTODY_FIELDS_VERIFIED_NOT_AUTHENTICATED",task_id=registry["task_id"],nonce_commitment=registry["nonce_commitment"],ledger_sha256=anchor["ledger_sha256"],limits="Actual external one-shot atomic transition, source evidence and access boundary remain required before selection.")
def selftest():
 l=dict(source_manifest_sha256=MANIFEST,release=RELEASE,coverage_complete=True,custodian_uid=123,sources=[dict(id="synthetic",sha256="a"*64,reconciled=True)],used_groups=[[RELEASE,"dev",i] for i in range(69)])
 r=dict(verdict="ACCEPT_COMPLETE_HISTORICAL_EXPOSURE_LEDGER",ledger_sha256=sha(canon(l)),independent=True,required_source_ids=["synthetic"])
 g=dict(state="PRECOMMITTED_NOT_DRAWN",task_id="synthetic",ledger_sha256=sha(canon(l)),draw_count=0,nonce_commitment="b"*64,custodian_uid=123)
 a=dict(task_id="synthetic",ledger_sha256=sha(canon(l)),review_sha256=sha(canon(r)),registry_sha256=sha(canon(g)))
 assert validate(l,r,g,a,range(997),range(1012))["status"].startswith("CUSTODY_FIELDS")
 for ll,rr,gg,dd,pp in ((l,r,g,range(996),range(1012)),(l,r,g,range(997),[]),(l,r,dict(g,draw_count=1),range(997),range(1012)),(l,dict(r,required_source_ids=["synthetic","missing"]),g,range(997),range(1012))):
  aa=dict(a,ledger_sha256=sha(canon(ll)),review_sha256=sha(canon(rr)),registry_sha256=sha(canon(gg)))
  try:validate(ll,rr,gg,aa,dd,pp)
  except ValueError:pass
  else:raise AssertionError("bad custody accepted")
 print("PASS synthetic custody inventory and registry binding +4 negatives; no actual ledger, nonce, data or access attestation")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
