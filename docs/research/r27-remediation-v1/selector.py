"""Custodian-only selector. Synthetic selftest is default; no production access in R27 preparation."""
import hashlib,json,unicodedata,collections
LANG=("zh","en","my")
SEED="MT-PRUNING-R27-20261129-v1"
RELEASE="FLORES-200-Meta-2022-07-14"
NORM="NFKC-whitespace-casefold-v1"
def need(x,m):
 if not x:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def digest(x):return hashlib.sha256(canon(x)).hexdigest()
def form(s):
 need(isinstance(s,str) and s.strip(),"empty text")
 return " ".join(unicodedata.normalize("NFKC",s).split()).casefold()
def hashes(row):return {digest(form(row["texts"][l])) for l in LANG}
def key(row):return (RELEASE,row["split"],row["line"])
def stratum(row):
 s=row["texts"]; numeric=any(c.isdecimal() for v in s.values() for c in v)
 # Fixed Unicode code-point length bins for normalized Burmese reference.
 n=len(form(s["my"]));return (int(numeric),0 if n<80 else 1 if n<160 else 2 if n<320 else 3)
def select(dev,protected,ledger,*,custodian_nonce,main=32,confirm=16):
 # Inputs contain all 997 dev and all 1012 devtest rows in real use.
 # ledger contains custodian-reconciled prior group IDs, never inferred from missing records.
 need(isinstance(custodian_nonce,str) and len(custodian_nonce)==64 and all(c in "0123456789abcdef" for c in custodian_nonce),"custodian secret nonce")
 need(ledger["status"]=="RECONCILED_BY_INDEPENDENT_CUSTODIAN","ledger not reconciled")
 need(ledger["release"]==RELEASE and ledger["normalization"]==NORM,"ledger namespace")
 need(ledger["coverage_complete"] is True and len(ledger["source_manifest_sha256"])==64,"ledger evidence")
 for data,split in ((dev,"dev"),(protected,"devtest")):
  need(all(r["split"]==split and type(r["line"]) is int and r["line"]>=0 and set(r["texts"])==set(LANG) for r in data),"row schema")
  need(len({key(r) for r in data})==len(data),"duplicate row ID")
 universe={key(r):r for r in dev+protected}
 used={tuple(k) for k in ledger["used_groups"]};need(used<=set(universe),"unknown historical group")
 forbidden=set().union(*(hashes(r) for r in protected+[universe[k] for k in used]))
 pool=collections.defaultdict(list)
 for r in dev:
  if key(r) not in used and not(hashes(r)&forbidden):
   pool[stratum(r)].append(r)
 for k in pool:pool[k].sort(key=lambda r:(digest([SEED,custodian_nonce,k,key(r)]),r["line"]))
 # Round robin across 8 fixed strata. Empty strata are skipped, never duplicate or weaken exclusions.
 selected=[];seen=set(forbidden);order=[(a,b) for a in range(2) for b in range(4)]
 while len(selected)<main+confirm:
  before=len(selected)
  for k in order:
   while pool[k] and hashes(pool[k][0])&seen:pool[k].pop(0)
   if pool[k]:
    r=pool[k].pop(0);selected.append(r);seen|=hashes(r)
    if len(selected)==main+confirm:break
  need(len(selected)>before,"insufficient disjoint eligible groups")
 # Interleave assignment deterministically, 2 main then 1 confirmation for default 32+16.
 # Public IDs exclude confirmation. Custodian must store private confirmation separately.
 a=[];b=[]
 for i,r in enumerate(selected):
  if len(b)<confirm and (i%3==2 or len(a)==main):b.append(r)
  else:a.append(r)
 need(len(a)==main and len(b)==confirm,"assignment")
 return a,b,dict(status="SELECTION_PREPARED_CUSTODIAN_ATTESTATION_REQUIRED",release=RELEASE,normalization=NORM,unicode_version=unicodedata.unidata_version,seed=SEED,nonce_commitment=digest(custodian_nonce),ledger_sha256=digest(ledger),main_ids=[key(r) for r in a],main_group_hashes=[digest(r) for r in a],confirmation_count=len(b),confirmation_commitment=digest([custodian_nonce,b]),protected_inventory_commitment=digest(protected),main_count=len(a),strata_counts=dict(collections.Counter(str(stratum(r)) for r in a)))
def selftest():
 def r(i,split="dev",suffix=None):
  s=str(i) if suffix is None else suffix
  return dict(split=split,line=i,texts={l:l+" text "+s for l in LANG})
 dev=[r(i) for i in range(100)];prot=[r(0,"devtest","5")];ledger=dict(status="RECONCILED_BY_INDEPENDENT_CUSTODIAN",release=RELEASE,normalization=NORM,coverage_complete=True,source_manifest_sha256="a"*64,used_groups=[list(key(dev[0]))])
 a,b,p=select(dev,prot,ledger,custodian_nonce="b"*64);assert len(a)==32 and len(b)==16 and not({0,5}&{x["line"] for x in a+b});assert select(dev[::-1],prot,ledger,custodian_nonce="b"*64)[2]==p
 assert len({key(r) for r in a+b})==48
 for f in (lambda:select(dev,prot,dict(ledger,coverage_complete=False),custodian_nonce="b"*64),lambda:select(dev,prot,dict(ledger,used_groups=[[RELEASE,"dev",999]]),custodian_nonce="b"*64),lambda:select(dev[:3],prot,ledger,custodian_nonce="b"*64),lambda:select(dev+[dev[0]],prot,ledger,custodian_nonce="b"*64)):
  try:f()
  except ValueError:pass
  else:raise AssertionError("negative accepted")
 assert form(" Ａ  B ")=="a b"
 print("PASS_SYNTHETIC_SELECTOR_ONLY; real ledger/custodian isolation NOT_RUN")
if __name__=="__main__":selftest()
