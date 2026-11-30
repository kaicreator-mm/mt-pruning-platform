"""Run only in a separate custodian-controlled environment. No optimizer execution."""
import argparse,hashlib,json,os,pathlib,secrets,stat,sys
import selector as s
P=pathlib.Path
EXPECTED_MANIFEST="e516cc92a805eb3273c9376741ba5b4f24229d03d7189f0275d2829de848b901"
CODES={"zh":"zho_Hans","en":"eng_Latn","my":"mya_Mymr"}
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p,h):
 b=p.read_bytes();s.need(sha(b)==h,"input digest "+str(p));return b
def write(p,x):
 with p.open("xb") as f:
  f.write(s.canon(x)+b"\n");f.flush();os.fsync(f.fileno())
 os.chmod(p,0o600)
def prepare(args):
 os.umask(0o077)
 s.need(os.getuid()!=0,"dedicated non-root custodian account required")
 root=args.private.resolve();s.need(root.is_dir() and root.stat().st_uid==os.getuid() and stat.S_IMODE(root.stat().st_mode)==0o700,"private directory ownership/mode")
 s.need(not (root/"nonce.json").exists() and not (root/"confirmation.json").exists(),"no reroll")
 manifest=json.loads(read(args.manifest,EXPECTED_MANIFEST));ledger=json.loads(read(args.ledger,args.ledger_sha))
 s.need(ledger["source_manifest_sha256"]==EXPECTED_MANIFEST,"ledger source")
 s.need(ledger["custodian_uid"]==os.getuid() and ledger["independent_review_receipt_sha256"]==args.ledger_review_sha and len(args.ledger_review_sha)==64,"ledger review binding")
 known={(s.RELEASE,"dev" if k=="calibration" else "devtest",i) for lang in manifest["indices"].values() for k,indices in lang.items() for i in indices}
 s.need(known<={tuple(v) for v in ledger["used_groups"]},"historical original manifest coverage")
 rows={}
 for split,n in (("dev",997),("devtest",1012)):
  ts={}
  for lang,code in CODES.items():
   path=args.dataset/split/(code+"."+split);raw=read(path,manifest["files"][split+"/"+code]);ts[lang]=raw.decode("utf-8").splitlines()
   s.need(len(ts[lang])==n,"aligned inventory")
  rows[split]=[dict(split=split,line=i,texts={l:ts[l][i] for l in CODES}) for i in range(n)]
 nonce=secrets.token_hex(32)
 write(root/"nonce.json",dict(nonce=nonce,commitment=s.digest(nonce)))
 # A failed selection leaves nonce in place. No retry with a different seed.
 a,b,receipt=s.select(rows["dev"],rows["devtest"],ledger,custodian_nonce=nonce)
 receipt.update(status="CUSTODIAN_PREPARED_REQUIRES_INDEPENDENT_ATTESTATION",source_manifest_sha256=EXPECTED_MANIFEST,selector_sha256=sha(P(s.__file__).read_bytes()),custodian_sha256=sha(P(__file__).read_bytes()),python=sys.version,custodian_uid=os.getuid(),ledger_review_sha256=args.ledger_review_sha)
 write(root/"confirmation.json",b);write(root/"main.json",a);write(root/"receipt.json",receipt)
 print(json.dumps({"status":receipt["status"],"main_count":len(a),"confirmation_count":len(b),"receipt_sha256":sha((root/"receipt.json").read_bytes()),"nonce_commitment":receipt["nonce_commitment"]}))
if __name__=="__main__":
 q=argparse.ArgumentParser();q.add_argument("--private",type=P,required=True);q.add_argument("--manifest",type=P,required=True);q.add_argument("--dataset",type=P,required=True);q.add_argument("--ledger",type=P,required=True);q.add_argument("--ledger-sha",required=True);q.add_argument("--ledger-review-sha",required=True);prepare(q.parse_args())
