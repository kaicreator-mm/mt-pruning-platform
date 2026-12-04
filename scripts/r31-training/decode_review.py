"""Decode reviewed blind choices into the existing assembly contract.
HOLD unless a reviewer supplied actual decisions and verbatim supporting spans."""
import argparse,pathlib as P
from prepare_scale import sha,read,rows,index,write,need,digest
from assemble_approved import atomic_files
def decode(package,decisions,manifest_sha,decisions_sha,review_receipt,out):
    mp=package/"review-manifest.json";need(sha(mp)==manifest_sha and sha(decisions)==decisions_sha,"manifest/decision pin")
    m=read(mp);atomic_files(m,package)
    examples={};keys={}
    for name in ("prior-supported","new-zh-my","new-my-zh-reserve"):
        for r in rows(package/(name+".jsonl")):
            need(r["id"] not in examples,"duplicate input");examples[r["id"]]=r
        for r in rows(package/(name+"-key.jsonl")):
            need(r["id"] not in keys,"duplicate key");keys[r["id"]]=r
    need(set(examples)==set(keys),"key coverage")
    d=index(rows(decisions));need(set(d)<=set(examples) and len(d)>0 and review_receipt.strip(),"actual decision rows/receipt")
    rr=[]
    for i,z in sorted(d.items()):
        x=examples[i];need(z["source_sha256"]==x["source_sha256"]==digest(x["source"]),"source pin")
        v=z["verdict"]
        if v in ("HOLD","REJECT"):
            need(isinstance(z.get("reason"),str) and z["reason"].strip(),"hold reason")
            rr.append({"id":i,"source_sha256":x["source_sha256"],"verdict":v,"reason":z["reason"],"review_receipt":review_receipt});continue
        need(v=="ACCEPT" and z.get("semantic_review")=="PASS","explicit reviewer verdict")
        k=z["label"];need(k in x["candidates"] and k in keys[i]["mapping"],"label")
        t=x["candidates"][k];q=keys[i]["mapping"][k]
        need(q["target_sha256"]==digest(t) and z["target_sha256"]==q["target_sha256"],"target pin")
        s,e,n=z["source_evidence"],z["target_evidence"],z["reason"]
        need(isinstance(s,str) and bool(s) and s in x["source"] and isinstance(e,str) and bool(e) and e in t and isinstance(n,str) and n.strip(),"verbatim evidence")
        rr.append({"id":i,"source_sha256":x["source_sha256"],"teacher":q["teacher"],"target_sha256":q["target_sha256"],"verdict":"ACCEPT","semantic_review":"PASS","evidence":{"source_span":s,"target_span":e,"reason":n,"review_receipt":review_receipt}})
    write(out,rr);print("DECODED",len(rr),sha(out))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("package","decisions","manifest-sha","decisions-sha","review-receipt","output"):p.add_argument("--"+k,required=True)
    a=p.parse_args();decode(P.Path(a.package),P.Path(a.decisions),a.manifest_sha,a.decisions_sha,a.review_receipt,P.Path(a.output))
