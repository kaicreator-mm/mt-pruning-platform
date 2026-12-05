"""I25 eight source-distinct contexts; reuse the I24 binary span scorer."""
import hashlib, importlib.util, json, sys
from pathlib import Path
CORE=Path(__file__).with_name("i24-span.py")
assert hashlib.sha256(CORE.read_bytes()).hexdigest()=="dba5bf80c788ccb8c3fdb6f2a922da5e0e234b681cd9fb542d8d2b85cc5165b0"
spec=importlib.util.spec_from_file_location("i24_core",CORE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
need,sha=m.need,m.sha
def prepare(manifest,out):
    d=json.loads(manifest.read_text());rows=d["rows"]
    need(d["status"]=="I25_SOURCE_DISTINCT_CONTEXT_DIAGNOSTIC_NOT_TRAINING_ADMITTED","status")
    need(len(rows)==8 and len({r["id"] for r in rows})==8 and len({tuple(r["prompt"]) for r in rows})==8,"sources")
    need(all(sum(r["direction"]==x for r in rows)==4 for x in ("zh-my","my-zh")),"directions")
    paths=[]
    for r in rows:
        p,a,b=r["prompt"],r["reference"],r["contrast"]
        need(r["semantic_review"]=="SCOPED_BUILDER_LOCAL_FACT_PASS" and r["alignment_status"]=="TOKEN_ALIGNED" and r["training_eligible"] is False,"scope")
        need(p and a and b and a[0]!=b[0] and b[0]==r["original_greedy_wrong_token"],"first divergence")
        need(all(type(t) is int and 0<=t<m.V for t in p+a+b),"token range")
        need(120025 not in a+b and len(p)+max(len(a),len(b))<=512,"span limits")
        for label,tokens in (("reference",a),("contrast",b)):
            paths.append(dict(id=r["id"],direction=r["direction"],kind=r["kind"],label=label,prompt=p,forced=tokens))
    out.mkdir(mode=0o700)
    inp=out/"inputs.txt"
    inp.write_text(str(len(paths))+"\n"+"".join(f"{len(q['prompt'])} {len(q['forced'])}\n"+" ".join(map(str,q["prompt"]+q["forced"]))+"\n" for q in paths))
    (out/"plan.json").write_text(json.dumps(dict(rows=paths,manifest_sha256=sha(manifest),inputs_sha256=sha(inp),models=d["models"]),sort_keys=True))
def analyze(out):
    p=json.loads((out/"plan.json").read_text());paths=p["rows"]
    need(sha(out/"inputs.txt")==p["inputs_sha256"] and len(paths)==16,"plan")
    files={};rows=[]
    for arm in m.MODELS:
        need({f.name for f in (out/arm).glob("*.bin")}=={f"{j}-0.bin" for j in range(16)},"capture set")
    for i in range(0,16,2):
        a,b=paths[i:i+2]
        need(a["id"]==b["id"] and a["direction"]==b["direction"] and a["kind"]==b["kind"] and a["prompt"]==b["prompt"] and a["label"]=="reference" and b["label"]=="contrast" and a["forced"][0]!=b["forced"][0],"pair")
        arms={}
        for arm,width in m.MODELS.items():
            ss=[]
            for j,q in ((i,a),(i+1,b)):
                f=out/arm/f"{j}-0.bin";files[str(f.relative_to(out))]=sha(f);ss.append(m.score(f,q,width))
            u,v=ss
            need(u["prefix_logits_sha256"]==v["prefix_logits_sha256"],"paired prefix logits mismatch")
            delta={key:u[key]-v[key] for key in ("first","continuation","span","mean")}
            need(abs(delta["span"]-delta["first"]-delta["continuation"])<1e-8,"decomposition")
            arms[arm]=dict(reference=u,contrast=v,delta=delta,original_wrong_is_argmax=v["first_argmax"]==b["forced"][0])
        rows.append(dict(id=a["id"],direction=a["direction"],kind=a["kind"],arms=arms))
    need(len(files)==32 and len({r["id"] for r in rows})==8,"result count")
    result=dict(status="I25_ACTUAL_SOURCE_DISTINCT_CONTEXT_DIAGNOSTIC",plan_sha256=sha(out/"plan.json"),files=files,rows=rows,limits="Source-local counterfactual spans, not independent quality; alternate valid tokens possible; teacher rank alone not semantic failure. No EOS, no training.")
    with (out/"result.json").open("x") as f:json.dump(result,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="prepare":prepare(Path(sys.argv[2]),Path(sys.argv[3]))
    elif len(sys.argv)==3 and sys.argv[1]=="analyze":analyze(Path(sys.argv[2]))
    else:raise SystemExit("usage: prepare MANIFEST OUT | analyze OUT")
