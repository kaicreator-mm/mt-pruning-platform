"""Matched 2x2 deployed Attention layer-band effects; native development panel only."""
import pathlib as P, json, hashlib, collections as C
import numpy as np
R=P.Path.home()/".cache/mt-pruning"
D=R/"r32-capability-recovery-v2"
O=D/"attention-layer-band-v1"
def rd(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p,h): assert sha(p)==h,str(p)
def save(p,x):
    with p.open("x") as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
    return sha(p)
def main():
    H=D/"anchor-fusion-v1"; check(H/"historical-endpoints.json","295635f5a69a071ca09f3febe23f9ea758b167b8d66afb047f01e78777684c77")
    h=rd(H/"historical-endpoints.json"); check(O/"receipt.json","f210d54df8e9f260c85401fdadb048e838b840e78cf9889540ff214de92a6e87"); check(O/"result.json","c40aac1546356db44e165f069e4f17f9f220f9afd77fa30631122418bdac43ae")
    plan=rd(O/"eval-plan.json"); assert plan["runtime_hashes"]==h["runtime_hashes"] and plan["panel_sha256"]==h["panel_sha256"]
    check(P.Path(plan["panel"]),plan["panel_sha256"])
    new=P.Path(plan["run_root"]); done=rd(new/"complete.json"); assert done["requests"]==404
    check(new/"result.json",done["result_sha256"])
    s=h["refs"]["s214"]; C0=D/"component-intervention-v1"; check(C0/"eval-plan.json","29d16f11c7669a99993430d5bed1095482e8f6617cdbe992677f1c9294958f67"); f=rd(C0/"eval-plan.json"); assert f["runtime_hashes"]==plan["runtime_hashes"] and f["panel_sha256"]==plan["panel_sha256"]
    arms={"0":(R/s["root"],s["name"],s["model_sha256"],s["journal_sha256"],s["result_sha256"]),
          "full":(P.Path(f["run_root"]),"attention",next(m["sha256"] for m in f["models"] if m["name"]=="attention"),rd(C0/"factorial-native-result.json")["refs"]["A"]["journal"],"d75c4046e1f5bd80bdc7140527ce8d95aa6748577638cadaf859ccb7b9d965d0")}
    check(C0/"factorial-native-result.json","c47861421d8685a05742b4514afe9fd7db04da46c16243197fab6ea0e94e6007")
    assert {m["name"]:m["sha256"] for m in plan["models"]}=={k:v["sha256"] for k,v in rd(O/"receipt.json")["models"].items()}
    for m in plan["models"]: arms[m["name"]]=(new,m["name"],m["sha256"],None,done["result_sha256"])
    journals={};scores={};refs={};requests={}
    for a,(root,name,model,jh,rh) in arms.items():
        p=root/name/"runs.jsonl"; check(root/"result.json",rh)
        if jh: check(p,jh)
        rows=[json.loads(x) for x in p.read_text().splitlines()]; assert len(rows)==202 and all(r["model_sha256"]==model for r in rows)
        seen={}; req=[]
        for r in rows:
            q=root/name/r["request_directory"]
            for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")): check(q/n,r[k])
            req.append(rd(q/"request.json"))
            if not r["repeat"]:
                assert r["id"] not in seen; seen[r["id"]]=r
            else: assert r["raw_tokens"]==seen[r["id"]]["raw_tokens"]
        assert len(seen)==200; journals[a]=seen; requests[a]=req
        scores[a]={d:rd(root/"result.json")["directions"][d][name] for d in ("zh-my","my-zh")}
        refs[a]={"model":model,"journal":sha(p),"result":rh}
    assert all(requests[a]==requests["0"] for a in arms)
    effects={"hot_when_other_off":(-1,1,0,0),"hot_when_other_on":(0,0,-1,1),"other_when_hot_off":(-1,0,1,0),"other_when_hot_on":(0,-1,0,1),"interaction":(1,-1,-1,1),"full_attention_delta":(-1,0,0,1)}
    order=["0","hot","other","full"]; out={}; risk=[]
    for d in ("zh-my","my-zh"):
        ids=sorted(i for i,r in journals["0"].items() if r["direction"]==d); assert len(ids)==100
        for a in order: assert set(scores[a][d]["sentence_scores"])==set(ids)
        y=np.array([[scores[a][d]["sentence_scores"][i] for i in ids] for a in order]); corpus=np.array([scores[a][d]["chrf_pp"] for a in order])
        rng=np.random.default_rng(127); ix=rng.integers(0,len(ids),(10000,len(ids)))
        es={}
        for k,v in effects.items():
            x=np.asarray(v)@y; boot=x[ix].mean(axis=1)
            es[k]={"corpus_contrast":float(np.asarray(v)@corpus),"paired_mean":float(x.mean()),"ci95":np.quantile(boot,[.025,.975]).tolist(),"positive_zero_negative":[int((x>1e-9).sum()),int((abs(x)<=1e-9).sum()),int((x< -1e-9).sum())]}
        interaction=y[0]-y[1]-y[2]+y[3]; selected=set(np.argsort(interaction)[:4])|set(np.argsort(interaction)[-4:])
        for j,i in enumerate(ids):
            rr=[journals[a][i] for a in order]; fl=[("digits_differ_from_reference" in scores[a][d].get("flag_ids",{}).get(i,[])) for a in order]
            if j in selected or len(set(r["finish"] for r in rr))>1 or len(set(fl))>1:
                risk.append({"id":i,"direction":d,"interaction":float(interaction[j]),"score":dict(zip(order,y[:,j].tolist())),"finish":dict(zip(order,[r["finish"] for r in rr])),"digit_flag":dict(zip(order,fl)),"outputs":dict(zip(order,[r["text"] for r in rr]))})
        out[d]={"corpus":dict(zip(order,corpus.tolist())),"length_finish":{a:sum(journals[a][i]["finish"]=="length" for i in ids) for a in order},"effects":es}
    rh=save(O/"native-factorial-risk-cases.json",risk)
    result={"status":"ACTUAL_MATCHED_ATTENTION_BAND_FACTORIAL_DEVELOPMENT","order":order,"refs":refs,"request_objects_equal":202,"directions":out,"risk_cases":len(risk),"risk_sha256":rh,"limits":"Fixed anchor and full Attention delta, descriptive hotspot split, not universal layer importance. Paired bootstrap of sentence score, not corpus contrast CI or linear neural decomposition. Exposed development panel; flags are not semantic verdicts."}
    print("RESULT",save(O/"native-factorial-result.json",result),json.dumps(result),flush=True)
if __name__=="__main__": main()
