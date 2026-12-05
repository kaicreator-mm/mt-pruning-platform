"""Matched 2x2 deployed component effects; native development panel only."""
import pathlib as P, json, hashlib, collections as C
import numpy as np
R=P.Path.home()/".cache/mt-pruning"
D=R/"r32-capability-recovery-v2"
O=D/"component-intervention-v1"
def rd(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p,h): assert sha(p)==h,str(p)
def save(p,x):
    with p.open("x") as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
    return sha(p)
def main():
    H=D/"anchor-fusion-v1"; check(H/"historical-endpoints.json","295635f5a69a071ca09f3febe23f9ea758b167b8d66afb047f01e78777684c77")
    h=rd(H/"historical-endpoints.json"); check(O/"eval-plan.json","29d16f11c7669a99993430d5bed1095482e8f6617cdbe992677f1c9294958f67")
    plan=rd(O/"eval-plan.json"); assert plan["runtime_hashes"]==h["runtime_hashes"] and plan["panel_sha256"]==h["panel_sha256"]
    check(P.Path(plan["panel"]),plan["panel_sha256"])
    new=P.Path(plan["run_root"]); done=rd(new/"complete.json"); assert done["requests"]==404
    check(new/"result.json",done["result_sha256"])
    s=h["refs"]["s214"]; f=rd(H/"eval-plan.json"); assert f["runtime_hashes"]==plan["runtime_hashes"] and f["panel_sha256"]==plan["panel_sha256"]
    arms={"0":(R/s["root"],s["name"],s["model_sha256"],s["journal_sha256"],s["result_sha256"]),
          "AF":(P.Path(f["run_root"]),"fusion",f["models"][0]["sha256"],"26a3443dca0ef8296d624836f24f59c2630a3c6755945f8d6bd2454259709ba2","4d811e9d39d701db5ecb786b6ac545a398ae12459262f255a110eba10086ef74")}
    for m in plan["models"]: arms[{"attention":"A","ffn":"F"}[m["name"]]]=(new,m["name"],m["sha256"],None,done["result_sha256"])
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
    effects={"A_when_F_off":(-1,1,0,0),"A_when_F_on":(0,0,-1,1),"F_when_A_off":(-1,0,1,0),"F_when_A_on":(0,-1,0,1),"interaction":(1,-1,-1,1),"fusion_delta":(-1,0,0,1)}
    order=["0","A","F","AF"]; out={}; risk=[]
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
    rh=save(O/"factorial-risk-cases.json",risk)
    result={"status":"ACTUAL_MATCHED_COMPONENT_FACTORIAL_DEVELOPMENT","order":order,"refs":refs,"request_objects_equal":202,"directions":out,"risk_cases":len(risk),"risk_sha256":rh,"limits":"Fixed anchor and fusion delta. Paired bootstrap of sentence score, not corpus contrast CI or linear neural decomposition. Exposed development panel; flags are not semantic verdicts."}
    print("RESULT",save(O/"factorial-native-result.json",result),json.dumps(result),flush=True)
if __name__=="__main__": main()
