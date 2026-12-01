"""R29 paired native Q4 evaluation, reusing pinned R29/R28 78-request driver.
One control and one tuned model, no new formal holdout access.
"""
import argparse, collections, hashlib, importlib.util, json, pathlib, time
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning")
D=R/"r29-depth-study-v1/depth-wave.py"
DRIVER="cef83b1265302fe2119b0ac07bf2e6e314ba2a0cf4663bf4609aad63160aaa71"
PANEL="116041fcf78fb09792d90a0ccc0f092917a36d330559554297011ccfef5bbca3"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
def need(x,m):
    if not x: raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def summarize(panel,observed,e):
    report={}
    for d in DIRS:
        rr=[r for r in panel["rows"] if r["direction"]==d];need(len(rr)==12,"direction rows")
        z={}
        for name in ("control","tuned"):
            v=[observed[name][r["id"]] for r in rr];metric=e["chrf_pp"]()
            stats=e["segment_stats"](metric,[x["text"] for x in v],[r["reference"] for r in rr])
            flags=[e["failure_flags"](r["source"],r["reference"],x["text"],d.split("-")[1],x["finish"],x["tokens"]) for r,x in zip(rr,v)]
            z[name]={"chrf_pp":e["score_from_stats"](metric,stats),"flags":dict(collections.Counter(f for fs in flags for f in fs)),"flag_ids":{r["id"]:fs for r,fs in zip(rr,flags) if fs}}
        z["delta"]=z["tuned"]["chrf_pp"]-z["control"]["chrf_pp"];report[d]=z
    return {"directions":report,"mean_delta":sum(x["delta"] for x in report.values())/6,"zh_my_mean_delta":(report["zh-my"]["delta"]+report["my-zh"]["delta"])/2}
def selftest():
    panel={"rows":[dict(id=f"{d}-{i}",direction=d,source="a",reference="b") for d in DIRS for i in range(12)]}
    observed={name:{r["id"]:dict(text=text,finish="stop",tokens=1) for r in panel["rows"]} for name,text in (("control","x"),("tuned","b"))}
    e={"chrf_pp":lambda:None,"segment_stats":lambda m,x,y:sum(a==b for a,b in zip(x,y)),"score_from_stats":lambda m,s:s,"failure_flags":lambda *a:[]}
    z=summarize(panel,observed,e);need(z["mean_delta"]==12 and z["zh_my_mean_delta"]==12,"paired summary")
    print("PASS_PAIRED_SUMMARY_FIXTURE_NOT_METRIC_QUALIFICATION")
def main(a):
    if a.self_test:return selftest()
    raw=a.plan.read_bytes();need(sha(raw)==a.plan_sha256,"plan digest");p=json.loads(raw)
    need(p["scope"]=="R29_K64_PAIRED_NATIVE_RESEARCH" and p["max_requests"]==156,"scope")
    need(p["issued_epoch"]<=time.time()<=p["expires_epoch"],"plan validity")
    need(p["driver_sha256"]==sha(P(__file__).read_bytes()),"controller pin")
    need(sha(D.read_bytes())==DRIVER,"reused driver pin")
    spec=importlib.util.spec_from_file_location("native",D);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    root=P(p["run_root"]);need(root.parent==R and not root.exists(),"fresh run root")
    lease=json.loads((P.home()/".cache/v100-shared-lease/lease.json").read_bytes())
    need(lease["project"]=="mt-pruning-platform" and lease["batch"]==root.name and lease["unit"]==root.name and lease["kind"]=="gpu","lease")
    need("/"+root.name+".service" in P("/proc/self/cgroup").read_text(),"unit")
    import fcntl
    for path in (P.home()/".cache/v100-shared-lease/lease.lock",R/"r23-admissions/pipeline.lock",R/"r23-admissions/batch.lock",P.home()/"audio-kg-full-two-r10/manual-full.lock"):
        with path.open("rb") as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise ValueError("required lock not held: "+str(path))
    panel_raw=(m.SNAP/"panel.json").read_bytes();need(sha(panel_raw)==PANEL,"panel");panel=json.loads(panel_raw)
    proto=m.module("completion");sc=m.module("score");rr=m.rows(panel,proto);need(len(rr)==78,"panel size")
    models=p["models"];need([x["name"] for x in models]==["control","tuned"],"model roles")
    need(models[0]["sha256"]!=models[1]["sha256"],"different models")
    for x in models:
        need(x["n_cpu_moe"]==0 and x["ctx"]==2048 and x["batch"]==512 and x.get("n_gpu_layers",99)==99 and not x.get("env") and not x.get("extra_args"),"fixed all-GPU top8")
        need(x["binary"]==models[0]["binary"],"same runtime")
        st=P(x["path"]).stat();need(st.st_size==x["bytes"] and [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]==x["stat"],"model stat")
    need(p["control_and_tuned_mask_sha256"]=="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3","mask provenance")
    for k in ("control_conversion_receipt","tuned_conversion_receipt"):
        need(sha(P(p[k]["path"]).read_bytes())==p[k]["sha256"],"conversion receipt pin")
    binary=P(models[0]["binary"]);m.BINS=m.module("driver").BINS
    runtime={k:m.file_sha(binary.parent/k) for k in m.BINS}
    need(runtime==p["runtime_hashes"],"runtime pin")
    root.mkdir(mode=0o700);m.save(root/"admission.json",{"plan_sha256":a.plan_sha256,"requests":156,"lease":lease})
    observed={};journals={};metrics={}
    try:
        for x in models:
            n=x["name"];dest=root/n;counted=m.Counted(proto,rr)
            m.execute(x,binary,dest,rr,counted,a.plan_sha256,runtime)
            need(counted.sent==78,"request count")
            observed[n],journals[n]=m.validate(dest,x,rr,proto,sc)
            rows=[json.loads(line) for line in (dest/"runs.jsonl").read_text().splitlines()]
            metrics[n]={"requests":len(rows),"decode_tok_s":1000*sum(r["timings"]["predicted_n"] for r in rows)/max(1,sum(r["timings"]["predicted_ms"] for r in rows))}
        result=summarize(panel,observed,sc.evaluator());result.update(status="COMPLETE_PAIRED_DEV_RESEARCH_NOT_FORMAL_QUALITY",plan_sha256=a.plan_sha256,journal_sha256=journals,metrics=metrics,limitations="Exposed 12-group FLORES dev panel; automatic scores, not independent semantic quality. Same converter/quantizer/mask provenance must be verified separately.")
        m.save(root/"result.json",result);m.save(root/"complete.json",{"requests":156,"result_sha256":sha((root/"result.json").read_bytes())})
        print(json.dumps(result),flush=True)
    except BaseException as e:
        m.save(root/"failed.json",{"error":type(e).__name__+":"+str(e),"completed":list(observed)})
        raise
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--plan",type=P);p.add_argument("--plan-sha256");main(p.parse_args())

