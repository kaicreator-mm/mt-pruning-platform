"""Generic pinned-protocol native evaluation: any bounded list of GGUF candidates x one frozen panel.

Same greedy protocol, raw capture, scorer and server-profile semantics as the
R27/R28/R30 waves (pinned depth-wave driver modules), plus sampled GPU peak and
cross-model agreement (chrF++ of each model against every other model's output).
Usage: python -I -B evaluate-models.py <plan.json> <plan_sha256>
Research comparison only; no formal quality claim.
"""
import collections,fcntl,hashlib,importlib.util,json,os,pathlib,socket,subprocess,sys,threading,time
from urllib.request import urlopen
P=pathlib.Path;R=P("/home/cc/.cache/mt-pruning")
DRIVER=R/"r29-depth-study-v1/depth-wave.py"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
def need(v,m):
    if not v:raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sampler(stop,peak):
    while not stop.is_set():
        try:peak[0]=max(peak[0],int(subprocess.check_output(["/usr/bin/nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],timeout=5,text=True).strip()))
        except Exception:pass
        stop.wait(1)
def run_model(m,x,binary,order,dest,runtime,lease):
    path=P(x["path"]);need(m.file_sha(path)==x["sha256"],"actual model full digest "+x["name"])
    st=path.stat();x["stat"]=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]
    dest.mkdir(mode=0o700,exist_ok=False)
    with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
    cmd=[a.replace("PORT",str(port)) for a in m.server_cmd(x,binary)]
    env=dict(HOME="/home/cc",PATH=str(binary.parent)+":/usr/bin:/bin",LANG="C.UTF-8",CUDA_VISIBLE_DEVICES="0",LD_LIBRARY_PATH=str(R/"r20-r1/conda/lib"),NO_PROXY="127.0.0.1,localhost",**{str(k):str(v) for k,v in x.get("env",{}).items()})
    m.save(dest/"run-plan.json",dict(status="RESOURCE_PREFLIGHT_ONLY",name=x["name"],model=x["path"],expected_model_sha256=x["sha256"],actual_model_sha256=x["sha256"],model_full_hash_rechecked=True,runtime_file_hashes=runtime,server_command=cmd,server_profile=dict(n_cpu_moe=x["n_cpu_moe"],ctx=x.get("ctx",2048),batch=x.get("batch",512),extra_args=x.get("extra_args",[]),env=x.get("env",{}),request_overrides=x.get("request",{})),requests=len(order),lease=lease))
    log=dest/"server.log";seen={};stop=threading.Event();peak=[0];samples=[0]
    th=threading.Thread(target=sampler,args=(stop,peak),daemon=True);th.start()
    try:
        with log.open("xb") as f:
            child=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                deadline=time.monotonic()+600
                while True:
                    need(child.poll() is None,"server exited before ready")
                    try:
                        with urlopen(f"http://127.0.0.1:{port}/health",timeout=2) as r:
                            if r.status==200:break
                    except Exception:pass
                    need(time.monotonic()<deadline,"server startup deadline");time.sleep(.25)
                with urlopen(f"http://127.0.0.1:{port}/props",timeout=10) as f2:props=json.load(f2)
                need(props["model_path"]==str(path),"loaded model path");m.save(dest/"props.json",props)
                with (dest/"runs.jsonl").open("x",encoding="utf-8") as j:
                    for i,r in enumerate(order):
                        need(child.poll() is None,"server exited")
                        rec=proto.request_once(port,dict(proto.body(r["prompt_ids"]),**x.get("request",{})),log,180,dest/f"request-{i:03d}");v=rec["verified"]
                        need(rec["response"]["model"] in (str(path),props.get("model_alias")),"response model")
                        again=any(y["id"]==r["id"] for y in order[:i])
                        if again:need((v["raw_tokens"],v["text"])==seen[r["id"]],"repeat determinism "+r["id"])
                        else:seen[r["id"]]=(v["raw_tokens"],v["text"])
                        row=dict(id=r["id"],direction=r["direction"],model_sha256=x["sha256"],repeat=again,request_directory=f"request-{i:03d}",text=v["text"],tokens=v["tokens"],raw_tokens=v["raw_tokens"],finish=v["finish"],timings=v["timings"],request_sha256=rec["request_sha256"],response_sha256=rec["response_sha256"],server_log_sha256=rec["server_log_sha256"],wall_seconds=rec["wall_seconds"],task=v["task"],slot=v["slot"])
                        j.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n");j.flush();os.fsync(j.fileno())
                        if i%50==0 or i==len(order)-1:print(json.dumps(dict(model=x["name"],i=i+1,of=len(order),finish=v["finish"],tok_s=round((v["timings"]["predicted_n"] or 0)/(v["timings"]["predicted_ms"] or 1)*1000,2),vram_mib=peak[0])),flush=True)
                m.save(dest/"complete.json",dict(status="NATIVE_GREEDY_RECORDS_COMPLETE_NOT_QUALITY",requests=len(order),unique_ids=len(seen),journal_sha256=m.file_sha(dest/"runs.jsonl"),vram_peak_mib=peak[0]))
            finally:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
    finally:stop.set();th.join(timeout=6)
    return dest/"runs.jsonl"
def score(order,allrows,panel,sc):
    e=sc.evaluator();byid={r["id"]:r for r in panel["rows"]};report={};agree={}
    for d in DIRS:
        ids=[r["id"] for r in panel["rows"] if r["direction"]==d]
        if not ids:report[d]={};agree[d]={};continue
        ref=[byid[i].get("reference") or "" for i in ids];src=[byid[i]["source"] for i in ids];z={};g={};has_ref=all(ref)
        for n,seen in allrows.items():
            out=[seen[i]["text"] for i in ids];flags=[e["failure_flags"](s,t,o,d.split("-")[1],seen[i]["finish"],seen[i]["tokens"]) for s,t,i,o in zip(src,ref,ids,out)] if has_ref else [["no_reference"] for _ in ids]
            if has_ref:
                met=e["chrf_pp"]();st=e["segment_stats"](met,out,ref)
                z[n]=dict(chrf_pp=e["score_from_stats"](met,st),sentence_scores={i:e["score_from_stats"](met,e["segment_stats"](met,[o],[t])) for i,o,t in zip(ids,out,ref)})
            else:z[n]=dict(chrf_pp=None)
            z[n].update(flags=dict(collections.Counter(f for fs in flags for f in fs)),flag_ids={i:fs for i,fs in zip(ids,flags) if fs},output_tokens=sum(len(seen[i]["raw_tokens"]) for i in ids),length_finish=sum(seen[i]["finish"]=="length" for i in ids))
            g[n]={}
            for n2,seen2 in allrows.items():
                if n2==n:continue
                met2=e["chrf_pp"]();g[n][n2]=e["score_from_stats"](met2,e["segment_stats"](met2,out,[seen2[i]["text"] for i in ids]))
        report[d]=z;agree[d]=g
    return report,agree
def main(plan_path,plan_sha):
    global proto
    need(sha(DRIVER)=="cef83b1265302fe2119b0ac07bf2e6e314ba2a0cf4663bf4609aad63160aaa71","driver")
    spec=importlib.util.spec_from_file_location("old",DRIVER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    proto=m.module("completion");sc=m.module("score");sc.evaluator()
    raw=P(plan_path).read_bytes();need(hashlib.sha256(raw).hexdigest()==plan_sha,"exact plan")
    p=json.loads(raw);need(p["scope"]=="R30_GENERIC_PANEL_RESEARCH","scope")
    pr=P(p["panel"]);need(sha(pr)==p["panel_sha256"],"panel")
    panel=json.loads(pr.read_bytes());rows=panel["rows"]
    need(len({r["id"] for r in rows})==len(rows) and {r["direction"] for r in rows}<=set(DIRS) and rows,"panel matrix")
    for r in rows:need(proto.body(r["prompt_ids"]),"row prompt "+r["id"])
    order=rows+[next(r for r in rows if r["direction"]==d) for d in DIRS if any(r["direction"]==d for r in rows)]
    root=P(p["run_root"]);need(root.parent==R and not root.exists(),"single fresh run root")
    lease=json.loads((P.home()/".cache/v100-shared-lease/lease.json").read_text())
    need(lease["project"]=="mt-pruning-platform" and lease["batch"]==root.name and lease["unit"]==root.name and lease["kind"]=="gpu","lease")
    need("/"+root.name+".service" in P("/proc/self/cgroup").read_text(),"unit")
    for f in (P.home()/".cache/v100-shared-lease/lease.lock",R/"r23-admissions/pipeline.lock",R/"r23-admissions/batch.lock",P.home()/"audio-kg-full-two-r10/manual-full.lock"):
        with f.open("rb") as h:
            try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise ValueError("lock "+str(f))
    models=p["models"];need(1<=len(models)<=12 and len({x["name"] for x in models})==len(models),"models")
    need(p["max_requests"]==len(order)*len(models),"request cap")
    for x in models:
        for k in ("name","path","sha256","bytes","binary","n_cpu_moe"):need(k in x,"model field "+k)
        need(P(x["path"]).stat().st_size==x["bytes"],"model bytes "+x["name"])
    binary=P(models[0]["binary"]);runtime={k:m.file_sha(binary.parent/k) for k in m.module("driver").BINS}
    need(runtime==p["runtime_hashes"],"runtime")
    root.mkdir(mode=0o700)
    m.save(root/"admission.json",dict(scope=p["scope"],plan_sha256=plan_sha,panel=str(pr),panel_sha256=p["panel_sha256"],rows=len(rows),requests=len(order),models=[{k:v for k,v in x.items() if k!="stat"} for x in models],runtime_hashes=runtime,lease=lease,note=p.get("note","")))
    allrows={};metrics={}
    try:
        for x in models:
            print("MODEL_BEGIN",x["name"],flush=True)
            j=run_model(m,x,binary,order,root/x["name"],runtime,lease);jr=list(map(json.loads,j.read_bytes().splitlines()))
            need(len(jr)==len(order),"journal length");allrows[x["name"]]={r["id"]:r for r in jr if not r["repeat"]}
            metrics[x["name"]]=dict(requests=len(jr),unique=len(allrows[x["name"]]),wall_seconds=sum(r["wall_seconds"] for r in jr),prompt_tokens=sum(r["timings"]["prompt_n"] for r in jr),output_tokens=sum(r["timings"]["predicted_n"] for r in jr),decode_tok_s=1000*sum(r["timings"]["predicted_n"] for r in jr)/max(1,sum(r["timings"]["predicted_ms"] for r in jr)),prefill_ms_per_token=sum(r["timings"]["prompt_ms"] for r in jr)/max(1,sum(r["timings"]["prompt_n"] for r in jr)),vram_peak_mib=json.loads((root/x["name"]/"complete.json").read_text())["vram_peak_mib"],server_profile=dict(n_cpu_moe=x["n_cpu_moe"],ctx=x.get("ctx",2048),extra_args=x.get("extra_args",[]),env=x.get("env",{})),model_sha256=x["sha256"],model_bytes=x["bytes"],journal_sha256=m.file_sha(j))
            print("MODEL_COMPLETE",x["name"],json.dumps({k:metrics[x["name"]][k] for k in ("decode_tok_s","vram_peak_mib","output_tokens")}),flush=True)
    except BaseException as e:
        m.save(root/"failed.json",dict(status="STOPPED_PRESERVED_NO_RETRY",completed=list(allrows),error=type(e).__name__+":"+str(e)[:2000]));raise
    report,agree=score(order,allrows,panel,sc)
    have=[d for d in DIRS if report.get(d)]
    summary={n:dict(mean=sum(report[d][n]["chrf_pp"] for d in have)/len(have) if all(report[d][n]["chrf_pp"] is not None for d in have) else None,zhmy=((report["zh-my"][n]["chrf_pp"]+report["my-zh"][n]["chrf_pp"])/2 if report.get("zh-my") and report.get("my-zh") and report["zh-my"][n]["chrf_pp"] is not None else None)) for n in allrows}
    result=dict(status="COMPLETE_GENERIC_PANEL_RESEARCH_NOT_FORMAL_QUALITY",scope=p["scope"],rows=len(rows),directions=report,agreement=agree,metrics=metrics,summary=summary,limitations=p.get("limitations","Automatic chrF++ vs panel references and heuristic flags only; greedy decoding; not a formal quality acceptance."))
    m.save(root/"result.json",result);m.save(root/"complete.json",dict(status="COMPLETE_GENERIC_PANEL_RESEARCH",requests=len(order)*len(models),result_sha256=sha(root/"result.json")))
    print("COMPLETE",json.dumps(summary),flush=True)
if __name__=="__main__":main(sys.argv[1],sys.argv[2])
