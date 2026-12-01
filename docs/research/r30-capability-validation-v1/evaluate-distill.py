"""R30 paired K64 teacher/reference native evaluation. Reuse terminal K128 and K64 base; 84 fresh requests only. No formal quality claim."""
import collections,fcntl,hashlib,importlib.util,json,os,pathlib,socket,subprocess,time
from urllib.request import urlopen
P=pathlib.Path;R=P("/home/cc/.cache/mt-pruning");D=R/"r30-distill-native84-v1"
T=R/"r30-k128-alt-v1/run"; DRIVER=R/"r29-depth-study-v1/depth-wave.py"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    need(sha(DRIVER)=="cef83b1265302fe2119b0ac07bf2e6e314ba2a0cf4663bf4609aad63160aaa71","driver")
    spec=importlib.util.spec_from_file_location("old",DRIVER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    proto=m.module("completion");e=m.module("score").evaluator()
    lease=json.loads((P.home()/".cache/v100-shared-lease/lease.json").read_text())
    need(lease["project"]=="mt-pruning-platform" and lease["batch"]==D.name and lease["unit"]==D.name and lease["kind"]=="gpu","lease")
    need("/"+D.name+".service" in P("/proc/self/cgroup").read_text(),"unit")
    for p in (P.home()/".cache/v100-shared-lease/lease.lock",R/"r23-admissions/pipeline.lock",R/"r23-admissions/batch.lock",P.home()/"audio-kg-full-two-r10/manual-full.lock"):
        with p.open("rb") as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise ValueError("lock")
    need(sha(T/"panel.json")=="aa1ccc8801d7c40323e0b6b9e13a6552ded687e2a0ef86da92c0c7319fc118cc","panel pin")
    receipt=json.loads((T/"complete.json").read_text());need(receipt["status"]=="COMPLETE_K128_ALT_TEACHER_AND_DEV_RESEARCH" and receipt["rows"]==90 and sha(T/"runs.jsonl")==receipt["journal_sha256"],"terminal teacher")
    rows=[x for x in json.loads((T/"panel.json").read_text())["rows"] if x["split"]=="dev"];need(collections.Counter(x["direction"] for x in rows)==dict.fromkeys(DIRS,7),"dev matrix")
    k128={x["id"]:x for x in map(json.loads,(T/"runs.jsonl").read_text().splitlines()) if x["split"]=="dev"}
    need(set(k128)=={x["id"] for x in rows},"teacher coverage")
    plan=json.loads((R/"r29-alt-pilot-v1/delivery/native156-plan.json").read_text())
    need(sha(R/"r29-alt-pilot-v1/delivery/native156-plan.json")=="67a5e17f30858d609ff579b28d8ad86449acdac6f466dd70cd75718d9801c792","K64 plan")
    baseline=R/"r30-alt-native126-v1/run"
    bc=json.loads((baseline/"complete.json").read_text());br=(baseline/"result.json").read_bytes()
    need(bc["requests"]==126 and sha(baseline/"result.json")==bc["result_sha256"],"baseline complete")
    base=json.loads(br);need(base["status"]=="COMPLETE_ALT_DEV42_RESEARCH_NOT_FORMAL_QUALITY" and base["journal_sha256"]["K128_F16"]==receipt["journal_sha256"],"baseline lineage")
    bp=baseline/"admission.json";ba=json.loads(bp.read_text());need(ba["panel_sha256"]==sha(T/"panel.json") and ba["teacher_receipt_sha256"]==sha(T/"complete.json"),"baseline panel")
    raw=(baseline/"K64_base/runs.jsonl").read_bytes();need(hashlib.sha256(raw).hexdigest()==base["journal_sha256"]["K64_base"],"baseline K64 hash")
    base64={x["id"]:x for x in map(json.loads,raw.splitlines())};need(set(base64)==set(k128) and len(raw.splitlines())==42,"base rows")
    models=[]
    for arm in ("teacher","reference"):
        d=R/"r30-k64-distill-v1/delivery"/arm
        q=d/"q4-receipt.json";v=json.loads(q.read_text());mrec=d/"merge-receipt.json";mr=json.loads(mrec.read_text())
        need(v["status"]=="COMPLETE_MATCHED_Q4_RESEARCH" and v["arm"]==arm and v["same_untouched"]==430 and not v["unexpected_untouched_differences"] and v["changed_quantized_targets"]>0 and v["control_q4_sha256"]==plan["models"][0]["sha256"],"Q4 provenance")
        need(v["merge_receipt_sha256"]==sha(mrec) and mr["arm"]==arm and v["tuned_f16_sha256"]==mr["output_sha256"],"merge lineage")
        tr=R/"r30-k64-distill-v1/runs"/("r30-k64-distill-"+arm+"-v1")/"receipt.json"
        need(sha(tr)==mr["training_receipt_sha256"] and json.loads(tr.read_text())["data_receipt_sha256"]==sha(R/"r30-k64-distill-v1/data/receipt.json"),"paired training lineage")
        x=dict(plan["models"][0],name="K64_"+arm,path=v["tuned_path"],sha256=v["tuned_q4_sha256"])
        st=P(x["path"]).stat();x["bytes"]=st.st_size;x["stat"]=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]
        models.append(x)
    need(models[0]["sha256"]!=models[1]["sha256"],"different arms")
    binary=P(models[0]["binary"]);runtime={k:m.file_sha(binary.parent/k) for k in m.module("driver").BINS}
    need(runtime==plan["runtime_hashes"],"runtime")
    need(not (D/"run").exists(),"fresh");root=D/"run";root.mkdir(mode=0o700)
    m.save(root/"admission.json",{"teacher_receipt_sha256":sha(T/"complete.json"),"panel_sha256":sha(T/"panel.json"),"runtime_hashes":runtime,"models":models,"max_requests":84,"lease":lease})
    allrows={"K128_F16":k128,"K64_base":base64};metrics={};journal={"K128_F16":receipt["journal_sha256"],"K64_base":base["journal_sha256"]["K64_base"]}
    for x in models:
        name=x["name"];model=P(x["path"]);need(m.file_sha(model)==x["sha256"],"model digest")
        dest=root/name;dest.mkdir(mode=0o700);log=dest/"server.log";j=dest/"runs.jsonl"
        with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
        cmd=[a.replace("PORT",str(port)) for a in m.server_cmd(x,binary)]
        env=dict(HOME="/home/cc",PATH=str(binary.parent)+":/usr/bin:/bin",LANG="C.UTF-8",CUDA_VISIBLE_DEVICES="0",LD_LIBRARY_PATH=str(R/"r20-r1/conda/lib"),NO_PROXY="127.0.0.1,localhost")
        m.save(dest/"run-plan.json",{"model_sha256":x["sha256"],"runtime_hashes":runtime,"requests":42,"command":cmd})
        seen={}
        with log.open("xb") as f:
            child=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                deadline=time.monotonic()+600
                while True:
                    need(child.poll() is None,"server exit")
                    try:
                        with urlopen(f"http://127.0.0.1:{port}/health",timeout=2) as h:
                            if h.status==200:break
                    except Exception:pass
                    need(time.monotonic()<deadline,"startup timeout");time.sleep(.25)
                with urlopen(f"http://127.0.0.1:{port}/props",timeout=10) as p:props=json.load(p)
                need(props["model_path"]==str(model),"loaded model");m.save(dest/"props.json",props)
                with j.open("x",encoding="utf-8") as out:
                    for i,r in enumerate(rows):
                        rec=proto.request_once(port,proto.body(r["prompt_ids"]),log,180,dest/f"request-{i:03d}");v=rec["verified"]
                        need(rec["response"]["model"] in (str(model),props.get("model_alias")),"response model")
                        row=dict(id=r["id"],direction=r["direction"],text=v["text"],finish=v["finish"],tokens=v["tokens"],raw_tokens=v["raw_tokens"],timings=v["timings"],request_sha256=rec["request_sha256"],response_sha256=rec["response_sha256"],server_log_sha256=rec["server_log_sha256"],model_sha256=x["sha256"])
                        out.write(json.dumps(row,ensure_ascii=False)+"\n");out.flush();os.fsync(out.fileno());seen[row["id"]]=row
                        print(json.dumps({"model":name,"i":i+1,"finish":row["finish"],"tokens":len(row["tokens"])}),flush=True)
                need(len(seen)==42,"complete");allrows[name]=seen;journal[name]=sha(j)
            finally:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
    report={}
    for d in DIRS:
        rr=[r for r in rows if r["direction"]==d]; z={}
        for n,seen in allrows.items():
            v=[seen[r["id"]] for r in rr];met=e["chrf_pp"]()
            flags=[e["failure_flags"](r["source"],r["reference"],y["text"],d.split("-")[1],y["finish"],y["tokens"]) for r,y in zip(rr,v)]
            z[n]={"chrf_pp":e["score_from_stats"](met,e["segment_stats"](met,[y["text"] for y in v],[r["reference"] for r in rr])),"flags":dict(collections.Counter(f for fs in flags for f in fs))}
        z["delta_teacher_vs_base"]=z["K64_teacher"]["chrf_pp"]-z["K64_base"]["chrf_pp"];z["delta_reference_vs_base"]=z["K64_reference"]["chrf_pp"]-z["K64_base"]["chrf_pp"];z["delta_teacher_vs_reference"]=z["K64_teacher"]["chrf_pp"]-z["K64_reference"]["chrf_pp"];report[d]=z
    for n,seen in allrows.items():
        a=list(seen.values());metrics[n]={"requests":len(a),"decode_tok_s":1000*sum(x["timings"]["predicted_n"] for x in a)/max(1,sum(x["timings"]["predicted_ms"] for x in a))}
    result={"status":"COMPLETE_MATCHED_DISTILL_ALT_DEV42_RESEARCH","directions":report,"metrics":metrics,"journal_sha256":journal,"limitations":"7 ALT dev rows per direction; previously unseen in pilot training; same domain not formal holdout; K128 F16 vs students Q4 deployment comparison, not isolated quantization effect"}
    m.save(root/"result.json",result);m.save(root/"complete.json",{"requests":84,"result_sha256":sha(root/"result.json")});print(json.dumps(result),flush=True)
if __name__=="__main__":main()
