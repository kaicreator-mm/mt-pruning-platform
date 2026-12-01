"""R30 K128 native F16 teacher and new ALT dev capability baseline.
Reuses exact R21 request validation; no protected holdout or external teacher text.
"""
import collections,fcntl,hashlib,importlib.util,json,os,pathlib,socket,subprocess,time
from urllib.request import urlopen
P=pathlib.Path; R=P("/home/cc/.cache/mt-pruning")
D=R/"r30-k128-alt-v1"; A=R/"r29-alt-scale-v1"
OLD=R/"r27-direct-dev156-1796071914/128/run-plan.json"
DRIVER=R/"r29-depth-study-v1/depth-wave.py"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
def need(x,msg):
    if not x:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    need(sha(DRIVER)=="cef83b1265302fe2119b0ac07bf2e6e314ba2a0cf4663bf4609aad63160aaa71","driver")
    spec=importlib.util.spec_from_file_location("old",DRIVER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    proto=m.module("completion")
    lease=json.loads((P.home()/".cache/v100-shared-lease/lease.json").read_text())
    need(lease["project"]=="mt-pruning-platform" and lease["batch"]==D.name and lease["unit"]==D.name and lease["kind"]=="gpu","lease")
    need("/"+D.name+".service" in P("/proc/self/cgroup").read_text(),"unit")
    for path in (P.home()/".cache/v100-shared-lease/lease.lock",R/"r23-admissions/pipeline.lock",R/"r23-admissions/batch.lock",P.home()/"audio-kg-full-two-r10/manual-full.lock"):
        with path.open("rb") as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise ValueError("missing lock "+str(path))
    receipt=A/"balanced-receipt.json";need(sha(receipt)=="4b7c353c31ef72528c794b812a4bef37ceb0b33f86eebe4e695ef332287f4013","data receipt")
    r=json.loads(receipt.read_text());need(sha(A/"train.tokens.jsonl")==r["train_sha256"] and sha(A/"dev-balanced.tokens.jsonl")==r["dev_sha256"],"token files")
    need(sha(A/"train.jsonl")=="30465b1f6a0444f974c41e67326526fa74135a0a9503f2116f58967fbd2a92f0" and sha(A/"dev.jsonl")=="28ea010b3325dac2d95db714ef3bf2fc0318564a8f7673377f87d19743fbe2d0","raw files")
    rows=[];counts=collections.Counter();cap=dict(zip(DIRS,(16,16,4,4,4,4)))
    for split,filename in (("dev","dev-balanced.tokens.jsonl"),("train","train.tokens.jsonl")):
        raw={x["id"]:x for x in map(json.loads,(A/(split+".jsonl")).read_text().splitlines())}
        for x in map(json.loads,(A/filename).read_text().splitlines()):
            d=x["direction"]
            if split=="train" and counts[d]>=cap[d]:continue
            if split=="train":counts[d]+=1
            y=raw[x["id"]];need(y["article"]==x["article"] and y["direction"]==d,"source binding")
            rows.append(dict(id=split+":"+x["id"],alt_id=x["id"],article=x["article"],direction=d,split=split,source=y["source"],reference=y["target"],prompt_ids=x["input_ids"][:x["response_start"]]))
    need(len(rows)==90 and counts==cap and len({x["article"] for x in rows})==90,"panel")
    old=json.loads(OLD.read_text());model=P(old["server_command"][2]);binary=P(old["server_command"][0])
    need(old["actual_model_sha256"]=="c0f31f9243f2be7c67971b3195606bbb5ed4fa9ceb035add2520480b67f38e5b","old model")
    need(m.file_sha(model)==old["actual_model_sha256"],"full model hash")
    runtime={k:m.file_sha(binary.parent/k) for k in old["runtime_file_hashes"]};need(runtime==old["runtime_file_hashes"],"native runtime")
    need(not (D/"run").exists(),"fresh run");dest=D/"run";dest.mkdir(mode=0o700)
    m.save(dest/"panel.json",{"rows":rows,"source":"ALT official train/dev, pilot-disjoint, no synthetic teacher corpus","counts":dict(counts)})
    m.save(dest/"admission.json",{"panel_sha256":sha(dest/"panel.json"),"data_receipt_sha256":sha(receipt),"runtime":runtime,"model_sha256":old["actual_model_sha256"],"driver_sha256":sha(P(__file__)),"max_requests":90,"lease":lease})
    with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
    cmd=list(old["server_command"]);cmd[cmd.index("--port")+1]=str(port)
    env=dict(HOME="/home/cc",PATH=str(binary.parent)+":/usr/bin:/bin",LANG="C.UTF-8",CUDA_VISIBLE_DEVICES="0",LD_LIBRARY_PATH=str(R/"r20-r1/conda/lib"),NO_PROXY="127.0.0.1,localhost")
    log=dest/"server.log";j=dest/"runs.jsonl";started=time.monotonic()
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
            with urlopen(f"http://127.0.0.1:{port}/props",timeout=10) as f2:props=json.load(f2)
            need(props["model_path"]==str(model),"loaded model");m.save(dest/"props.json",props)
            with j.open("x",encoding="utf-8") as out:
                for i,x in enumerate(rows):
                    need(child.poll() is None,"server exit")
                    q=proto.body(x["prompt_ids"],640)
                    rec=proto.request_once(port,q,log,180,dest/f"request-{i:03d}");v=rec["verified"]
                    need(rec["response"]["model"] in (str(model),props.get("model_alias")),"response model")
                    row=dict(id=x["id"],direction=x["direction"],split=x["split"],text=v["text"],finish=v["finish"],tokens=v["tokens"],raw_tokens=v["raw_tokens"],timings=v["timings"],request_sha256=rec["request_sha256"],response_sha256=rec["response_sha256"],server_log_sha256=rec["server_log_sha256"],model_sha256=old["actual_model_sha256"])
                    out.write(json.dumps(row,ensure_ascii=False)+"\n");out.flush();os.fsync(out.fileno())
                    print(json.dumps({"i":i+1,"id":row["id"],"direction":row["direction"],"finish":row["finish"],"tokens":len(row["tokens"])}),flush=True)
            result={"status":"COMPLETE_K128_ALT_TEACHER_AND_DEV_RESEARCH","rows":90,"dev":42,"train":48,"journal_sha256":m.file_sha(j),"panel_sha256":sha(dest/"panel.json"),"seconds":time.monotonic()-started,"limitations":"F16 mixed CPU/GPU greedy, teacher translations only, no routing/logits trace or formal quality claim"}
            m.save(dest/"complete.json",result);print(json.dumps(result),flush=True)
        except BaseException as e:
            m.save(dest/"failed.json",{"error":type(e).__name__+":"+str(e),"journal_exists":j.exists()});raise
        finally:
            child.terminate()
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
if __name__=="__main__":main()
