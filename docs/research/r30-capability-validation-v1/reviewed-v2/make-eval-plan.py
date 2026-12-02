"""Build an evaluate-models.py plan: hash candidates, pin panel and runtime.
Usage: python -I -B make-eval-plan.py <out.json> <run_root_name> <panel.json> --note TEXT --model name=path[,n_cpu_moe=N][,ctx=N][,env=K=V;K=V][,req=repeat_penalty=1.1|repeat_last_n=64] ...
"""
import argparse,hashlib,json,pathlib,struct
R=pathlib.Path("/home/cc/.cache/mt-pruning")
BINARY=R/"r28-flex/build/bin/llama-server"   # pinned flex build used by every R28-R30 native wave (patches default-off)
RUNTIME_PIN=R/"r29-alt-pilot-v1/delivery/native156-plan.json"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()
def main(a):
    panel=pathlib.Path(a.panel);pr=panel.read_bytes();rows=json.loads(pr)["rows"]
    runtime=json.loads(RUNTIME_PIN.read_text())["runtime_hashes"]
    models=[]
    for spec in a.model:
        name,rest=spec.split("=",1);path,_,opts=rest.partition(",");kv=dict(x.split("=",1) for x in opts.split(";") if x)
        p=pathlib.Path(path);st=p.stat()
        env=dict(x.split("=",1) for x in kv.get("env","").split(";") if x)
        req={}
        for item in kv.get("req","").split("|"):   # inner separator is | (";" separates model options)
            if item:
                k,v=item.split("=",1)
                # the pinned validator requires exact equality with the server-reported value, and the
                # server stores sampler parameters as float32: send the float32-rounded double
                req[k]=int(v) if "." not in v else float(struct.unpack("f",struct.pack("f",float(v)))[0])
        models.append(dict(name=name,path=str(p),sha256=sha(p),bytes=st.st_size,binary=str(BINARY),n_cpu_moe=int(kv.get("n_cpu_moe","0")),ctx=int(kv.get("ctx","2048")),batch=int(kv.get("batch","512")),extra_args=[x for x in kv.get("extra","").split(";") if x],env=env,request=req))
    nd=len({r["direction"] for r in rows})   # one determinism witness per direction present
    plan=dict(scope="R30_GENERIC_PANEL_RESEARCH",run_root=str(R/a.run),panel=str(panel),panel_sha256=hashlib.sha256(pr).hexdigest(),rows=len(rows),models=models,max_requests=(len(rows)+nd)*len(models),runtime_hashes=runtime,note=a.note,limitations=a.limitations)
    with pathlib.Path(a.out).open("x") as f:json.dump(plan,f,indent=1)
    print(json.dumps(dict(plan=a.out,plan_sha256=sha(pathlib.Path(a.out)),run=a.run,rows=len(rows),max_requests=plan["max_requests"],models=[(m["name"],m["sha256"][:12],m["n_cpu_moe"]) for m in models])))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out");p.add_argument("run");p.add_argument("panel");p.add_argument("--model",action="append",required=True);p.add_argument("--note",default="");p.add_argument("--limitations",default="Automatic chrF++ vs panel references, cross-model agreement and heuristic flags only; greedy decoding; exposed research panels; not a formal quality acceptance.")
    main(p.parse_args())
