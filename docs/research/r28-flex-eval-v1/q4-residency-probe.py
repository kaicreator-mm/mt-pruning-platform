"""Read-only V100 residency + speed probe for one GGUF under one server profile.
Starts one llama-server, checks health/props/GPU memory, sends N panel requests with
the exact greedy body, records server timings, terminates. No file is written on the
server except the server log under the probe directory. Usage (stdin script):
  python -I -B - <model_path> <n_cpu_moe> <ctx> <n_requests> <probe_dir> [extra server args...]
"""
import json,os,socket,subprocess,sys,time
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.error import HTTPError,URLError
model,n_cpu_moe,ctx,n_req,probe_dir=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),Path(sys.argv[5])
extra=sys.argv[6:]
R20=Path("/home/cc/.cache/mt-pruning/r20-r1");probe_dir.mkdir(parents=True,exist_ok=False)
panel=json.loads(Path("/opt/mt-pruning/r27-direct-dev156-v1/panel.json").read_bytes())
rows=[next(r for r in panel["rows"] if r["direction"]==d and r["group"]==g) for d,g in (("zh-my","dev-331"),("my-zh","dev-331"),("zh-my","dev-703"),("my-en","dev-534"))][:n_req]
with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
cmd=[str(R20/"build/bin/llama-server"),"--model",model,"--n-gpu-layers","99","--n-cpu-moe",n_cpu_moe,"--ctx-size",str(ctx),"--batch-size","512","--threads","16","--parallel","1","--cache-type-k","f16","--cache-type-v","f16","--no-warmup","--host","127.0.0.1","--port",str(port),"--log-verbosity","2147483647","--temp","0","--top-k","1","--top-p","1","--seed","0","--n-predict","640",*extra]
env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",PATH=str(R20/"conda/bin")+":/usr/bin:/bin",LD_LIBRARY_PATH=str(R20/"conda/lib"))
def gpu():return subprocess.check_output(["/usr/bin/nvidia-smi","--query-gpu=memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip()
def post(body):
 with urlopen(Request(f"http://127.0.0.1:{port}/completion",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=600) as r:return json.load(r)
out=dict(model=model,server_command=cmd,gpu_before=gpu(),requests=[])
log=probe_dir/"server.log";t0=time.time()
with log.open("xb") as f:
 child=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 try:
  ready=False
  while time.time()-t0<300:
   if child.poll() is not None:break
   try:
    with urlopen(f"http://127.0.0.1:{port}/health",timeout=2) as r:
     if r.status==200:ready=True;break
   except Exception:pass
   time.sleep(.5)
  out["ready"]=ready;out["load_seconds"]=round(time.time()-t0,2);out["gpu_after_load"]=gpu()
  if ready:
   with urlopen(f"http://127.0.0.1:{port}/props",timeout=10) as r:props=json.load(r)
   out["props"]=dict(model_path=props.get("model_path"),n_ctx_train=props.get("n_ctx_train"),n_expert=props.get("n_expert"),n_expert_used=props.get("n_expert_used"),total_slots=props.get("total_slots"),default_generation_settings=props.get("default_generation_settings",{}).get("n_ctx"))
   for x in rows:
    body={"prompt":x["prompt_ids"],"stream":False,"temperature":0.0,"top_k":1,"top_p":1.0,"min_p":0.0,"seed":0,"n_predict":640,"cache_prompt":False,"return_tokens":True,"stop":[],"ignore_eos":False,"repeat_last_n":0,"repeat_penalty":1.0,"frequency_penalty":0.0,"presence_penalty":0.0,"dynatemp_range":0.0,"dry_multiplier":0.0,"mirostat":0,"xtc_probability":0.0}
    t=time.time();r=post(body);w=time.time()-t
    tm=r.get("timings",{});out["requests"].append(dict(id=x["id"],wall=round(w,3),stop_type=r.get("stop_type"),stop=r.get("stop"),truncated=r.get("truncated"),prompt_n=tm.get("prompt_n"),predicted_n=tm.get("predicted_n"),prompt_ms=tm.get("prompt_ms"),predicted_ms=tm.get("predicted_ms"),text=r.get("content","")[:300]))
  out["gpu_after_requests"]=gpu()
 finally:
  child.terminate()
  try:child.wait(timeout=15)
  except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
out["total_seconds"]=round(time.time()-t0,2);out["gpu_final"]=gpu()
out["log_tail"]=log.read_text(errors="replace").splitlines()[-12:]
(probe_dir/"probe.json").write_text(json.dumps(out,ensure_ascii=False,indent=1))
print(json.dumps(out,ensure_ascii=False,indent=1))
