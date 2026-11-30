"""CPU-path sparse adaptive-k speed probe. F16 model with every MoE layer's experts on the CPU
(--n-cpu-moe 48), so the pinned CPU mul_mat_id/add_id paths skip expert id -1 natively and the
sparse run does strictly less expert work. Three env configs on the same rows; sparse output must
be byte-identical to weights-only. Usage (stdin):
  python -I -B - <bin_dir> <model> <probe_dir> <n_rows> <n_cpu_moe>
"""
import json,os,socket,subprocess,sys,time,pathlib,re
from urllib.request import urlopen,Request
P=pathlib.Path
bin_dir,model,probe_dir,n_rows,ncm=P(sys.argv[1]),sys.argv[2],P(sys.argv[3]),int(sys.argv[4]),sys.argv[5];probe_dir.mkdir(parents=True,exist_ok=False)
panel=json.loads(P("/opt/mt-pruning/r27-direct-dev156-v1/panel.json").read_bytes())
rows=[r for r in panel["rows"] if r["group"]=="dev-331"][:n_rows]
def body(ids):return {"prompt":ids,"stream":False,"temperature":0.0,"top_k":1,"top_p":1.0,"min_p":0.0,"seed":0,"n_predict":640,"cache_prompt":False,"return_tokens":True,"stop":[],"ignore_eos":False,"repeat_last_n":0,"repeat_penalty":1.0,"frequency_penalty":0.0,"presence_penalty":0.0,"dynatemp_range":0.0,"dry_multiplier":0.0,"mirostat":0,"xtc_probability":0.0}
def run(label,extra_env):
 with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
 cmd=[str(bin_dir/"llama-server"),"--model",model,"--n-gpu-layers","99","--n-cpu-moe",ncm,"--ctx-size","2048","--batch-size","512","--threads","16","--parallel","1","--cache-type-k","f16","--cache-type-v","f16","--no-warmup","--host","127.0.0.1","--port",str(port),"--log-verbosity","2147483647","--temp","0","--top-k","1","--top-p","1","--seed","0","--n-predict","640"]
 env=dict(os.environ,HOME="/home/cc",PATH=str(bin_dir)+":/usr/bin:/bin",LANG="C.UTF-8",CUDA_VISIBLE_DEVICES="0",LD_LIBRARY_PATH=str(bin_dir)+":/home/cc/.cache/mt-pruning/r20-r1/conda/lib",NO_PROXY="127.0.0.1,localhost",**extra_env)
 log=probe_dir/(label+".log");t0=time.time();out=dict(label=label,env=extra_env,rows=[])
 with log.open("xb") as f:
  ch=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  try:
   while time.time()-t0<600:
    if ch.poll() is not None:out["server_exited_early"]=True;break
    try:
     with urlopen(f"http://127.0.0.1:{port}/health",timeout=2) as r:
      if r.status==200:break
    except Exception:pass
    time.sleep(.5)
   out["load_s"]=round(time.time()-t0,2)
   if ch.poll() is None:
    for r in rows:
     t=time.time()
     with urlopen(Request(f"http://127.0.0.1:{port}/completion",data=json.dumps(body(r["prompt_ids"])).encode(),headers={"Content-Type":"application/json"}),timeout=1200) as resp:res=json.load(resp)
     tm=res["timings"];out["rows"].append(dict(id=r["id"],raw=res["tokens"],prompt_ms=tm["prompt_ms"],predicted_ms=tm["predicted_ms"],predicted_n=tm["predicted_n"]))
  finally:
   ch.terminate()
   try:ch.wait(timeout=15)
   except subprocess.TimeoutExpired:ch.kill();ch.wait(timeout=5)
 out["decode_ms_per_tok"]=sum(x["predicted_ms"] for x in out["rows"])/max(1,sum(x["predicted_n"] for x in out["rows"]))
 out["prefill_ms_per_tok"]=sum(x["prompt_ms"] for x in out["rows"])/max(1,sum(r["prompt_n"] for r in rows for r in [dict(prompt_n=len(rows[0]["prompt_ids"]))])) if rows else 0
 out["total_decode_s"]=sum(x["predicted_ms"] for x in out["rows"])/1000
 text=log.read_text(errors="replace");out["adaptive_enabled"]=bool(re.search(r"MoE adaptive-k enabled",text))
 return out
T0=run("T0-top8-cpu",{})
T1=run("T1-adp090-weights-cpu",{"LLAMA_MOE_MASS_THRESHOLD":"0.90","LLAMA_MOE_MIN_K":"4","LLAMA_MOE_MAX_K":"8"})
T2=run("T2-adp090-sparse-cpu",{"LLAMA_MOE_MASS_THRESHOLD":"0.90","LLAMA_MOE_MIN_K":"4","LLAMA_MOE_MAX_K":"8","LLAMA_MOE_SPARSE_IDS":"1"})
ids=[r["id"] for r in rows]
def same(X,Y):return sum(1 for a,b in zip(X["rows"],Y["rows"]) if a["raw"]==b["raw"])
print("sparse==weights-only rows: %d/%d (must equal)"%(same(T1,T2),len(rows)))
print("adaptive!=top8 rows (weights-only vs top8): %d/%d"%(len(rows)-same(T0,T1),len(rows)))
for X in (T0,T1,T2):print("%-24s decode=%6.2f ms/tok (%5.1f tok/s) load=%ss adaptive=%s"%(X["label"],X["decode_ms_per_tok"],1000/X["decode_ms_per_tok"],X["load_s"],X["adaptive_enabled"]))
print("speedup sparse vs top8: %.3fx ; weights-only vs top8: %.3fx"%(T0["decode_ms_per_tok"]/T2["decode_ms_per_tok"],T0["decode_ms_per_tok"]/T1["decode_ms_per_tok"]))
(probe_dir/"probe.json").write_text(json.dumps(dict(T0=T0,T1=T1,T2=T2),ensure_ascii=False,indent=1))
