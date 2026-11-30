"""Flex runtime equivalence + knob probe. Runs the flex llama-server under 3 env settings on
a 12-row subset of the frozen panel (2 groups x 6 directions), compares run A (no knobs)
byte-for-byte with the pinned build's captured outputs, and reports log evidence + timing
for B (fixed k=6) and C (adaptive 0.90). Read-only on models; writes only under probe_dir.
Usage (stdin): python -I -B - <flex_bin_dir> <model> <pinned_run_dir> <probe_dir>
"""
import json,os,socket,subprocess,sys,time,pathlib,re
P=pathlib.Path
flex_bin,model,pinned,probe_dir=P(sys.argv[1]),sys.argv[2],P(sys.argv[3]),P(sys.argv[4]);probe_dir.mkdir(parents=True,exist_ok=False)
R20=P("/home/cc/.cache/mt-pruning/r20-r1")
panel=json.loads(P("/opt/mt-pruning/r27-direct-dev156-v1/panel.json").read_bytes())
rows=[r for r in panel["rows"] if r["group"] in ("dev-331","dev-703")]
pin={x["id"]:x for x in map(json.loads,(pinned/"runs.jsonl").read_bytes().splitlines())}
def body(ids):return {"prompt":ids,"stream":False,"temperature":0.0,"top_k":1,"top_p":1.0,"min_p":0.0,"seed":0,"n_predict":640,"cache_prompt":False,"return_tokens":True,"stop":[],"ignore_eos":False,"repeat_last_n":0,"repeat_penalty":1.0,"frequency_penalty":0.0,"presence_penalty":0.0,"dynatemp_range":0.0,"dry_multiplier":0.0,"mirostat":0,"xtc_probability":0.0}
def run(label,binary,extra_env):
 from urllib.request import urlopen,Request
 with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
 cmd=[str(binary/"llama-server"),"--model",model,"--n-gpu-layers","99","--n-cpu-moe","0","--ctx-size","2048","--batch-size","512","--threads","16","--parallel","1","--cache-type-k","f16","--cache-type-v","f16","--no-warmup","--host","127.0.0.1","--port",str(port),"--log-verbosity","2147483647","--temp","0","--top-k","1","--top-p","1","--seed","0","--n-predict","640"]
 env=dict(os.environ,HOME="/home/cc",PATH=str(binary)+":/usr/bin:/bin",LANG="C.UTF-8",CUDA_VISIBLE_DEVICES="0",LD_LIBRARY_PATH=str(binary)+":/home/cc/.cache/mt-pruning/r20-r1/conda/lib",NO_PROXY="127.0.0.1,localhost",**extra_env)
 log=probe_dir/(label+".log");t0=time.time();out=dict(label=label,env=extra_env,rows=[])
 with log.open("xb") as f:
  ch=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  try:
   while time.time()-t0<300:
    if ch.poll() is not None:out["server_exited_early"]=True;break
    try:
     with urlopen(f"http://127.0.0.1:{port}/health",timeout=2) as r:
      if r.status==200:break
    except Exception:pass
    time.sleep(.25)
   out["load_s"]=round(time.time()-t0,2)
   if ch.poll() is None:
    for r in rows:
     b=body(r["prompt_ids"]);t=time.time()
     with urlopen(Request(f"http://127.0.0.1:{port}/completion",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"}),timeout=600) as resp:res=json.load(resp)
     tm=res["timings"];ts=res["tokens"]
     out["rows"].append(dict(id=r["id"],text=res["content"].strip(),raw=ts,finish=res["stop_type"],prompt_ms=tm["prompt_ms"],predicted_ms=tm["predicted_ms"],predicted_n=tm["predicted_n"],wall=round(time.time()-t,3)))
  finally:
   ch.terminate()
   try:ch.wait(timeout=15)
   except subprocess.TimeoutExpired:ch.kill();ch.wait(timeout=5)
 text=log.read_text(errors="replace")
 out["log_evidence"]={k:(re.findall(pat,text)[:1]) for k,pat in {"expert_used_cap":r"expert_used_count capped to \d+ by LLAMA_EXPERT_USED_OVERRIDE \(max now \d+\)","adaptive_enabled":r"MoE adaptive-k enabled: [^\n]*","adaptive_graph":r"adaptive-k graph: [^\n]*","gguf_used":r"hy_v3\.expert_used_count\s*=\s*\d+"}.items()}
 out["expert_used_in_graph_shape"]=len(re.findall(r"ffn_moe_topk.*?\[\s*(\d+),",text)) and sorted(set(re.findall(r"ffn_moe_topk[^\n]*\[\s*(\d+),",text)))[:3]
 out["decode_ms_per_tok"]=sum(x["predicted_ms"] for x in out["rows"])/max(1,sum(x["predicted_n"] for x in out["rows"]))
 out["total_s"]=round(time.time()-t0,2)
 return out
A=run("A-flex-default",flex_bin,{})
same=sum(1 for x in A["rows"] if x["raw"]==pin[x["id"]]["raw_tokens"] and x["text"]==pin[x["id"]]["text"])
print("A flex-default vs pinned: identical_rows=%d/%d decode=%.2f ms/tok load=%ss evidence=%s"%(same,len(A["rows"]),A["decode_ms_per_tok"],A["load_s"],A["log_evidence"]))
B=run("B-flex-k6",flex_bin,{"LLAMA_EXPERT_USED_OVERRIDE":"6"})
diffB=sum(1 for x in B["rows"] if x["raw"]!=pin[x["id"]]["raw_tokens"])
print("B flex k=6: rows_differing_from_k8=%d/%d decode=%.2f ms/tok load=%ss evidence=%s"%(diffB,len(B["rows"]),B["decode_ms_per_tok"],B["load_s"],B["log_evidence"]))
C=run("C-flex-adaptive090",flex_bin,{"LLAMA_MOE_MASS_THRESHOLD":"0.90","LLAMA_MOE_MIN_K":"4","LLAMA_MOE_MAX_K":"8"})
diffC=sum(1 for x in C["rows"] if x["raw"]!=A["rows"][[y["id"] for y in A["rows"]].index(x["id"])]["raw"])
print("C flex adaptive0.90 (weights only): rows_differing_from_k8=%d/%d decode=%.2f ms/tok load=%ss evidence=%s"%(diffC,len(C["rows"]),C["decode_ms_per_tok"],C["load_s"],C["log_evidence"]))
(probe_dir/"probe.json").write_text(json.dumps(dict(A=A,B=B,C=C),ensure_ascii=False,indent=1))
