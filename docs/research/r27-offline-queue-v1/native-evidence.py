"""Native evidence parser; actual CPU placement and library set require independent M1 measurement."""
import pathlib,hashlib,json,re,sys,tempfile
P=pathlib.Path
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def parse(raw,run,contract):
 lines=raw.decode("utf-8").splitlines();need(0<len(lines)<=100000,"native metadata bound")
 header=None;maps={};steps={};buffers={};end=None
 for l in lines:
  fields=l.split("\t");kind=fields.pop(0)
  if kind=="HEADER":
   need(header is None and len(fields)==7,"header");header=list(map(int,fields))
  elif kind=="MAP":
   need(len(fields)==2 and fields[1].startswith("/") and not fields[1].endswith(" (deleted)"),"loaded mapping")
   stage=int(fields[0]);maps.setdefault(stage,set()).add(fields[1])
  elif kind=="STEP":
   need(len(fields)==4,"step metadata");i,pos,n,kv=map(int,fields);need(i not in steps,"duplicate step");steps[i]=(pos,n,kv)
  elif kind=="BUFFER":
   need(len(fields)==3,"buffer metadata");i=int(fields[0]);name,buf=fields[1:];need((i,name) not in buffers,"duplicate buffer");buffers[i,name]=buf
  elif kind=="END":
   need(end is None and len(fields)==2,"end metadata");end=list(map(int,fields))
  else:raise ValueError("unknown native metadata")
 need(header==[contract["vocab"],contract["abi"]["F32"],contract["abi"]["F16"],contract["abi"]["I32"],contract["abi"]["BF16"],run["width"],int(run["observer"])],"native ABI")
 expected={s["step"]:(s["position"],s["tokens"],s["position"]+s["tokens"]-1) for s in run["steps"]}
 need(steps==expected and end==[sum(s["tokens"] for s in run["steps"]),len(steps)],"native coverage/KV")
 need(set(maps)=={-1,*steps} and all(v and v<=set(contract["allowed_loaded_paths"]) for v in maps.values()),"loaded mapping inventory")
 need(set(contract["required_loaded_paths"])<=set().union(*maps.values()),"required loaded libraries")
 if run["observer"]:
  names={f"{tag}-{l}" for l in range(48) for tag in (("ffn_norm",) if l==0 else ("ffn_norm","ffn_moe_logits","ffn_moe_probs","ffn_moe_probs_biased","ffn_moe_topk","ffn_moe_weights_scaled","ffn_moe_out"))}
  need(set(buffers)=={(i,n) for i in steps for n in names} and set(buffers.values())<=set(contract["cpu_buffer_names"]),"actual captured buffer inventory")
 else:need(not buffers,"unexpected observer")
 return dict(status="NATIVE_METADATA_PARSED_NOT_DISPATCH_PROOF",raw_sha256=sha(raw),loaded_paths=sorted(set().union(*maps.values())),buffer_names=sorted(set(buffers.values())),vocab=header[0],steps=len(steps),tokens=end[0])
def selftest():
 r=dict(width=128,observer=False,steps=[dict(step=0,position=0,tokens=1)])
 c=dict(vocab=3,abi=dict(F32=0,F16=1,I32=26,BF16=30),allowed_loaded_paths=["/lib/cpu.so"],required_loaded_paths=["/lib/cpu.so"],cpu_buffer_names=["CPU"])
 b=b"HEADER\t3\t0\t1\t26\t30\t128\t0\nMAP\t-1\t/lib/cpu.so\nMAP\t0\t/lib/cpu.so\nSTEP\t0\t0\t1\t0\nEND\t1\t1\n"
 assert parse(b,r,c)["steps"]==1
 for bad in (b.replace(b"/lib/cpu.so",b"/lib/unknown.so"),b.replace(b"\t1\t0\nEND",b"\t1\t1\nEND"),b.replace(b"HEADER\t3",b"HEADER\t4"),b.replace(b"END\t1\t1\n",b"")):
  try:parse(bad,r,c)
  except ValueError:pass
  else:raise AssertionError("metadata negative")
 print("PASS synthetic runtime metadata inventory and ABI/KV negatives; actual native evidence and dispatch NOT_RUN")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
