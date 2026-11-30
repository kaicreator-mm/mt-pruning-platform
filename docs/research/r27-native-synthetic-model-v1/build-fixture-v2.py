"""Only the pinned random-weight tiny fixture; never loads real weights."""
import json,hashlib,importlib.util,pathlib,struct,math
P=pathlib.Path;R=P.home()/".cache/mt-pruning";D=R/"r27-native-synthetic-model-v2"
src=D/"full.gguf";slicer=P.home()/"mt-pruning-r25-pilot/docs/research/r20-p13-direct-gguf-slice.py"
def sha(b):return hashlib.sha256(b).hexdigest()
assert src.stat().st_size<128*1024*1024 and sha(src.read_bytes())=="c42ca8ef6940f4c5a90e6b79d7c003a4f7adfe355bac7e8486c49e62d1660b46"
assert sha(slicer.read_bytes())=="7ad4ad5049c0112f96f8984b57547254c4974dab29e1739fe27d5530b2ec176f"
spec=importlib.util.spec_from_file_location("slicer",slicer);s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
# Force a non-vacuous synthetic witness by excluding one previously selected
# expert for the first row on each backend; fill removals in ascending ID order.
prior=R/"r27-native-synthetic-model-v1";mask={}
for layer in (1,2):
 removed=set()
 for backend in ("cpu","gpu"):
  x=next(r for r in map(json.loads,(prior/("full-"+backend+".jsonl")).read_text().splitlines()) if r.get("step")==0 and r.get("name")=="ffn_moe_topk-"+str(layer))
  removed.add(int(x["values"][0]))
 for i in range(128):
  if len(removed)==32:break
  removed.add(i)
 mask[str(layer)]=sorted(set(range(128))-removed)
assert set(mask)=={"1","2"} and all(len(v)==96 and v==sorted(set(v)) for v in mask.values())
h=s.parse(src);s.profile(h,128,3,64,32,8)
art=s.write_new(src,D/"compact.gguf",mask,s.sha_file(src),s.canon(mask),2<<30,layers=3,hidden=64,width=32)
raw=src.read_bytes();mut=bytearray(raw);changed=[]
for t in h["tensors"]:
 if t["name"].endswith(".exp_probs_b"):
  l=t["name"].split(".")[1];assert t["type"]==0 and t["dims"]==(128,)
  for i in range(128):
   off=h["start"]+t["off"]+i*4;v=struct.unpack_from("<f",raw,off)[0];assert math.isfinite(v)
   if i not in mask[l]:struct.pack_into("<f",mut,off,-math.inf);changed.append(off)
assert len(changed)==64
with (D/"masked.gguf").open("xb") as f:f.write(mut)
for off in changed:
 assert struct.unpack_from("<f",mut,off)[0]==-math.inf;mut[off:off+4]=raw[off:off+4]
assert mut==raw
report=dict(status="SYNTHETIC_FIXTURE_ONLY",full_sha256=s.sha_file(src),masked_sha256=s.sha_file(D/"masked.gguf"),compact=art,mask=mask,changed_bias_scalars=len(changed),all_other_bytes_equal=True)
with (D/"fixture.json").open("x") as f:json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
print({k:v for k,v in report.items() if k not in ("mask","compact")},flush=True)
