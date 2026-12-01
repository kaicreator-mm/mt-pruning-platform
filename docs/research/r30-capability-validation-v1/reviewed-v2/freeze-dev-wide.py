"""Wider public FLORES dev panel (never devtest), same construction as the frozen
R27 direct-dev panel: known-exposure exclusion, text-duplicate skip, fixed SHA256
order keyed "r27-direct-tranche-v1:<line>". The first 12 groups are exactly the
frozen 78-request panel, so wide results stay comparable with R28 evidence.
Usage: python -I -B freeze-dev-wide.py <out.json> <groups>
"""
import pathlib,json,hashlib,unicodedata,sys
from transformers import AutoTokenizer
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning");HOME=P("/home/cc");DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
def sha(b):return hashlib.sha256(b).hexdigest()
def need(x,m):
 if not x:raise ValueError(m)
def norm(s):return " ".join(unicodedata.normalize("NFKC",s).split()).casefold()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def run(out,groups):
 manifests=[R/"run-d01b-r19/corpus/corpus_manifest.json",HOME/"mt-pruning-platform/evidence/d01b/corpus/corpus_manifest.json",HOME/"mt-pruning-platform/evidence/d01b-r19/corpus/corpus_manifest.json"]
 exclude={103,104,142};pins={}
 for f in manifests:
  b=f.read_bytes();x=json.loads(b);pins[str(f)]=sha(b)
  for v in x["indices"].values():exclude.update(v["calibration"])
 need(len(exclude)>=69,"historical known exposure")
 codes={"zh":"zho_Hans","en":"eng_Latn","my":"mya_Mymr"}
 hashes={"zh":"ae677073476a27d6d11db642df5c18b86ca5dfcbbeefeba7d99ec93b7f5bd177","en":"51a25f527fd81f428b6933d85a2f5e5544af92aa82042c7fbf0c4120327fba0a","my":"fb8aeaf0144f1236287645eb8e91733276907448ad50bcd978ff9309d26487b9"}
 texts={}
 for l,c in codes.items():
  b=(R/"data/flores200_dataset/dev"/(c+".dev")).read_bytes();need(sha(b)==hashes[l],"dev source")
  texts[l]=b.decode("utf-8").rstrip("\n").split("\n");need(len(texts[l])==997,"line alignment")
 seen={l:{norm(texts[l][i]) for i in exclude} for l in codes};sel=[]
 for i in sorted(set(range(997))-exclude,key=lambda n:sha(("r27-direct-tranche-v1:"+str(n)).encode())):
  if any(norm(texts[l][i]) in seen[l] for l in codes):continue
  sel.append(i)
  for l in codes:seen[l].add(norm(texts[l][i]))
  if len(sel)==groups:break
 need(len(sel)==groups,"group count")
 need(sel[:12]==[331,871,21,534,703,685,130,78,667,898,924,624],"first 12 groups equal frozen R27 panel")
 model=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
 tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True,trust_remote_code=False)
 sys.path.insert(0,str(HOME/"mt-pruning-platform"))
 from mtpruning.corpus import build_prompt
 source=HOME/"mt-pruning-platform/mtpruning/corpus.py";rows=[]
 for i in sel:
  for d in DIRS:
   a,b=d.split("-");s=texts[a][i];t=texts[b][i];p,_=build_prompt(a,b,s)
   ids=tok.apply_chat_template([{"role":"user","content":p}],add_generation_prompt=True,return_dict=True,return_tensors="pt")["input_ids"][0].tolist()
   need(0<len(ids)<=1408 and all(type(x) is int and 0<=x<120832 for x in ids),"native prompt")
   rows.append(dict(id=f"direct-dev:{d}:{i}",group=f"dev-{i}",line=i,direction=d,split="calibration",flores_split="dev",source=s,reference=t,prompt_ids=ids))
 x=dict(status="WIDE_PUBLIC_FLORES_DEV_PANEL_RESEARCH_NOT_FORMAL",phase="direct-tranche",groups=[f"dev-{i}" for i in sel],rows=rows,source_sha256=hashes,known_exposure_sources=pins,excluded_dev_indices=sorted(exclude),tokenizer_files={p.name:sha(p.read_bytes()) for p in model.iterdir() if p.is_file() and (p.name.startswith("tokenizer") or p.name in ("chat_template.jinja","special_tokens_map.json"))},prompt_source_sha256=sha(source.read_bytes()),selection="fixed SHA256 order r27-direct-tranche-v1; superset of the frozen 12-group panel; exposed dev only, devtest never read",requests_per_model=len(rows)+6)
 with out.open("xb") as f:f.write(canon(x))
 print(json.dumps(dict(panel_sha256=sha(out.read_bytes()),groups=sel,rows=len(rows))))
if __name__=="__main__":run(P(sys.argv[1]),int(sys.argv[2]))
