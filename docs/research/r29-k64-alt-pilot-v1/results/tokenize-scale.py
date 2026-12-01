"""Tokenize preselected ALT scale candidates, preserve train/dev group separation.
No training; deterministic capped direction balance, pinned local template.
"""
import hashlib,json,pathlib,sys,collections,random
from transformers import AutoTokenizer
P=pathlib.Path
D=P("/home/cc/.cache/mt-pruning/r29-alt-scale-v1")
S=P("/home/cc/.cache/mt-pruning/hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06")
sys.path.insert(0,"/home/cc/mt-pruning-platform")
from mtpruning.corpus import build_prompt
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
CAP={"train":dict(zip(DIRS,(160,160,40,40,40,40))),"dev":dict.fromkeys(DIRS,8)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(ok,msg):
    if not ok:raise ValueError(msg)
def main():
    r=json.loads((D/"raw-receipt.json").read_text())
    need(sha(D/"raw-receipt.json")=="cbea3ee6e98770a9b793fd486f897c75349212921c0c6167a5b7a1c8c87ce47d","raw manifest")
    t=AutoTokenizer.from_pretrained(str(S),local_files_only=True)
    need(sha(S/"tokenizer.json")=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7","tokenizer")
    need(sha(S/"chat_template.jinja")=="53e11a67caa40e918de4930d836829024973da39b357cec4f4bf5aa2da96717f","template")
    need(t.eos_token_id==120025,"eos")
    rng=random.Random(130);report={};out={}
    for split in ("dev","train"):
        p=D/(split+".jsonl");need(sha(p)==r["splits"][split]["sha256"],"raw digest")
        rows=[json.loads(x) for x in p.read_text().splitlines()]
        selected=[];counts=collections.Counter();rejected=collections.Counter();eligible=collections.Counter()
        for row in rows:
            a,b=row["direction"].split("-");prompt,_=build_prompt(a,b,row["source"])
            msgs=[{"role":"user","content":prompt}]
            prefix=t.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,return_dict=True)["input_ids"]
            full=t.apply_chat_template(msgs+[{"role":"assistant","content":row["target"]}],tokenize=True,add_generation_prompt=False,return_dict=True)["input_ids"]
            if full[:len(prefix)]!=prefix:rejected["prefix"]+=1;continue
            if full[-1]!=120025:full=full+[120025]
            limit=256 if split=="train" else 512
            if not (5<=len(full)-len(prefix)<=256 and len(full)<=limit):rejected["length"]+=1;continue
            if any(x in t.all_special_ids for x in full[len(prefix):-1]):rejected["special"]+=1;continue
            direction=row["direction"];eligible[direction]+=1
            if counts[direction]>=CAP[split][direction]:continue
            selected.append(dict(id=row["id"],article=row["article"],direction=direction,input_ids=full,response_start=len(prefix)))
            counts[direction]+=1
        rng.shuffle(selected);out[split]=selected
        report[split]=dict(selected=dict(counts),eligible=dict(eligible),rejected=dict(rejected),rows=len(selected),max_tokens=max(len(x["input_ids"]) for x in selected),target_tokens=sum(len(x["input_ids"])-x["response_start"] for x in selected))
    need(not ({x["article"] for x in out["train"]}&{x["article"] for x in out["dev"]}),"split articles")
    old=[json.loads(x) for x in (D/"pilot.jsonl").read_text().splitlines()]
    need(not ({x["article"] for x in old}&{x["article"] for v in out.values() for x in v}),"pilot isolation")
    status="SCALE_TOKENIZED_RESEARCH_CANDIDATE" if all(report[k]["selected"]==CAP[k] for k in CAP) else "SCALE_TOKENIZED_COUNTS_REQUIRE_ADJUSTMENT"
    for split,rows in out.items():
        p=D/(split+".tokens.jsonl")
        with p.open("x") as f:
            for x in rows:f.write(json.dumps(x,separators=(",",":"))+"\n")
        report[split]["sha256"]=sha(p)
    result=dict(status=status,raw_receipt_sha256=sha(D/"raw-receipt.json"),tokenizer_sha256=sha(S/"tokenizer.json"),template_sha256=sha(S/"chat_template.jinja"),seed=130,counts=report,limits="Selected ALT news data only; no formal holdout access. No claim of pretraining contamination absence.")
    with (D/"token-receipt.json").open("x") as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()

