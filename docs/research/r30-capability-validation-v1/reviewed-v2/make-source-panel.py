"""Small representative panel from the staged 1000 three-teacher source rows
(evaluation prompts only; external teacher outputs stay isolated and unread).
Evenly spaced selection by sorted id within each requested direction.
Usage: python -I -B make-source-panel.py <out.json> <per_direction> <dir1,dir2,...>
"""
import hashlib,json,pathlib,sys
P=pathlib.Path;R=P("/home/cc/.cache/mt-pruning");S=P("/home/cc/.cache/mt-pruning/r30-source-panel-v1/sources.jsonl")
PIN="871e4a579e02162d7bfa3a217f6be7c1e15c2cf5fb5ce0318c9269111527f07b"
def need(v,m):
    if not v:raise ValueError(m)
def main(out,per,dirs):
    from transformers import AutoTokenizer
    raw=S.read_bytes();need(hashlib.sha256(raw).hexdigest()==PIN,"source panel pin")
    src=[json.loads(x) for x in raw.decode().splitlines()];rows=[]
    sys.path.insert(0,"/home/cc/mt-pruning-platform")
    from mtpruning.corpus import build_prompt
    M=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
    tok=AutoTokenizer.from_pretrained(str(M),local_files_only=True,trust_remote_code=False)
    for d in dirs.split(","):
        cand=sorted((x for x in src if x["direction"]==d),key=lambda x:x["id"]);step=len(cand)/per
        for j in range(per):
            x=cand[min(len(cand)-1,int(j*step))];a,b=d.split("-");p,_=build_prompt(a,b,x["source"])
            ids=tok.apply_chat_template([{"role":"user","content":p}],add_generation_prompt=True,return_dict=True,return_tensors="pt")["input_ids"][0].tolist()
            need(0<len(ids)<=1408 and all(type(i) is int and 0<=i<120832 for i in ids),"prompt")
            rows.append(dict(id="sp:"+x["id"],group=x["group_id"],direction=d,split="source_panel",source=x["source"],reference="",prompt_ids=ids))
    b=json.dumps(dict(status="THREE_TEACHER_SOURCE_PANEL_PROMPTS_ONLY_NO_REFERENCE",source=str(S),source_sha256=PIN,license="synthetic sources, provenance/license unconfirmed: evaluation prompts only, never training; external teacher outputs not read",rows=rows),ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
    with P(out).open("xb") as f:f.write(b)
    print(json.dumps(dict(out=out,sha256=hashlib.sha256(b).hexdigest(),rows=len(rows))))
if __name__=="__main__":main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
