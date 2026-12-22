#!/usr/bin/env python3
"""Decode a frozen exploratory panel and compute paired metrics against the base."""
import argparse, hashlib, json, sys, time, os
from pathlib import Path
H=Path(__file__).resolve().parent; ROOT=H.parents[1]
sys.path.insert(0,str(ROOT/"scripts/r39_r2_admission"))
from fresh_dev_eval import hf, scores, MODEL_SHA, sha, write_new
from shrink_report import compare
RUN=Path(os.environ.get("R39_RUN_DIR", str(Path.home()/".cache/mt-pruning/r39-r2-v25-queue-20261223")))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True); p.add_argument("--adapter",type=Path)
    a=p.parse_args(); prep=RUN/"prepared"; summ=json.loads((prep/"summary.json").read_text())
    if sha(prep/"panel.jsonl")!=summ["files"]["panel.jsonl"]: raise ValueError("panel changed")
    rows=[json.loads(s) for s in (prep/"panel.jsonl").read_text().splitlines()]
    out=RUN/"recovery"/"evaluation"/a.name; out.mkdir(parents=True,exist_ok=False)
    import torch
    from transformers import AutoTokenizer
    model_path=Path(hf.p01_budget.HF["hy-mt3-1.8b"])
    if sha(model_path/"model.safetensors")!=MODEL_SHA: raise ValueError("model changed")
    tok=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True)
    prompts,budget_sha,_=hf.prompts(tok,rows,"hy-mt3-1.8b")
    torch.manual_seed(0)
    model=hf.load("hf18-fp16",adapter=str(a.adapter) if a.adapter else None)
    eos=hf.as_list(model.generation_config.eos_token_id)
    pad=model.generation_config.pad_token_id or tok.pad_token_id or eos[0]
    recs=[]
    with torch.inference_mode():
        for row in prompts:
            ids=torch.tensor([row["prompt_ids"]],dtype=torch.long,device="cuda")
            timer,start=hf.Timer(),time.perf_counter()
            result=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=row["budget"],
                do_sample=False,repetition_penalty=hf.REPEAT_PENALTY,num_beams=1,pad_token_id=pad,streamer=timer)
            wall=time.perf_counter()-start; new=[int(x) for x in result[0,ids.shape[1]:].tolist()]
            finish,end=hf.finish_of(new,row["budget"],eos)
            if timer.first is None: timer.first=timer.last=start
            rec=dict(row,new_tokens=len(new),ids=new,finish=finish,end_token=end,
                text=tok.decode(new,skip_special_tokens=True),prefill_s=timer.first-start,
                decode_s=max(0.0,timer.last-timer.first),wall_s=wall)
            recs.append(scores.score(rec,rec["text_reference"]))
    records=out/"records.json"; write_new(records,recs)
    facts={"panel_sha256":sha(prep/"panel.jsonl"),"budget_sha256":budget_sha,"model_sha256":MODEL_SHA,
           "records_sha256":sha(records),"rows":len(recs),"release_ready":False}
    if a.adapter: facts["adapter_sha256"]={n:sha(a.adapter/n) for n in ("adapter_config.json","adapter_model.safetensors")}
    write_new(out/"receipt.json",facts)
    if a.name!="base":
        base=Path(os.environ["R39_BASE_RECORDS"])
        result=compare(base,records)
        write_new(out/"paired.json",result)
        print(json.dumps({d:{k:result["directions"][d][k] for k in ("rows","sentence_delta","corpus_delta","candidate_digit_flags")} for d in ("my-zh","zh-my")}),flush=True)
    else: print("BASE_COMPLETE",len(recs),flush=True)
if __name__=="__main__": main()
