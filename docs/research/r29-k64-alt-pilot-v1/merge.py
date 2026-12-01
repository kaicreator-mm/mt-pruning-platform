"""R29 bounded research exporter: stream original HF K64 slice + LoRA merge.
No GGUF conversion here; NF4->original-base transfer must be measured, not assumed.
"""
import argparse, hashlib, importlib.util, json, math, pathlib, shutil, struct
P=pathlib.Path
BASE_SHA="277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4"
MASK_SHA="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3"
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    return h.hexdigest()
def mapping():
    out={}
    for l in range(48):
        h=f"model.layers.{l}"
        for a in ("q","k","v","o"):
            out[f"blocks.{l}.{a}"]=f"{h}.self_attn.{a}_proj.weight"
        for a in ("gate","up","down"):
            sub="mlp.shared_mlp" if l else "mlp"
            stem="mlp.shared" if l else "mlp"
            out[f"blocks.{l}.{stem}.{a}"]=f"{h}.{sub}.{a}_proj.weight"
    need(len(out)==len(set(out.values()))==336,"adapter mapping")
    return out
def selftest():
    m=mapping()
    need(m["blocks.0.mlp.gate"]=="model.layers.0.mlp.gate_proj.weight","dense")
    need(m["blocks.47.mlp.shared.down"]=="model.layers.47.mlp.shared_mlp.down_proj.weight","shared")
    need(m["blocks.7.q"]=="model.layers.7.self_attn.q_proj.weight","attention")
    need(all(".experts." not in v and ".router." not in v for v in m.values()),"frozen routed")
    print("PASS_MAPPING_336_MATRICES_672_ADAPTERS")
def run(a):
    import torch
    need(sha(a.checkpoint)==a.checkpoint_sha256,"checkpoint hash")
    need(sha(a.data_receipt)==a.data_sha256,"training data hash")
    spec=importlib.util.spec_from_file_location("slice",a.slicer); sl=importlib.util.module_from_spec(spec);spec.loader.exec_module(sl)
    mask=json.loads(a.mask.read_text());mask=mask.get("kept",mask)
    need(hashlib.sha256(sl.canon(mask)).hexdigest()==MASK_SHA,"K64 robust mask")
    need(sha(a.source/"config.json")=="1212e1c3d7e015085d58b14060130e966e94f143218ffcaedf660d8769b51aae","source config")
    need(sha(a.source/"model.safetensors.index.json")=="b3313713c3788dc4d52f515ea8de5e63e5b05d3001883c152e4e3a18fe3b70c4","source index")
    state=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    need(state["schema"]==1 and state["step"]==24 and state["base"]==BASE_SHA and state["data"]==a.data_sha256,"completed pilot identity")
    ad=state["adapters"];m=mapping()
    need(set(ad)=={k+s for k in m for s in (".A",".B")},"exact adapter inventory")
    need(sum(t.numel() for t in ad.values())==10076160,"adapter parameter count")
    for t in ad.values():need(t.dtype==torch.float32 and torch.isfinite(t).all().item(),"finite FP32 adapters")
    rev={v:k for k,v in m.items()};cfg,shards=sl.plan(a.source,mask)
    need(cfg["num_experts"]==64,"K64")
    need(sum(len(rs) for _,rs in shards)==9649,"tensor inventory")
    size=sum(n for _,rs in shards for _,_,_,ranges in rs for _,n in ranges)
    need(not a.output.exists() and shutil.disk_usage(a.output.parent).free>size+4*2**30,"fresh path/disk")
    need({n for _,rs in shards for n,_,_,_ in rs if n in rev}==set(rev),"mapped targets present")
    a.output.mkdir();files={};idx={};merged={};torch.set_num_threads(a.threads)
    for j,(src,rs) in enumerate(shards,1):
        name=f"model-{j:05d}-of-{len(shards):05d}.safetensors";h={"__metadata__":{"format":"pt"}};offset=0
        for k,dtype,shape,ranges in rs:
            n=sum(n for _,n in ranges)
            if k in rev:
                need(dtype in ("BF16","F16") and len(shape)==2 and len(ranges)==1,"merge target format")
                A,B=ad[rev[k]+".A"],ad[rev[k]+".B"]
                need(list(A.shape)==[8,shape[1]] and list(B.shape)==[shape[0],8],"adapter shape")
                dtype="F16"
            h[k]=dict(dtype=dtype,shape=shape,data_offsets=[offset,offset+n]);offset+=n;idx[k]=name
        raw=sl.canon(h);raw+=b" "*((-len(raw))%8);target=a.output/name
        with src.open("rb") as i,target.open("xb") as o:
            o.write(struct.pack("<Q",len(raw)));o.write(raw)
            for k,dtype,shape,ranges in rs:
                if k in rev:
                    off,n=ranges[0];i.seek(off);buf=bytearray(i.read(n));need(len(buf)==n,"source truncated")
                    w=torch.frombuffer(buf,dtype=torch.bfloat16 if dtype=="BF16" else torch.float16).reshape(shape).to(torch.float16)
                    A,B=ad[rev[k]+".A"],ad[rev[k]+".B"]
                    delta=(B@A)*2.0
                    value=(w.float()+delta).to(torch.float16).contiguous()
                    need(torch.isfinite(value).all().item(),"finite merged")
                    payload=value.numpy().tobytes();need(len(payload)==n,"merged byte count");o.write(payload)
                    merged[k]={"delta_l2":float(delta.norm()),"changed":int((value!=w).sum()),"elements":w.numel(),"payload_sha256":hashlib.sha256(payload).hexdigest()}
                else:
                    for off,n in ranges:
                        i.seek(off)
                        while n:
                            b=i.read(min(n,8<<20));need(bool(b),"source truncated");o.write(b);n-=len(b)
        actual=sl.header(target);need(set(actual)==set(h)-{"__metadata__"},"header")
        with src.open("rb") as i,target.open("rb") as o:
            for k,_,_,ranges in rs:
                o.seek(actual[k][2])
                if k in merged:
                    payload=o.read(actual[k][3]);need(hashlib.sha256(payload).hexdigest()==merged[k]["payload_sha256"],"merged reread")
                else:
                    for off,n in ranges:
                        i.seek(off)
                        while n:
                            ksize=min(n,8<<20);need(i.read(ksize)==o.read(ksize),"frozen tensor byte equality");n-=ksize
        files[name]=sha(target)
        print("SHARD",j,len(shards),files[name],flush=True)
    need(len(merged)==336 and any(x["changed"]>0 for x in merged.values()),"nonempty merge")
    (a.output/"config.json").write_bytes(sl.canon(cfg)+b"\n")
    (a.output/"model.safetensors.index.json").write_bytes(sl.canon(dict(metadata={"total_size":size},weight_map=idx))+b"\n")
    for p in a.source.iterdir():
        if p.is_file() and (p.name.startswith("tokenizer") or p.name in ("special_tokens_map.json","chat_template.jinja","generation_config.json","README.md","LICENSE","LICENSE.txt","NOTICE")):shutil.copyfile(p,a.output/p.name)
    receipt={"status":"MERGED_HF_RESEARCH_NOT_NATIVE_QUALIFIED","checkpoint_sha256":a.checkpoint_sha256,"data_sha256":a.data_sha256,"mask_sha256":MASK_SHA,"tensors":len(idx),"merged_tensors":len(merged),"frozen_byte_verified_tensors":len(idx)-len(merged),"files":files,"merge_stats":merged,"limitations":"FP16 source-base LoRA merge (B@A)*2, not exact NF4 trained-base reconstruction; native conversion and before/after translation untested"}
    (a.output/"merge-receipt.json").write_bytes(sl.canon(receipt)+b"\n")
    print("COMPLETE",sha(a.output/"merge-receipt.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    for n in ("source","mask","slicer","checkpoint","data-receipt","output"):p.add_argument("--"+n,type=P)
    p.add_argument("--checkpoint-sha256");p.add_argument("--data-sha256");p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    if a.self_test:selftest()
    else:run(a)

