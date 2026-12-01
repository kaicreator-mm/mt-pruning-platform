"""Merge a v3 K64 LoRA checkpoint into the exact robust64 F16 GGUF.
Generalization of reviewed-v2/merge.py: any v3 checkpoint (schema 2), same
336 attention/dense/shared targets, same HF source-equality proof and byte
range copy. Follow with mixed-precision quantization (mp-rules.txt), never
plain Q4_K_M: re-quantizing the targets erases the update (q4-delta.py).
"""
import contextlib,hashlib,json,pathlib,shutil,sys
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning")
SRC=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
VARIANTS={"k64":dict(base=R/"r28-candidates/robust64-f16.gguf",pin="b6e7a8985534f6434e100459bf499235f8234a83b7d6cfc3489fdcf6c559e6bb",mask=R/"r28-mask-design/out/mask-robust64.json",mask_sha="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3",experts=64),
          "k96":dict(base=R/"r28-candidates/swap8-96-f16.gguf",pin="bc5291e2380ef097bda3502b822e423e1036c2d608e51b7852c0a28b71851a19",mask=R/"r28-mask-design/out/mask-swap8-96.json",mask_sha="276edf4fcc6287251161b55776fcebcf512e835d924a38b2188d782c54dc7aa4",experts=96)}
MASK="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3"
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()
def pairs():
    out=[]
    for l in range(48):
        b=f"blocks.{l}";h=f"model.layers.{l}";g=f"blk.{l}"
        for a,gn in (("q","attn_q"),("k","attn_k"),("v","attn_v"),("o","attn_output")):
            out.append((f"{b}.{a}",f"{h}.self_attn.{a}_proj.weight",f"{g}.{gn}.weight"))
        for a in ("gate","up","down"):
            out.append((f"{b}.mlp"+(".shared" if l else "")+f".{a}",f"{h}.mlp"+(".shared_mlp" if l else "")+f".{a}_proj.weight",f"{g}.ffn_{a}"+("_shexp" if l else "")+".weight"))
    need(len(out)==336 and all(len(set(x[i] for x in out))==336 for i in range(3)),"mapping")
    return out
def main(arm,checkpoint,checkpoint_sha,variant):
    global BASE,PIN,MASK
    ck=P(checkpoint);OUT=R/"r30-distill-v3/delivery"/arm
    V=VARIANTS[variant];BASE=V["base"];PIN=V["pin"];MASK=V["mask_sha"]
    need(arm.replace("-","").isalnum() and arm.startswith("r30-"),"arm name")
    lease=json.loads((P.home()/".cache/v100-shared-lease/lease.json").read_text())
    need(lease["project"]=="mt-pruning-platform" and lease["batch"]=="r30-merge-"+arm and lease["unit"]==lease["batch"] and lease["kind"]=="cpu","lease")
    need(sha(ck)==checkpoint_sha,"checkpoint digest")
    import torch
    from safetensors import safe_open
    sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"))
    import gguf
    torch.set_num_threads(4)
    need(sha(SRC/"config.json")=="1212e1c3d7e015085d58b14060130e966e94f143218ffcaedf660d8769b51aae","config")
    need(sha(SRC/"model.safetensors.index.json")=="b3313713c3788dc4d52f515ea8de5e63e5b05d3001883c152e4e3a18fe3b70c4","index")
    mask=json.loads(V["mask"].read_text());mask=mask.get("kept",mask)
    need(hashlib.sha256(json.dumps(mask,sort_keys=True,separators=(",",":")).encode()).hexdigest()==MASK,"mask")
    need(sha(BASE)==PIN,"exact admitted F16 GGUF")
    state=torch.load(ck,map_location="cpu",weights_only=True)
    need(state["schema"]==2 and state["base"]=="277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4","checkpoint identity")
    ad=state["adapters"];mapping=pairs()
    need(set(ad)=={k+s for k,_,_ in mapping for s in (".A",".B")},"adapter inventory")
    need(sum(x.numel() for x in ad.values())==10076160,"adapter parameter count")
    reader=gguf.GGUFReader(BASE);ts={t.name:t for t in reader.tensors}
    need(len(ts)==len(reader.tensors)==766,"GGUF inventory")
    need(sys.byteorder=="little" and reader.byte_order=="I","GGUF native byte order")
    for k,v in (("hy_v3.expert_count",V["experts"]),("hy_v3.expert_used_count",8),("hy_v3.block_count",48)):
        f=reader.get_field(k);need(f is not None and int(f.parts[f.data[0]][0])==v,k)
    idx=json.loads((SRC/"model.safetensors.index.json").read_text())["weight_map"]
    need(not OUT.exists(),"fresh output");OUT.parent.mkdir(parents=True,exist_ok=True)
    need(shutil.disk_usage(OUT.parent).free>BASE.stat().st_size+24*2**30,"output disk")
    OUT.mkdir(mode=0o700);target=OUT/"k64-f16.gguf"
    records=[];scratch=OUT/"patches.bin"
    with contextlib.ExitStack() as stack,scratch.open("xb") as p:
        opened={};rel=[]
        for j,(key,hf,gg) in enumerate(mapping):
            t=ts[gg];need(t.tensor_type==gguf.GGMLQuantizationType.F16,"F16 target "+gg)
            shard=idx[hf]
            if shard not in opened:opened[shard]=stack.enter_context(safe_open(str(SRC/shard),framework="pt",device="cpu"))
            w=opened[shard].get_tensor(hf).to(torch.float16).contiguous()
            A,B=ad[key+".A"],ad[key+".B"]
            need(A.dtype==B.dtype==torch.float32 and list(A.shape)==[8,w.shape[1]] and list(B.shape)==[w.shape[0],8],"shape "+key)
            need(tuple(t.data.shape)==tuple(w.shape) and t.n_bytes==w.numel()*2,"GGUF target shape "+gg)
            need(t.data.tobytes()==w.numpy().tobytes(),"source equality "+gg)
            delta=(B@A)*2;z=(w.float()+delta).to(torch.float16).contiguous()
            need(torch.isfinite(z).all().item(),"finite merged")
            payload=z.numpy().tobytes();off=p.tell();p.write(payload)
            records.append(dict(name=gg,hf=hf,offset=int(t.data_offset),length=len(payload),scratch_offset=off,changed=int((z!=w).sum()),elements=w.numel(),lora_rms=float(delta.square().mean().sqrt()),weight_rms=float(w.float().square().mean().sqrt()),sha256=hashlib.sha256(payload).hexdigest()))
            if j%48==47:print("TARGETS_VERIFIED",j+1,flush=True)
    records.sort(key=lambda x:x["offset"]);need(any(r["changed"]>0 for r in records),"no actual delta")
    digest=hashlib.sha256();base_digest=hashlib.sha256()
    with BASE.open("rb") as i,scratch.open("rb") as p,target.open("xb") as o:
        def copy(n,replace=None):
            while n:
                k=min(n,8<<20);b=i.read(k);need(len(b)==k,"source read");base_digest.update(b)
                a=b if replace is None else p.read(k)
                need(len(a)==k,"patch read");o.write(a);digest.update(a);n-=k
        for rec in records:
            need(rec["offset"]>=i.tell(),"nonoverlap");copy(rec["offset"]-i.tell())
            p.seek(rec["scratch_offset"]);copy(rec["length"],True)
        copy(BASE.stat().st_size-i.tell())
    need(base_digest.hexdigest()==PIN and sha(target)==digest.hexdigest(),"file digest reread")
    out_reader=gguf.GGUFReader(target);ot={t.name:t for t in out_reader.tensors}
    need(set(ot)==set(ts),"same tensor inventory")
    for rec in records:
        need(hashlib.sha256(ot[rec["name"]].data.tobytes()).hexdigest()==rec["sha256"],"merged payload reread")
    scratch.unlink()
    n=sum(r["elements"] for r in records);sl=sum(r["lora_rms"]**2*r["elements"] for r in records);sw=sum(r["weight_rms"]**2*r["elements"] for r in records)
    result={"status":"COMPLETE_DIRECT_F16_MERGE_V3_RESEARCH","variant":variant,"mask_sha256":MASK,"source_gguf_sha256":PIN,"checkpoint":str(ck),"checkpoint_sha256":checkpoint_sha,"checkpoint_step":state["step"],"arm":arm,"output":str(target),"output_sha256":digest.hexdigest(),"tensors":len(ts),"merged":len(records),"untouched":len(ts)-len(records),"lora_rel_rms":(sl/sw)**.5,"metadata_and_non_target_ranges_preserved":True,"all_target_source_hf_f16_bytes_verified":True,"merge_stats":records,"limitations":"F16 merge only; deploy via mixed-precision quantization (mp-rules.txt). Not a translation-quality claim."}
    (OUT/"merge-receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    print("COMPLETE",digest.hexdigest(),sha(OUT/"merge-receipt.json"),"lora_rel_rms",(sl/sw)**.5,flush=True)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--arm",required=True);p.add_argument("--checkpoint",required=True);p.add_argument("--checkpoint-sha",required=True);p.add_argument("--variant",choices=["k64","k96"],default="k64");a=p.parse_args();main(a.arm,a.checkpoint,a.checkpoint_sha,a.variant)
