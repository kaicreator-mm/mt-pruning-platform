"""Merge K64 research LoRA into exact existing robust64 F16 GGUF.
Use HF source equality for all target matrices; preserve every other byte.
"""
import contextlib, hashlib, json, pathlib, shutil, sys, time
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning")
D=R/"r30-k64-distill-v1"
SRC=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
BASE=R/"r28-candidates/robust64-f16.gguf"
CHECK=None
OUT=None
PIN="b6e7a8985534f6434e100459bf499235f8234a83b7d6cfc3489fdcf6c559e6bb"
CP=None
DATA=None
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
def main(arm,receipt_sha,checkpoint_sha):
    global CHECK,OUT,CP,DATA
    need(arm in ("teacher","reference"),"arm")
    CHECK=D/"runs"/("r30-k64-distill-"+arm+"-v1")/"step-12.pt";OUT=D/"delivery"/arm;CP=checkpoint_sha;DATA=receipt_sha
    tr=CHECK.parent/"receipt.json";train=json.loads(tr.read_text());need(train["status"]=="COMPLETE_PILOT_RESEARCH_NLL_ONLY" and train["step"]==12 and train["arm"]==arm and train["lr"]==2e-5 and train["checkpoint_sha256"]==CP and train["data_receipt_sha256"]==DATA,"terminal training provenance")
    manifest=json.loads((D/"data/receipt.json").read_text());need(train["train_sha256"]==manifest["arms"][arm]["sha256"] and train["review_sha256"]==manifest["review_sha256"],"arm provenance")
    OUT.parent.mkdir(exist_ok=True)
    import torch
    from safetensors import safe_open
    sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"))
    import gguf
    torch.set_num_threads(4)
    lease=json.loads((P.home()/".cache/v100-shared-lease/lease.json").read_text())
    need(lease["project"]=="mt-pruning-platform" and lease["batch"]=="r30-k64-merge-"+arm+"-v1" and lease["unit"]==lease["batch"] and lease["kind"]=="cpu","lease")
    need(sha(CHECK)==CP and sha(D/"data/receipt.json")==DATA,"checkpoint and data")
    need(sha(SRC/"config.json")=="1212e1c3d7e015085d58b14060130e966e94f143218ffcaedf660d8769b51aae","config")
    need(sha(SRC/"model.safetensors.index.json")=="b3313713c3788dc4d52f515ea8de5e63e5b05d3001883c152e4e3a18fe3b70c4","index")
    mask=json.loads((R/"r28-mask-design/out/mask-robust64.json").read_text());mask=mask.get("kept",mask)
    need(hashlib.sha256(json.dumps(mask,sort_keys=True,separators=(",",":")).encode()).hexdigest()==MASK,"mask")
    need(sha(BASE)==PIN,"exact admitted F16 GGUF")
    state=torch.load(CHECK,map_location="cpu",weights_only=True)
    need(state["schema"]==1 and state["step"]==12 and state["arm"]==arm and state["lr"]==2e-5 and state["base"]=="277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4" and state["data"]==DATA,"checkpoint identity")
    ad=state["adapters"];mapping=pairs()
    need(set(ad)=={k+s for k,_,_ in mapping for s in (".A",".B")},"adapter inventory")
    need(sum(x.numel() for x in ad.values())==10076160,"adapter parameter count")
    reader=gguf.GGUFReader(BASE);ts={t.name:t for t in reader.tensors}
    need(len(ts)==len(reader.tensors)==766,"GGUF inventory")
    need(sys.byteorder=="little" and reader.byte_order=="I","GGUF native byte order")
    for k,v in (("hy_v3.expert_count",64),("hy_v3.expert_used_count",8),("hy_v3.block_count",48)):
        f=reader.get_field(k);need(f is not None and int(f.parts[f.data[0]][0])==v,k)
    idx=json.loads((SRC/"model.safetensors.index.json").read_text())["weight_map"]
    need(not OUT.exists() and shutil.disk_usage(OUT.parent).free>BASE.stat().st_size+24*2**30,"fresh output disk")
    OUT.mkdir(mode=0o700);target=OUT/"k64-distill-f16.gguf"
    # Precompute every changed payload in a scratch stream, and compare exact source HF->F16 bytes before writing model.
    records=[];scratch=OUT/"patches.bin"
    with contextlib.ExitStack() as stack,scratch.open("xb") as p:
        opened={}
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
            records.append(dict(name=gg,hf=hf,offset=int(t.data_offset),length=len(payload),scratch_offset=off,changed=int((z!=w).sum()),elements=w.numel(),sha256=hashlib.sha256(payload).hexdigest()))
            if j%48==47:print("TARGETS_VERIFIED",j+1,flush=True)
    records.sort(key=lambda x:x["offset"]);need(any(r["changed"]>0 for r in records),"no actual delta")
    # Copy the entire file while changing only recorded F16 ranges; verify both source/output digests in streaming pass.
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
    result={"status":"COMPLETE_DIRECT_F16_MERGE_RESEARCH_ONLY","source_gguf_sha256":PIN,"checkpoint_sha256":CP,"arm":arm,"training_receipt_sha256":sha(tr),"data_sha256":DATA,"mask_sha256":MASK,"output":str(target),"output_sha256":digest.hexdigest(),"tensors":len(ts),"merged":len(records),"untouched":len(ts)-len(records),"metadata_and_non_target_ranges_preserved":True,"all_target_source_hf_f16_bytes_verified":True,"merge_stats":records,"limitations":"NF4 adapter transfer onto source F16 is not exact NF4 reconstruction. Q4 and translation quality pending."}
    (OUT/"merge-receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    print("COMPLETE",digest.hexdigest(),sha(OUT/"merge-receipt.json"),flush=True)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--arm",choices=["teacher","reference"],required=True);p.add_argument("--receipt-sha",required=True);p.add_argument("--checkpoint-sha",required=True);a=p.parse_args();main(a.arm,a.receipt_sha,a.checkpoint_sha)
