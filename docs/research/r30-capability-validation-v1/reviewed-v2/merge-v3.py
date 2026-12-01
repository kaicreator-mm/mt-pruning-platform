"""Merge a v3 K64/K96 LoRA checkpoint into the exact sliced F16 GGUF.
Generalization of reviewed-v2/merge.py: any v3 checkpoint (schema 2), same
336 attention/dense/shared targets; variant k64r additionally merges the 47
router LoRA deltas (F32 router tensors, kept experts only). Same HF source-
equality proof and byte-range copy. Follow with mixed-precision quantization
(mp-rules.txt), never plain Q4_K_M: re-quantizing the targets erases the update.
"""
import contextlib,hashlib,json,pathlib,shutil,sys
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning")
SRC=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
VARIANTS={"k64":dict(base=R/"r28-candidates/robust64-f16.gguf",pin="b6e7a8985534f6434e100459bf499235f8234a83b7d6cfc3489fdcf6c559e6bb",mask=R/"r28-mask-design/out/mask-robust64.json",mask_sha="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3",experts=64,router=False,params=672),
          "k64r":dict(base=R/"r28-candidates/robust64-f16.gguf",pin="b6e7a8985534f6434e100459bf499235f8234a83b7d6cfc3489fdcf6c559e6bb",mask=R/"r28-mask-design/out/mask-robust64.json",mask_sha="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3",experts=64,router=True,params=766),
          "k96":dict(base=R/"r28-candidates/swap8-96-f16.gguf",pin="bc5291e2380ef097bda3502b822e423e1036c2d608e51b7852c0a28b71851a19",mask=R/"r28-mask-design/out/mask-swap8-96.json",mask_sha="276edf4fcc6287251161b55776fcebcf512e835d924a38b2188d782c54dc7aa4",experts=96,router=False,params=672)}
TRAINERS={"k64":R/"r29-k64-qlora-feas-v1/nf4-feasibility-v3.py","k64r":R/"r30-k64-distill-v2/nf4-v3-router.py","k96":R/"r29-alt-pilot-v1/k96/nf4-feasibility-v3.py"}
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
            out.append(dict(key=f"{b}.{a}",hf=f"{h}.self_attn.{a}_proj.weight",gg=f"{g}.{gn}.weight",kind="f16",scale=2.0))
        for a in ("gate","up","down"):
            out.append(dict(key=f"{b}.mlp"+(".shared" if l else "")+f".{a}",hf=f"{h}.mlp"+(".shared_mlp" if l else "")+f".{a}_proj.weight",gg=f"{g}.ffn_{a}"+("_shexp" if l else "")+".weight",kind="f16",scale=2.0))
    need(len(out)==336 and all(len({x[k] for x in out})==336 for k in ("key","hf","gg")),"mapping")
    return out
def routers():
    out=[dict(key=f"blocks.{l}.mlp",hf=f"model.layers.{l}.mlp.router.gate.weight",gg=f"blk.{l}.ffn_gate_inp.weight",kind="f32",scale=1.0,layer=l) for l in range(1,48)]
    need(len(out)==47,"router mapping");return out
def main(arm,checkpoint,checkpoint_sha,variant):
    V=VARIANTS[variant];ck=P(checkpoint);OUT=R/"r30-distill-v3/delivery"/arm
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
    mraw=V["mask"].read_bytes();mask=json.loads(mraw);mask=mask.get("kept") or mask
    need(hashlib.sha256(json.dumps(mask,sort_keys=True,separators=(",",":")).encode()).hexdigest()==V["mask_sha"],"mask")
    need(sha(V["base"])==V["pin"],"exact admitted F16 GGUF")
    state=torch.load(ck,map_location="cpu",weights_only=True)
    need(state["schema"]==2 and state["config"]["variant"]==variant and state["base"]==sha(TRAINERS[variant]),"checkpoint identity")
    ad=state["adapters"];mapping=pairs()+(routers() if V["router"] else [])
    suffixes=(".A",".B") if not V["router"] else (".A",".B",".Ar",".Br")
    router_keys={x["key"] for x in mapping if x["kind"]=="f32"}
    want=set()
    for x in mapping:
        if x["kind"]=="f32":want|={x["key"]+".Ar",x["key"]+".Br"}
        else:want|={x["key"]+".A",x["key"]+".B"}
    need(set(ad)==want and len(ad)==V["params"],"adapter inventory")
    reader=gguf.GGUFReader(V["base"]);ts={t.name:t for t in reader.tensors}
    need(len(ts)==len(reader.tensors)==766,"GGUF inventory")
    need(sys.byteorder=="little" and reader.byte_order=="I","GGUF native byte order")
    for k,v in (("hy_v3.expert_count",V["experts"]),("hy_v3.expert_used_count",8),("hy_v3.block_count",48)):
        f=reader.get_field(k);need(f is not None and int(f.parts[f.data[0]][0])==v,k)
    idx=json.loads((SRC/"model.safetensors.index.json").read_text())["weight_map"]
    need(not OUT.exists(),"fresh output");OUT.parent.mkdir(parents=True,exist_ok=True)
    need(shutil.disk_usage(OUT.parent).free>V["base"].stat().st_size+24*2**30,"output disk")
    OUT.mkdir(mode=0o700);target=OUT/"k64-f16.gguf"
    records=[];scratch=OUT/"patches.bin"
    with contextlib.ExitStack() as stack,scratch.open("xb") as p:
        opened={}
        for j,x in enumerate(mapping):
            key,hf,gg,kind,scale=x["key"],x["hf"],x["gg"],x["kind"],x["scale"]
            t=ts[gg]
            shard=idx[hf]
            if shard not in opened:opened[shard]=stack.enter_context(safe_open(str(SRC/shard),framework="pt",device="cpu"))
            w=opened[shard].get_tensor(hf)
            if kind=="f32":
                ids=sorted(mask[str(x["layer"])]);need(w.shape[0]==128 and tuple(t.data.shape)==(len(ids),w.shape[1]),"router shape")
                w=w[ids].to(torch.float32).contiguous();need(t.tensor_type==gguf.GGMLQuantizationType.F32 and t.n_bytes==w.numel()*4,"F32 router target "+gg)
                a,b=ad[key+".Ar"],ad[key+".Br"]
            else:
                w=w.to(torch.float16).contiguous();need(t.tensor_type==gguf.GGMLQuantizationType.F16,"F16 target "+gg);a,b=ad[key+".A"],ad[key+".B"]
            need(a.dtype==b.dtype==torch.float32 and list(a.shape)==[8,w.shape[1]] and list(b.shape)==[w.shape[0],8],"shape "+key)
            need(tuple(t.data.shape)==tuple(w.shape) and t.n_bytes==w.numel()*w.element_size(),"GGUF target shape "+gg)
            need(t.data.tobytes()==w.numpy().tobytes(),"source equality "+gg)
            delta=(b@a)*scale;z=(w.float()+delta).to(w.dtype).contiguous()
            need(torch.isfinite(z).all().item(),"finite merged")
            payload=z.numpy().tobytes();off=p.tell();p.write(payload)
            records.append(dict(name=gg,hf=hf,kind=kind,offset=int(t.data_offset),length=len(payload),scratch_offset=off,changed=int((z!=w).sum()),elements=w.numel(),lora_rms=float(delta.square().mean().sqrt()),weight_rms=float(w.float().square().mean().sqrt()),sha256=hashlib.sha256(payload).hexdigest()))
            if j%48==47:print("TARGETS_VERIFIED",j+1,flush=True)
    records.sort(key=lambda x:x["offset"]);need(any(r["changed"]>0 for r in records),"no actual delta")
    digest=hashlib.sha256();base_digest=hashlib.sha256()
    with V["base"].open("rb") as i,scratch.open("rb") as p,target.open("xb") as o:
        def copy(n,replace=None):
            while n:
                k=min(n,8<<20);b=i.read(k);need(len(b)==k,"source read");base_digest.update(b)
                a=b if replace is None else p.read(k)
                need(len(a)==k,"patch read");o.write(a);digest.update(a);n-=k
        for rec in records:
            need(rec["offset"]>=i.tell(),"nonoverlap");copy(rec["offset"]-i.tell())
            p.seek(rec["scratch_offset"]);copy(rec["length"],True)
        copy(V["base"].stat().st_size-i.tell())
    need(base_digest.hexdigest()==V["pin"] and sha(target)==digest.hexdigest(),"file digest reread")
    out_reader=gguf.GGUFReader(target);ot={t.name:t for t in out_reader.tensors}
    need(set(ot)==set(ts),"same tensor inventory")
    for rec in records:
        need(hashlib.sha256(ot[rec["name"]].data.tobytes()).hexdigest()==rec["sha256"],"merged payload reread")
    scratch.unlink()
    def agg(kinds):
        rr=[r for r in records if r["kind"] in kinds];n=sum(r["elements"] for r in rr)
        return (sum(r["lora_rms"]**2*r["elements"] for r in rr)/max(1e-30,sum(r["weight_rms"]**2*r["elements"] for r in rr)))**.5 if rr else None
    result={"status":"COMPLETE_DIRECT_F16_MERGE_V3_RESEARCH","variant":variant,"mask_sha256":V["mask_sha"],"source_gguf_sha256":V["pin"],"checkpoint":str(ck),"checkpoint_sha256":checkpoint_sha,"checkpoint_step":state["step"],"arm":arm,"output":str(target),"output_sha256":digest.hexdigest(),"tensors":len(ts),"merged":len(records),"untouched":len(ts)-len(records),"lora_rel_rms_attn_shared":agg(("f16",)),"lora_rel_rms_router":agg(("f32",)),"metadata_and_non_target_ranges_preserved":True,"all_target_source_hf_bytes_verified":True,"merge_stats":records,"limitations":"F16/F32 merge only; deploy via mixed-precision quantization (mp-rules.txt). Not a translation-quality claim."}
    (OUT/"merge-receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    print("COMPLETE",digest.hexdigest(),sha(OUT/"merge-receipt.json"),"lora_rel_rms_attn_shared",result["lora_rel_rms_attn_shared"],"router",result["lora_rel_rms_router"],flush=True)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--arm",required=True);p.add_argument("--checkpoint",required=True);p.add_argument("--checkpoint-sha",required=True);p.add_argument("--variant",choices=["k64","k64r","k96"],default="k64");a=p.parse_args();main(a.arm,a.checkpoint,a.checkpoint_sha,a.variant)
