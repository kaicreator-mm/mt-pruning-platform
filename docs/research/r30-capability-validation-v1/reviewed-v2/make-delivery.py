"""Build the R30 delivery config on the V100 host from the actual model files:
MODEL_MANIFEST.json (name, path, bytes, full-file SHA256 recomputed here, role) and
deploy-v100.json (profiles over that manifest; same schema as the R28 config so the
unchanged deploy-v100.sh works).
Usage: python -I -B make-delivery.py <out_dir> <extra_models.json|-> <profiles.json|-> <r28 deploy-v100.json>
  extra_models.json: [[name, path, role, expected_sha256_or_null], ...]
  profiles.json:      {profile: {"model": name, "role": text, "n_cpu_moe": 0, "k": 8, "measured": {...}}}
"""
import datetime,hashlib,json,pathlib,sys
R=pathlib.Path("/home/cc/.cache/mt-pruning");D=R/"r30-distill-v3/delivery"
MODELS=[
 ("k64-robust64-q4_k_m",R/"r28-candidates/robust64-q4_k_m.gguf","incumbent 64-expert research candidate (pure Q4_K_M), R28","b0bcd20f43f76cf4a7a54cc55148413f4962c001508d2209e6d4968409ac4731"),
 ("k64-robust64-q4mp",R/"r30-k64-distill-v2/mp/robust64-q4mp.gguf","mixed-precision control of the same mask (attention/shared F16, experts on the Q4_K_M mixture)","de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d"),
 ("k64-distill-s214-q4mp",D/"r30-distill-v3-lr1e4-s214/k64-q4mp.gguf","sequence-level distillation from K128 Q4, attention/shared LoRA, 2 epochs, mixed precision","e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956"),
 ("k64-rlora-s54-q4mp",D/"r30-distill-v3-rlr1e4-s54/k64-q4mp.gguf","sequence-level distillation, attention/shared + router LoRA, half epoch, mixed precision","b4aabb382c1b8898a4fdf4ba31605ebf10dfbf82c26747879b0f29286a012906"),
 ("k64-rlora-s107-q4mp",D/"r30-distill-v3-rlr1e4-s107/k64-q4mp.gguf","sequence-level distillation, attention/shared + router LoRA, 1 epoch, mixed precision","44684d7188ae727041c384de5571332c991e9ac0c841665b84c4da8eab73bfa8"),
 ("k96-swap8-q4_k_m",R/"r28-candidates/swap8-96-q4_k_m.gguf","best 96-expert mask (R28 recommended quality deployment)","adfbede85ca07d13646a5abd835c8974e73a12e23ad07287bec3d3bcc053290d"),
 ("k128-q4_k_m",R/"r30-fast-teacher-v1/k128-q4_k_m.gguf","original 128-expert model, Q4_K_M; needs --n-cpu-moe 14 on 16 GB (K128 Q4 proxy / fast teacher)","5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"),
]
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()
def load(arg):return None if arg=="-" else json.loads(pathlib.Path(arg).read_text())
def main(out,extra,profiles,r28cfg):
    extra=load(extra);profiles=load(profiles)   # r28cfg stays a path string
    models=[]
    for name,path,role,expect in MODELS+[tuple(x) for x in (extra or [])]:
        p=pathlib.Path(path);s=sha(p)
        if expect:assert s==expect,"sha mismatch "+name
        models.append(dict(name=name,path=str(p),bytes=p.stat().st_size,sha256=s,role=role,sha256_verified_by="full-file SHA256 recomputed by make-delivery.py at delivery time"))
    manifest=dict(status="MODEL_MANIFEST_SHA256_RECOMPUTED_AT_DELIVERY",root=str(R),host="cc@192.168.100.200 (Tesla V100-SXM2-16GB)",generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),quantization="experts on the Q4_K_M mixture via pinned llama-quantize (16 threads); 'q4mp' = attention/dense/shared targets kept F16 via --tensor-type rules (reviewed-v2/mp-rules.txt)",models=models)
    old=json.loads(pathlib.Path(r28cfg).read_text()) if r28cfg else {}
    def prof(v):
        p=dict(model=v["model"],n_cpu_moe=v.get("n_cpu_moe",0),ctx=v.get("ctx",2048),activation=dict(mode="fixed",k=v.get("k",8)),role=v["role"])
        if "measured" in v:p["measured"]=v["measured"]
        return p
    cfg=dict(status="R30_DELIVERY_CONFIG_RESEARCH_NOT_FORMAL_QUALITY",host="cc@192.168.100.200 (Tesla V100-SXM2-16GB, CUDA 12.4, sm_70)",runtime=old.get("runtime"),server_defaults=old.get("server_defaults"),activation_env=old.get("activation_env"),
        profiles={n:prof(v) for n,v in (profiles or {}).items()},
        limitations="Research delivery. chrF++ numbers come from exposed research panels (public FLORES dev, ALT dev) under greedy decoding; the formal independent quality acceptance (#13) is not replaced.")
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"MODEL_MANIFEST.json").write_text(json.dumps(manifest,indent=1,ensure_ascii=False)+"\n");(out/"deploy-v100.json").write_text(json.dumps(cfg,indent=1,ensure_ascii=False)+"\n")
    print(json.dumps(dict(models=[(m["name"],m["sha256"][:12],m["bytes"]) for m in models],profiles=list(cfg["profiles"]))))
if __name__=="__main__":main(*sys.argv[1:5])
