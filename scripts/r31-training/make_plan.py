"""Freeze one exact, independently reviewable K64 training plan; does not execute it."""
import argparse,pathlib as P,json
from prepare_scale import need,sha,read,save
from assemble_approved import atomic_files
from train_scale import BASE_SHA,MASK_SHA,CONTROL_SHA,batch_plan,microbatches,hash_obj
from prepare_scale import rows
def main(a):
    d=P.Path(a.dataset).resolve();mp=d/"dataset-manifest.json";m=read(mp)
    need(sha(mp)==a.manifest_sha and m["status"]=="REVIEW_SELECTED_DATASET_PENDING_EXECUTION_ADMISSION","exact dataset")
    atomic_files(m,d);tr=rows(d/"train.jsonl")
    n=len(batch_plan(tr,127,0));need(n*4==len(tr) and len(tr)>=2000 and a.epochs in (1,2),"training size")
    need(a.run.startswith("r30-r31-scale-") and P.Path(a.run).name==a.run,"run name")
    p=P.Path(__file__).resolve().parent;total=n*a.epochs
    plan={"scope":"R31_K64_SAME_MASK_SEQUENCE_DISTILLATION","run":a.run,"variant":"k64","dataset_dir":str(d),"dataset_manifest_sha256":sha(mp),"base_sha256":BASE_SHA,"mask_sha256":MASK_SHA,"control_sha256":CONTROL_SHA,"code_hashes":{k:sha(p/k) for k in ("train_scale.py","assemble_approved.py","prepare_scale.py")},"epochs":a.epochs,"total_steps":total,"batch":4,"seed":127,"lr":a.lr,"warmup":max(10,round(total*.03)),"min_ratio":.1,"max_len":m["max_len"],"checkpoints":[round(n*i/2) for i in range(1,a.epochs*2+1)],"native_dev_panel_sha256":"2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63","native_quality_gate":{"zh-my_min":39.069,"my-zh_min":21.135,"no_material_semantic_regression":True},"requires_independent_execution_admission":True}
    need(5e-5<=a.lr<=1e-4,"learning rate")
    save(P.Path(a.output),plan);print(json.dumps({"plan_sha256":sha(P.Path(a.output)),"steps_per_epoch":n,"total":total,"checkpoints":plan["checkpoints"],"long_microbatch_steps_per_epoch":sum(len(microbatches(b))>1 for b in batch_plan(tr,127,0))}))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("dataset","manifest-sha","run","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--epochs",type=int,default=2);p.add_argument("--lr",type=float,default=5e-5);main(p.parse_args())
