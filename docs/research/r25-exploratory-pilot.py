"""R25 exploratory-only physical F16 materialization and native smoke pilot.

This path is forbidden unless the final A3 report rejects every formal Fit
candidate. It never opens Holdout/Fresh and never emits production admission.
"""
import argparse,hashlib,importlib.util,json,os,pathlib,shutil,subprocess,sys,tarfile,time
P=pathlib.Path;R=P.home()/".cache/mt-pruning";D=P(__file__).resolve().parent
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
base=module("r25_pilot_a1",D/"r25-a1-novel-primary.py")
FINAL=R/"r25-a3-round3-primary-v1";SOURCE=R/"gguf-r20-r1/k128-f16.gguf";DEST_PARENT=R/"r25-exploratory"
def need(x,m):
    if not x:raise ValueError(m)
def identity():
    root=D.parent.parent;run=lambda a:subprocess.run(a,check=True,capture_output=True,text=True).stdout.strip();head=run(["git","-C",str(root),"rev-parse","HEAD"]);tree=run(["git","-C",str(root),"rev-parse","HEAD^{tree}"]);need(not run(["git","-C",str(root),"status","--porcelain"]),"dirty pilot worktree");return dict(head=head,tree=tree,source_sha256=base.sha(P(__file__).read_bytes()))
def selection():
    p=D/"r25-exploratory-selection.json";raw=p.read_bytes();s=json.loads(raw);need(s["status"]=="R25_EXPLORATORY_PILOT_ONLY_SELECTION" and len(s["candidates"]) in (1,2),"selection");need(json.loads((FINAL/"report.json").read_bytes())["primary_gate_pass"]==[] and json.loads((FINAL/"independent-script-replay.json").read_bytes())["primary_gate_pass"]==[],"formal Fit rejection required")
    for c in s["candidates"]:
        base.mask_structure(c["kept"]);need(base.sha(base.canon(c["kept"]))==c["mask_sha256"],"candidate mask")
    return s,base.sha(raw)
def candidate(s,name):
    c=next(c for c in s["candidates"] if c["id"]==name);need(c["id"] in ("r25p1","r25p2"),"candidate id");return c
def slicer_publisher():
    slicer=module("r25_pilot_slicer",D/"r20-p13-direct-gguf-slice.py");publisher=module("r25_pilot_publisher",D/"r22-atomic-model-publication.py");need(publisher.load_slicer(D/"r20-p13-direct-gguf-slice.py").canon is not None,"slicer pin");return slicer,publisher
def materialize(s,c):
    locks=base.acquire_locks()
    try:
        sl,pub=slicer_publisher();drv,cc,prop=base.helpers();need(not drv.preflight()["blockers"],"resources");dest=DEST_PARENT/(c["id"]+"-f16");need(not os.path.lexists(dest),"destination exists");DEST_PARENT.mkdir(mode=0o700,exist_ok=True)
        h,header,out,size,k=sl.plan(SOURCE,c["kept"]);need(k==96 and size>40*(1<<30),"F16 plan");free=shutil.disk_usage(DEST_PARENT).free;need(free>=size+20*(1<<30),"20GiB post-build reserve")
        ident=identity();plan=dict(status="R25_EXPLORATORY_F16_MATERIALIZATION_PLAN",research=ident,candidate=c["id"],mask_sha256=c["mask_sha256"],source=str(SOURCE),source_sha256=sl.SOURCE_SHA,planned_bytes=size,destination=str(dest),formal_quality_admission=False)
        ph=base.publish(DEST_PARENT/(c["id"]+"-materialization-plan.json"),plan)
        receipt=pub.publish(sl,SOURCE,dest,c["kept"],sl.SOURCE_SHA,c["mask_sha256"],20*(1<<30),lambda path:pub.check_reader(sl,path,R/"r20-r1/llama.cpp/gguf-py","9501f9df1f81ba5697600e5ee668c82588945d558e0974e506011af64cd76e7c"))
        need(receipt["artifact"]["mask_sha256"]==c["mask_sha256"] and receipt["artifact"]["bytes"]==size,"published identity");print(json.dumps(dict(status="R25_EXPLORATORY_F16_PUBLISHED_NOT_QUALITY",candidate=c["id"],plan_sha256=ph,artifact=receipt["artifact"]),allow_nan=False))
    finally:
        for f in locks:f.close()
def native_driver():return module("r25_pilot_native_driver",D/"r21-native-greedy-driver.py")
def native(s,c):
    locks=base.acquire_locks()
    try:
        drv=native_driver();sl,pub=slicer_publisher();bundle=DEST_PARENT/(c["id"]+"-f16");receipt=json.loads((bundle/"receipt.json").read_bytes());a=receipt["artifact"];need(a["mask_sha256"]==c["mask_sha256"] and a["bytes"]==(bundle/"model.gguf").stat().st_size,"bundle")
        drv.BASE_MODELS[c["id"]]=(bundle/"model.gguf",a["bytes"],a["sha256"]);proto=drv.load_protocol(D/"r21-native-greedy-completion.py");pl,rows=drv.plan(c["id"],"pilot",proto);need(not pl["blockers"],"native preflight")
        ident=identity();ad=dict(status="NATIVE_GREEDY_EXCLUSIVE_ADMISSION",prior_writer_released=True,name=pl["name"],phase=pl["phase"],expected_model_sha256=pl["expected_model_sha256"],manifest_sha256=pl["manifest_sha256"],destination=pl["destination"],protocol_blob=drv.PROTOCOL_BLOB,reviewed_source_head=ident["head"],exploratory_only=True,holdout_fresh="FORBIDDEN")
        ah=base.publish(DEST_PARENT/(c["id"]+"-native-admission.json"),ad);drv.validate_admission(ad,pl);drv.execute(pl,rows,proto,ah);print(json.dumps(dict(status="R25_EXPLORATORY_NATIVE_RECORDS_COMPLETE",candidate=c["id"],destination=pl["destination"],requests=len(rows),admission_sha256=ah)))
    finally:
        for f in locks:f.close()
def score(s,c):
    drv=native_driver();proto=drv.load_protocol(D/"r21-native-greedy-completion.py");sc=module("r25_pilot_scorer",D/"r21-native-greedy-score.py");e=sc.evaluator();full,smoke=drv.inputs();raw=(R/"run-d01b-r19/corpus/corpus.jsonl").read_bytes();need(base.sha(raw)==drv.CORPUS_SHA,"corpus");ctx={x["id"]:x for x in map(json.loads,raw.splitlines()) if x["split"]=="validation"}
    bp=R/"native-greedy-runs/128-pilot";cp=R/"native-greedy-runs"/(c["id"]+"-pilot");p,a,ra=sc.read_run(proto,drv,bp,full,smoke);q,b,rb=sc.read_run(proto,drv,cp,full,smoke);need(p["name"]=="128" and q["name"]==c["id"] and p["phase"]==q["phase"]=="pilot","comparison")
    got=sc.compare(e,ctx,a,b,"pilot");got.update(status="R25_EXPLORATORY_NATIVE_PILOT_ONLY",candidate=c["id"],candidate_mask_sha256=c["mask_sha256"],baseline=ra,candidate_receipts=rb,formal_quality_gate="NOT_EVALUATED",holdout_fresh="NOT_OPENED");h=base.publish(DEST_PARENT/(c["id"]+"-pilot-score.json"),got);print(json.dumps(dict(status=got["status"],candidate=c["id"],score_sha256=h,directions=got["directions"]),allow_nan=False))
def verify_cleanup_archive(archive,bundle,score_path,candidate_id):
    need(archive.is_file() and not archive.is_symlink(),"raw evidence archive required before cleanup")
    prefix="native-greedy-runs/"+candidate_id+"-pilot/";required={prefix+"runs.jsonl",prefix+"complete.json"}
    for i in range(8):required.update(prefix+f"request-{i:03d}/"+n for n in ("request.json","response.json","server.log"))
    with tarfile.open(archive,"r:gz") as tf:
        names=set()
        for m in tf:
            need(not m.issym() and not m.islnk(),"safe archive links")
            if m.isfile():
                names.add(m.name)
                with tf.extractfile(m) as f:
                    while f.read(1<<20):pass
        need(required<=names,"complete raw native archive")
        for name,current in ((prefix+"runs.jsonl",score_path.parent.parent/"native-greedy-runs"/(candidate_id+"-pilot")/"runs.jsonl"),("r25-exploratory/"+candidate_id+"-pilot-score.json",score_path),("r25-exploratory/"+candidate_id+"-f16/receipt.json",bundle/"receipt.json")):
            with tf.extractfile(name) as f:need(f.read()==current.read_bytes(),"archive/current byte binding "+name)
def cleanup(s,c):
    sp=D/"r25-exploratory-selection.json";sel=json.loads(sp.read_bytes());need(c["id"]=="r25p1" and len(sel["candidates"])==2,"cleanup only first of two")
    score_path=DEST_PARENT/(c["id"]+"-pilot-score.json");need(score_path.is_file(),"score before cleanup");sl,pub=slicer_publisher();bundle=DEST_PARENT/(c["id"]+"-f16");receipt=json.loads((bundle/"receipt.json").read_bytes());a=receipt["artifact"];model=bundle/"model.gguf";need(model.stat().st_size==a["bytes"] and sl.sha_file(model)==a["sha256"],"artifact before cleanup")
    verify_cleanup_archive(R/(c["id"]+"-exploratory-evidence.tar.gz"),bundle,score_path,c["id"]);model.unlink();rec=dict(status="R25_REBUILDABLE_EXPLORATORY_GGUF_BYTES_REMOVED",candidate=c["id"],removed="model.gguf only; receipts, raw native evidence and score retained",artifact_sha256=a["sha256"],rebuild=dict(source=str(SOURCE),source_sha256=receipt["artifact"]["source_sha256"],mask_sha256=c["mask_sha256"],slicer="r20-p13-direct-gguf-slice.py",publisher="r22-atomic-model-publication.py"));h=base.publish(bundle/"cleanup-receipt.json",rec);print(json.dumps(dict(status=rec["status"],cleanup_sha256=h)))
def selftest():
    sl,pub=slicer_publisher();sl.selftest();pub.selftest(sl);drv=native_driver();proto=drv.load_protocol(D/"r21-native-greedy-completion.py");sc=module("r25_pilot_scorer",D/"r21-native-greedy-score.py");sc.selftest(proto,sc.evaluator());print(json.dumps(dict(status="PASS_R25_EXPLORATORY_SLICER_PUBLISHER_SCORER_SELFTESTS",real_model="NOT_RUN")))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--selftest",action="store_true");ap.add_argument("--materialize",action="store_true");ap.add_argument("--native",action="store_true");ap.add_argument("--score",action="store_true");ap.add_argument("--cleanup",action="store_true");ap.add_argument("--candidate");q=ap.parse_args();need(sum(bool(x) for x in (q.selftest,q.materialize,q.native,q.score,q.cleanup))==1,"one mode")
    if q.selftest:selftest();return
    need(q.candidate is not None,"candidate id");s,sh=selection();c=candidate(s,q.candidate)
    if q.materialize:materialize(s,c)
    elif q.native:native(s,c)
    elif q.score:score(s,c)
    else:cleanup(s,c)
if __name__=="__main__":main()
