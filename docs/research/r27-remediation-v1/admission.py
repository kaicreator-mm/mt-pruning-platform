"""Fail-closed resource and artifact admission primitives; preparation only."""
import hashlib,json,shutil,subprocess,pathlib,fcntl,os
GIB=1<<30
def need(v,m):
 if not v:raise ValueError(m)
def sha_file(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def blockers(snapshot,build_bytes=0):
 out=[]
 if snapshot["mem_available"]<50*GIB:out.append("RAM_LT_50GiB")
 if snapshot["gpu_pids"] or snapshot["model_processes"]:out.append("BUSY")
 if snapshot["free_bytes"]<max(2*GIB,build_bytes+20*GIB if build_bytes else 2*GIB):out.append("DISK_RESERVE")
 return out
def snapshot(root,driver):
 r=driver.resources();fields=dict(line.split(":",1) for line in pathlib.Path("/proc/meminfo").read_text().splitlines() if ":" in line)
 return dict(mem_available=int(fields["MemAvailable"].split()[0])*1024,gpu_pids=r["gpu_pids"],model_processes=r["model_processes"],free_bytes=shutil.disk_usage(root).free)
def validate_receipt(r,expected,kind):
 # Receipt must be independently reviewed; expected digest must be supplied by reviewed task, not the receipt.
 need(r["status"]=="ACCEPT_SCOPED_MECHANISM" and r["artifact_sha256"]==expected and r["independent_review"] is True,"mechanism admission")
 need(r["same_backend"] is True and r["same_weights"] is True and r["no_op128"] is True and r["masked_compacted"] is True,"actual forward equivalence")
 need(r["top8"] is True and r["original_ids"] is True and r["untouched_tensors"] is True and r["negative_oracles"] is True,"structural invariants")
 need(r["kind"]==kind,"scope")
def preflight_only(root,driver,model_path,expected_sha256,*,build_bytes=0):
 # Caller must hold both exclusive locks; hash and recheck. No execution from this module.
 need(not blockers(snapshot(root,driver),build_bytes),"resource admission before hash")
 need(sha_file(model_path)==expected_sha256,"model identity")
 need(not blockers(snapshot(root,driver),build_bytes),"resource admission after hash")
 return {"status":"HASH_AND_RESOURCE_PREFLIGHT_ONLY","model_sha256":expected_sha256,"snapshot":snapshot(root,driver)}
def selftest():
 good=dict(mem_available=50*GIB,gpu_pids=[],model_processes=[],free_bytes=70*GIB)
 assert blockers(good)==[] and blockers(good,43*GIB)==[]
 for bad in (dict(good,mem_available=50*GIB-1),dict(good,gpu_pids=[7]),dict(good,model_processes=[7]),dict(good,free_bytes=2*GIB-1)):assert blockers(bad)
 assert blockers(dict(good,free_bytes=62*GIB),43*GIB)==["DISK_RESERVE"]
 try:validate_receipt(dict(status="BYTE_SLICE_ONLY",artifact_sha256="x",independent_review=False),"x","candidate")
 except ValueError:pass
 else:raise AssertionError("byte-only receipt accepted")
 print("PASS_SYNTHETIC_RESOURCE_AND_RECEIPT_GATES_ONLY; no launch wrapper or real mechanism proof")
if __name__=="__main__":selftest()
