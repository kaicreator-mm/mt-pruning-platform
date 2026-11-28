"""Same pinned identity algorithm, rate-limited cold disk reads, no hash bypass."""
import hashlib,os,pathlib,time,runpy,json
import mtpruning.identity as identity
P=pathlib.Path;D=P(__file__).parent
def need(v,m):
 if not v:raise RuntimeError(m)
def guard():
 m={k:int(v.split()[0]) for k,v in (l.split(":",1) for l in P("/proc/meminfo").read_text().splitlines()) if k in ("MemAvailable","SwapFree")}
 need(m["MemAvailable"]>=6*1024*1024 and m["SwapFree"]>=512*1024,"host memory headroom")
def slow_sha(path):
 p=P(path);start=time.monotonic();total=0;digest=hashlib.sha256()
 print(json.dumps(dict(status="HASH_START",file=p.name,bytes=p.stat().st_size)),flush=True)
 with p.open("rb") as f:
  while True:
   b=f.read(4<<20)
   if not b:break
   digest.update(b);total+=len(b)
   if total%(64<<20)==0:guard()
   delay=total/(80<<20)-(time.monotonic()-start)
   if delay>0:time.sleep(delay)
 print(json.dumps(dict(status="HASH_END",file=p.name,bytes=total,seconds=time.monotonic()-start,sha256=digest.hexdigest())),flush=True)
 return digest.hexdigest()
identity.sha256_file=slow_sha
runpy.run_path(str(D/"r23-drift-capture.py"),run_name="__main__")
