"""Read-only resource/identity primitives. No live real host checks in selftest."""
import hashlib,pathlib,shutil,subprocess,os,re,sys,tempfile
P=pathlib.Path
def need(v,m):
 if not v:raise ValueError(m)
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
def ident(p):
 s=p.stat();return (str(p.resolve()),s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def mem_available(text):
 x=re.findall(r"^MemAvailable:\s+(\d+)\s+kB$",text,re.M);need(len(x)==1,"MemAvailable");return int(x[0])*1024
def resource(memory,disk,minimum_disk,gpu_pids,model_pids):
 need(memory>=50*2**30,"memory gate")
 need(disk>=minimum_disk>=20*2**30,"disk gate")
 need(not gpu_pids and not model_pids,"busy resource")
def pin(files):
 need(bool(files),"runtime inventory")
 out={}
 for name,h in files.items():
  p=P(name);need(p.is_absolute() and p.is_file() and re.fullmatch(r"[0-9a-f]{64}",h),"runtime path/hash")
  before=ident(p);need(sha(p)==h and ident(p)==before,"runtime digest/change")
  out[name]=before
 return out
def recheck(pins):
 need(all(ident(P(p))==i for p,i in pins.items()),"pinned file identity changed")
def ldd_paths(text):
 need("not found" not in text,"dependency missing")
 out=set()
 for line in text.splitlines():
  a=line.split()
  if not a:continue
  if a[0]=="linux-vdso.so.1":continue
  if "=>" in a:
   k=a.index("=>");need(k+1<len(a) and a[k+1].startswith("/"),"ldd resolution");out.add(a[k+1])
  else:need(a[0].startswith("/"),"ldd line");out.add(a[0])
 return out
def live_readonly(root,minimum_disk):
 # Future admitted V100-only path. Do not call in coordinator preparation.
 need(root==P("/home/cc/.cache/mt-pruning") and root==root.resolve(),"canonical root")
 mem=mem_available(P("/proc/meminfo").read_text())
 env={"PATH":"/usr/bin:/bin","LANG":"C"}
 gpu=subprocess.check_output(["/usr/bin/nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],env=env,text=True,timeout=5).strip()
 need(not gpu or all(x.strip().isdigit() for x in gpu.splitlines()),"GPU query")
 ps=subprocess.check_output(["/usr/bin/ps","-eo","comm="],env=env,text=True,timeout=5).splitlines()
 active=[x for x in ps if x.startswith(("llama-","trace-runner","model-trace"))]
 resource(mem,shutil.disk_usage(root).free,minimum_disk,gpu.splitlines(),active)
 return dict(mem_available=mem,disk_free=shutil.disk_usage(root).free)
def selftest():
 assert mem_available("MemTotal: 1 kB\nMemAvailable: 52428800 kB\n")==50*2**30
 resource(50*2**30,100*2**30,80*2**30,[],[])
 for vals in ((1,100*2**30,80*2**30,[],[]),(50*2**30,1,80*2**30,[],[]),(50*2**30,100*2**30,80*2**30,[1],[]),(50*2**30,100*2**30,80*2**30,[],["llama"])):
  try:resource(*vals)
  except ValueError:pass
  else:raise AssertionError("resource negative")
 with tempfile.TemporaryDirectory() as d:
  p=P(d)/"lib";p.write_bytes(b"test");pins=pin({str(p):sha(p)});recheck(pins);p.write_bytes(b"new")
  try:recheck(pins)
  except ValueError:pass
  else:raise AssertionError("TOCTOU accepted")
 assert ldd_paths("linux-vdso.so.1 (0x1)\nlibc.so.6 => /lib/libc.so.6 (0x1)\n/lib/ld.so (0x2)\n")=={"/lib/libc.so.6","/lib/ld.so"}
 try:ldd_paths("libx => not found")
 except ValueError:pass
 else:raise AssertionError("missing dependency accepted")
 print("PASS synthetic memory/disk/busy gates, file identity, ldd parsing; actual V100 checks NOT_RUN")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
