"""Local owned process group supervisor. Synthetic tests; no real dispatch CLI."""
import json,os,pathlib,signal,subprocess,sys,time,tempfile,fcntl
P=pathlib.Path
def need(x,m):
 if not x:raise ValueError(m)
def receipt(path,record):
 tmp=path.with_suffix(".pending")
 with tmp.open("x") as f:json.dump(record,f,sort_keys=True);f.write("\n");f.flush();os.fsync(f.fileno())
 os.link(tmp,path);tmp.unlink()
def run(argv,dest,env,deadline,*,preflight,cwd=None,monitor=None,max_log_bytes=32<<20):
 # Caller binds trusted executable/argv/env, exact locks and admission. Not a real launcher.
 need(deadline>0 and not dest.exists(),"new destination/deadline")
 preflight();dest.mkdir(mode=0o700)
 cancel=[False];old={}
 def flag(s,f):cancel[0]=True
 for s in (signal.SIGTERM,signal.SIGINT):old[s]=signal.signal(s,flag)
 proc=None;reason="FAILED";rc=None;start=time.monotonic()
 def stop():
  # The group belongs to the child created with start_new_session=True.
  if proc is None:return
  try:os.killpg(proc.pid,signal.SIGTERM)
  except ProcessLookupError:pass
  end=time.monotonic()+1
  while time.monotonic()<end:
   proc.poll()
   try:os.killpg(proc.pid,0)
   except ProcessLookupError:break
   time.sleep(.025)
  try:os.killpg(proc.pid,signal.SIGKILL)
  except ProcessLookupError:pass
  proc.wait(timeout=3)
 try:
  with (dest/"stdout.log").open("xb") as out,(dest/"stderr.log").open("xb") as err:
   preflight();need(not cancel[0],"cancel before spawn")
   proc=subprocess.Popen(argv,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True,cwd=cwd)
   while True:
    if cancel[0]:reason="CANCELLED";break
    if os.fstat(out.fileno()).st_size+os.fstat(err.fileno()).st_size>max_log_bytes:reason="LOG_BUDGET_EXCEEDED";break
    if monitor is not None:monitor()
    if time.monotonic()-start>=deadline:reason="TIMEOUT";break
    rc=proc.poll()
    if rc is not None:reason="EXIT_ZERO" if rc==0 else "EXIT_NONZERO";break
    time.sleep(.025)
   # Always terminate owned process group, including children if leader already exited.
   stop();rc=proc.returncode
 except BaseException as e:
  reason="EXCEPTION:"+type(e).__name__
  if proc is not None:stop();rc=proc.returncode
 finally:
  for s,v in old.items():signal.signal(s,v)
 result=dict(status=reason,exit_code=rc,elapsed=time.monotonic()-start,owned_group=proc.pid if proc else None,scope="process receipt only, not model/quality admission")
 receipt(dest/"process.json",result);return result
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=P(d);env={"PATH":"/usr/bin:/bin","LANG":"C"};ok=lambda:None
  exe=sys.executable
  assert run([exe,"-c","print(123)"],p/"ok",env,3,preflight=ok)["status"]=="EXIT_ZERO"
  assert run([exe,"-c","raise SystemExit(7)"],p/"fail",env,3,preflight=ok)["status"]=="EXIT_NONZERO"
  r=run([exe,"-c","import time; time.sleep(30)"],p/"timeout",env,.15,preflight=ok);assert r["status"]=="TIMEOUT" and r["exit_code"] is not None
  assert (p/"timeout/process.json").is_file()
  def deny():raise ValueError("preflight")
  try:run([exe,"-c","print(1)"],p/"denied",env,1,preflight=deny)
  except ValueError:pass
  else:raise AssertionError("preflight accepted")
  assert not (p/"denied").exists()
 print("PASS synthetic process exit/nonzero/timeout/preflight; no real launch, cancellation races and full integration still pending")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
