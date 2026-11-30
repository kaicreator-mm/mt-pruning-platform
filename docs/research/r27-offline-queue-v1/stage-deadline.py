"""Bounded synchronous stage controller, durable receipts; not a hard OS watchdog."""
import signal,time,pathlib,os,json,sys,tempfile
P=pathlib.Path
def need(x,m):
 if not x:raise ValueError(m)
def sync(p,x):
 tmp=p.with_suffix(".pending")
 with tmp.open("x") as f:json.dump(x,f,sort_keys=True);f.flush();os.fsync(f.fileno())
 os.link(tmp,p);tmp.unlink();fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def run_stage(fn,receipt,seconds,check):
 need(seconds>0 and signal.getitimer(signal.ITIMER_REAL)==(0.,0.),"stage timer")
 old={};start=time.monotonic()
 def interrupt(sig,frame):raise TimeoutError("stage deadline") if sig==signal.SIGALRM else InterruptedError("stage cancelled")
 for sig in (signal.SIGALRM,signal.SIGINT,signal.SIGTERM):old[sig]=signal.signal(sig,interrupt)
 try:
  signal.setitimer(signal.ITIMER_REAL,seconds);check();out=fn();check();need(time.monotonic()-start<=seconds,"stage elapsed")
 except BaseException as e:
  signal.setitimer(signal.ITIMER_REAL,0);sync(receipt,dict(status="FAILED",error=type(e).__name__,elapsed=time.monotonic()-start));raise
 finally:
  signal.setitimer(signal.ITIMER_REAL,0)
  for sig,v in old.items():signal.signal(sig,v)
 sync(receipt,dict(status="COMPLETED",elapsed=time.monotonic()-start));return out
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=P(d);assert run_stage(lambda:1,p/"ok.json",1,lambda:None)==1
  try:run_stage(lambda:time.sleep(3),p/"timeout.json",.05,lambda:None)
  except TimeoutError:pass
  else:raise AssertionError("timeout")
  assert json.loads((p/"timeout.json").read_bytes())["status"]=="FAILED"
 print("PASS synchronous stage alarm and terminal receipts; hard process supervision of blocked native/syscall stages still not qualified")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
