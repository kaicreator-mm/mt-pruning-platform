"""Linux owned stage process, with bounded result handoff and durable terminal receipt.
No real model execution. Fixed stage callbacks must not create new sessions.
Uninterruptible kernel tasks are reported uncertain; inherited locks remain held
by surviving workers until exit. Never proceed after uncertain termination."""
import os,signal,time,json,pathlib,sys,tempfile,threading
P=pathlib.Path
def need(v,m):
 if not v:raise ValueError(m)
def write(p,x):
 raw=json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
 need(len(raw)<=8<<20,"stage result cap")
 with p.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
 fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def run(fn,receipt,seconds,check,monitor,export,restore):
 need(seconds>0 and not receipt.exists(),"stage identity")
 pending=receipt.with_suffix(".worker.json");need(not pending.exists(),"stage result exists")
 old={};cancel=[False];pid=None;reaped=False;status=None;start=time.monotonic()
 def cancel_handler(sig,frame):cancel[0]=True
 for s in (signal.SIGINT,signal.SIGTERM):old[s]=signal.signal(s,cancel_handler)
 def poll():
  nonlocal reaped,status
  if not reaped:
   p,st=os.waitpid(pid,os.WNOHANG)
   if p:reaped=True;status=st
  return reaped
 def group_alive():
  try:os.killpg(pid,0);return True
  except ProcessLookupError:return False
 def kill():
  # Stage child setsid before executing any callback. Direct pid fallback
  # covers cancellation during the tiny fork/setsid window.
  for sig in (signal.SIGTERM,signal.SIGKILL):
   try:os.killpg(pid,sig)
   except ProcessLookupError:
    if not reaped:
     try:os.kill(pid,sig)
     except ProcessLookupError:pass
   until=time.monotonic()+.3
   while time.monotonic()<until:
    poll()
    if reaped and not group_alive():return True
    time.sleep(.01)
  return reaped and not group_alive()
 try:
  pid=os.fork()
  if pid==0:
   try:
    os.setsid()
    for s in (signal.SIGINT,signal.SIGTERM):signal.signal(s,signal.SIG_DFL)
    check();value=fn();check()
    write(pending,dict(status="WORKER_COMPLETE",state=export(),value=value))
    os._exit(0)
   except BaseException as e:
    try:write(pending,dict(status="WORKER_FAILED",error=type(e).__name__))
    except BaseException:pass
    os._exit(1)
  while not poll():
   if cancel[0]:raise InterruptedError("stage cancelled")
   if time.monotonic()-start>=seconds:raise TimeoutError("stage deadline")
   monitor();time.sleep(.02)
  need(os.WIFEXITED(status) and os.WEXITSTATUS(status)==0,"stage worker failed")
  need(not group_alive(),"descendant survived stage")
  need(not cancel[0] and time.monotonic()-start<=seconds,"stage deadline/cancel")
  need(pending.is_file() and pending.stat().st_size<=8<<20,"worker receipt")
  x=json.loads(pending.read_bytes());need(x["status"]=="WORKER_COMPLETE","worker result")
  monitor();restore(x["state"]);monitor()
  write(receipt,dict(status="COMPLETED",elapsed=time.monotonic()-start,worker_pid=pid));return x["value"]
 except BaseException as e:
  stopped=True if pid is None else kill()
  write(receipt,dict(status="FAILED" if stopped else "UNCERTAIN_STOP",error=type(e).__name__,elapsed=time.monotonic()-start,worker_pid=pid))
  raise
 finally:
  for s,v in old.items():signal.signal(s,v)
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=P(d);state={"x":0};ok=lambda:None
  run(lambda:state.update(x=1),p/"ok.json",2,ok,ok,lambda:state,lambda x:state.update(x));assert state["x"]==1
  for name,fn,deadline in (("failure",lambda:(_ for _ in ()).throw(ValueError("fault")),2),("timeout",lambda:time.sleep(20),.1)):
   try:run(fn,p/(name+".json"),deadline,ok,ok,lambda:state,lambda x:state.update(x))
   except (ValueError,TimeoutError):pass
   else:raise AssertionError("failed stage accepted")
   assert json.loads((p/(name+".json")).read_bytes())["status"]=="FAILED"
  # A child with an owned descendant; neither may advance after timeout.
  def descend():
   child=os.fork()
   if child==0:
    signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(30);os._exit(0)
   (p/"desc.pid").write_text(str(child));time.sleep(30)
  try:run(descend,p/"desc.json",.2,ok,ok,lambda:state,lambda x:state.update(x))
  except TimeoutError:pass
  else:raise AssertionError("descendant timeout")
  pid=int((p/"desc.pid").read_text());proc=P("/proc")/str(pid)/"stat"
  assert not proc.exists() or proc.read_text().rsplit(")",1)[1].split()[0]=="Z"
 print("PASS owned stage state handoff, worker failure, timeout and owned descendant stop; uninterruptible kernel stop remains fail-closed uncertain")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
