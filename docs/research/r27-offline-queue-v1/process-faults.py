"""Synthetic owned-process fault injection; never touches any other process."""
import importlib.util,pathlib,os,sys,signal,time,tempfile,threading
P=pathlib.Path
sp=importlib.util.spec_from_file_location("supervised",P(__file__).with_name("supervised-wave.py"));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
def live(pid):
 try:
  stat=(P("/proc")/str(pid)/"stat").read_text();return stat.rsplit(")",1)[1].split()[0]!="Z"
 except FileNotFoundError:return False
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=P(d);env={"PATH":"/usr/bin:/bin","LANG":"C"};exe=sys.executable
  # Descendant deliberately ignores TERM. Parent and descendant are owned by supervisor.
  child="import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(30)"
  marker=p/"descendant.pid"
  code="import subprocess,sys,time,pathlib; p=subprocess.Popen([sys.executable,'-c',"+repr(child)+"]);pathlib.Path("+repr(str(marker))+").write_text(str(p.pid));time.sleep(30)"
  r=m.run([exe,"-c",code],p/"timeout",env,.5,preflight=lambda:None);assert r["status"]=="TIMEOUT" and marker.exists()
  assert not live(int(marker.read_text()))
  # SIGINT to this synthetic parent during active run; handler only sets cancellation flag.
  tm=threading.Timer(.25,lambda:os.kill(os.getpid(),signal.SIGINT));tm.start()
  try:r=m.run([exe,"-c","import time;time.sleep(30)"],p/"cancel",env,5,preflight=lambda:None);assert r["status"]=="CANCELLED"
  finally:tm.cancel();tm.join()
  # Inject failure at second preflight immediately before spawn.
  n=[0]
  def deny():
   n[0]+=1
   if n[0]==2:raise ValueError("second preflight")
  r=m.run([exe,"-c","raise AssertionError('must not spawn')"],p/"preflight",env,3,preflight=deny)
  assert r["status"]=="EXCEPTION:ValueError" and r["owned_group"] is None
  # Start failure must have terminal receipt, not false exit success.
  r=m.run(["/nonexistent/r27-synthetic-binary"],p/"spawnfail",env,2,preflight=lambda:None)
  assert r["status"]=="EXCEPTION:FileNotFoundError" and (p/"spawnfail/process.json").exists()
  r=m.run([exe,"-c","import os;os.write(1,b'x'*100001);os.write(2,b'y'*100001)"],p/"burst",env,3,preflight=lambda:None,max_log_bytes=10)
  assert r["status"]=="LOG_BUDGET_EXCEEDED" and sum((p/"burst"/f).stat().st_size for f in ("stdout.log","stderr.log"))<=10
 print("PASS hard combined log cap, owned descendant timeout/kill, SIGINT cancellation, second-preflight denial, spawn failure; no real process dispatch")
if __name__=="__main__":
 assert sys.argv[1:]==["--selftest"];selftest()
