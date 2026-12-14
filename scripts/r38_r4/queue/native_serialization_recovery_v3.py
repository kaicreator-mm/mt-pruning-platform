"""Native diagnostic successor after confirmed serialization-only failure.
Keep original evaluation, model, lease guards and predecessor contracts.
"""
import pathlib,hashlib,json,subprocess,runpy,ast,os,fcntl,stat,datetime,sys
R=pathlib.Path('/home/cc/.cache/mt-pruning')
D=R/'r38r4-native-recovery-20261214-v3'
L=pathlib.Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LD=pathlib.Path('/home/cc/.cache/v100-shared-lease')
PY=R/'r29-k64-qlora-feas-v1/venv/bin/python'
OLD='29b3efbdc9f751963686f5d7abac112fc20803973fc6f3bdd0aa703a6fe84ad8'
NEW='94d860a07defdbc509018b231def86be58ec115deacfda0503ec7d4bf59442e3'
UNIT='el03-r38-r4-native-recovery-v3.service'
SPECS=[
 ('native-numeral','native_numeral.py','cabbdc336f4ffe4ae9585672d397f2d748efe176c55fa4b7bcab4f84ab770a20',12),
 ('native-longtext','native_longtext.py','c8dc7f1dbf720d89967fb7a369976c6489de665291032f2363801f923a0f580c',12),
 ('native-segment','native_segment.py','b966b0ec904f550453d51ce6dac6c6dd1121d43bec57c68389022773702e0cbf',8)]
def need(x,m):
 if not x:raise RuntimeError(m)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,ensure_ascii=False);f.write('\n')
def unit(u):
 return dict(x.split('=',1) for x in subprocess.check_output(['systemctl','--user','show',u,'-p','ActiveState','-p','MainPID','-p','InvocationID'],text=True).splitlines() if '=' in x)
def no_active(u):return unit(u)['ActiveState'] in ('inactive','failed')
def log(**x):
 x=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**x)
 with (D/'events.ndjson').open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
 print(json.dumps(x,ensure_ascii=False),flush=True)
def previous():
 need(no_active('el03-r38-r4-priority-queue-v2.service'),'prior queue active')
 q=R/'r38r4-priority-queue-20261214-v2/events.ndjson'
 need(json.loads(q.read_text().splitlines()[-1])['event']=='QUEUE_TERMINAL','prior queue incomplete')
 for i,(k,f,h,n) in enumerate(SPECS):
  old=R/f'r38r4-{k}-controller-20261214-v2'
  need(sha(old/f)==h,'old source drift')
  t=read(old/'terminal.json')
  if i==0:
   rel=t['release'];need(t['status']=='HOLD_NO_REPLAY' and t['rc']==1 and rel['rc']==1 and rel['tree_terminated'] is True,'previous failure identity')
   need(not (R/f'r38r4-{k}-20261214-v2').exists(),'old generation exists')
  else:need(t['status']=='PREREQUISITE_INCOMPLETE_NO_WORKER','old dependency status')
def stage():
 previous();need(sha(L)==OLD and sha(D/'lease.jsonfix.sh')==NEW,'lease identity')
 m=[]
 for k,f,h,n in SPECS:
  o=R/f'r38r4-{k}-controller-20261214-v2';d=R/f'r38r4-{k}-controller-20261214-v3'
  s=(o/f).read_text();t=s
  for key,_,_,_ in SPECS:
   for base in (f'r38r4-{key}-controller-20261214-',f'r38r4-{key}-20261214-'):
    t=t.replace(base+'v2',base+'v3')
  inv=t
  for key,_,_,_ in SPECS:
   for base in (f'r38r4-{key}-controller-20261214-',f'r38r4-{key}-20261214-'):
    inv=inv.replace(base+'v3',base+'v2')
  need(inv==s,'unexpected source change')
  ast.parse(t);d.mkdir(mode=0o700);p=d/f;p.write_text(t)
  a=subprocess.run([str(PY),'-B',str(p),'preflight'],env={**os.environ,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True,timeout=90)
  need(a.returncode==0,'preflight '+k+' '+a.stderr)
  pre=read(d/'preflight.json');need(pre['requests']==n and pre['optimizer_updates']==0 and pre['panel_sha256']==sha(d/'panel.json'),'preflight result')
  need((d/'panel.json').read_bytes()==(o/'panel.json').read_bytes(),'panel differs')
  m.append(dict(key=k,source=str(p),sha256=sha(p),old_source_sha=h,batch=f'r38r4-{k}-20261214-v3',requests=n,preflight=pre))
 dump(D/'native_manifest.json',m);print(json.dumps(m),flush=True)
def status():
 return json.loads(subprocess.check_output([str(D/'lease.jsonfix.sh'),'status'],text=True,timeout=15))
def free(s,locks):
 return s['lease'] is None and s['locks_all_free']==locks and s['gpu_used_mib']==0 and s['gpu_compute_apps']==0 and s['mt_procs']==0 and s['mt_active_units']=='' and s['load1']<6 and s['free_bytes']>=12<<30
def activate():
 previous();need(sha(L)==OLD and sha(D/'lease.original.sh')==OLD and sha(D/'lease.jsonfix.sh')==NEW,'source drift')
 m=read(D/'native_manifest.json')
 need(len(m)==3 and no_active(UNIT),'manifest/queue')
 for x in m:
  p=pathlib.Path(x['source'])
  need(sha(p)==x['sha256'] and not (p.parent/'controller.json').exists() and not (R/x['batch']).exists() and x['batch'] not in (LD/'history.ndjson').read_text(),'new batch not fresh')
 before=status();need(free(before,1),'resource not free')
 paths=[LD/'lease.lock',R/'r23-admissions/pipeline.lock',R/'r23-admissions/batch.lock',pathlib.Path('/home/cc/audio-kg-full-two-r10/manual-full.lock')]
 handles=[]
 try:
  for p in paths:
   f=p.open('r+');handles.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  need(free(status(),0) and sha(L)==OLD,'resource or source changed under lock')
  tmp=L.with_name(L.name+'.r38r4-jsonfix-v3.tmp')
  with tmp.open('xb') as f:f.write((D/'lease.jsonfix.sh').read_bytes())
  tmp.chmod(stat.S_IMODE(L.stat().st_mode))
  os.replace(tmp,L)
  need(sha(L)==NEW,'installed hash')
 finally:
  for f in reversed(handles):f.close()
 after=json.loads(subprocess.check_output([str(L),'status'],text=True,timeout=15))
 dump(D/'deployment.json',dict(original_sha=OLD,new_sha=NEW,before=before,after=after,manifest_sha=sha(D/'native_manifest.json')))
 subprocess.run(['systemd-run','--user','--unit='+UNIT,'-p','KillMode=control-group','-p','Restart=no','/usr/bin/python3','-B',str(pathlib.Path(__file__).resolve()),'run'],check=True)
 print(json.dumps(dict(status='STARTED',unit=unit(UNIT),manager_sha=sha(L))),flush=True)
def run():
 previous();need(sha(L)==NEW,'producer drift')
 receipt=read(D/'deployment.json');need(receipt['manifest_sha']==sha(D/'native_manifest.json'),'manifest drift')
 for rec in read(D/'native_manifest.json'):
  p=pathlib.Path(rec['source']);need(sha(p)==rec['sha256'],'worker drift')
  need(rec['batch'] not in (LD/'history.ndjson').read_text() and not (p.parent/'controller.json').exists(),'prior attempt')
  ns=runpy.run_path(str(p),run_name='r38r4_control_plane')
  need(ns['RUN']==rec['batch'] and ns['LEASE']==L,'identity')
  log(event='NEXT',batch=rec['batch'],source_sha256=rec['sha256'])
  rc=ns['controller']()
  terminal=read(p.parent/'terminal.json');log(event='TERMINAL',batch=rec['batch'],rc=rc,receipt=terminal)
  need(sha(L)==NEW and not (LD/'lease.json').exists(),'producer or lease state')
 log(event='QUEUE_TERMINAL')
if __name__=='__main__':
 os.umask(0o077)
 {'stage':stage,'activate':activate,'run':run}[sys.argv[1]]()
