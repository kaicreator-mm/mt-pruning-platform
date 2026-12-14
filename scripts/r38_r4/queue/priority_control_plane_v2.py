"""R38-R4 control-plane-only queue; same pinned controllers and shared lease manager.
No model imports or new worker code; no fit, permission, or resource guard changes.
"""
import ast,datetime,hashlib,json,os,pathlib,re,runpy,subprocess,sys,time
R=pathlib.Path('/home/cc/.cache/mt-pruning')
Q1=R/'r38r4-priority-queue-20261214-v1'
Q2=R/'r38r4-priority-queue-20261214-v2'
LEASE=pathlib.Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LD=pathlib.Path('/home/cc/.cache/v100-shared-lease')
OLD='el03-r38-r4-priority-queue-v1.service'
NEW='el03-r38-r4-priority-queue-v2.service'
OLD_INV='45af924fac8749e198f99351c21de25c'
MANIFEST_SHA='f145d3bed68cb14e8ddbc9cbb91697238329f26cf8b79b6839a5fb5f7feac590'
MIGRATION_SHA='b18cc38193c9088bc4718c3cb94cb874f9808941534f588db2403b88d84a90e6'
LEASE_SHA='29b3efbdc9f751963686f5d7abac112fc20803973fc6f3bdd0aa703a6fe84ad8'
ORDER=('numeric','engram','loop','native_numeral','route','native_long','eos','segment')
LIBS={'datetime','hashlib','json','os','re','struct','subprocess','sys','time','pathlib'}
def need(x,m):
    if not x:raise RuntimeError(m)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
    with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def log(**x):
    x=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**x)
    with (Q2/'events.ndjson').open('a') as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps(x,ensure_ascii=False),flush=True)
def show(u):
    s=subprocess.check_output(['systemctl','--user','show',u,'-p','ActiveState','-p','InvocationID','-p','MainPID'],text=True,timeout=15)
    return dict(x.split('=',1) for x in s.splitlines() if '=' in x)
def inactive(u):return show(u)['ActiveState'] in ('inactive','failed')
def history():return (LD/'history.ndjson').read_text()
def status():
    s=subprocess.check_output([str(LEASE),'status'],text=True,timeout=15)
    try:return json.loads(s)
    except json.JSONDecodeError:
        s=re.sub(r'("(?:mt_units|mt_active_units)":)""""',r'\1""',s)
        s=re.sub(r'("locks":)""([^"\\\r\n]*)""(?=,)',r'\1"\2"',s)
        return json.loads(s)
def resource_free(s,mt):
    return (s['lease'] is None and s['locks_all_free']==1 and s['gpu_used_mib']==0 and s['gpu_compute_apps']==0 and s['mt_procs']==mt and s['mt_active_units']=='' and s['free_bytes']>=12<<30 and s['load1']<6)
def manifest():
    need(sha(Q1/'manifest.json')==MANIFEST_SHA and sha(Q1/'migration.json')==MIGRATION_SHA,'manifest drift')
    need(sha(LEASE)==LEASE_SHA,'shared manager drift')
    m=read(Q1/'manifest.json')
    need(tuple(x['key'] for x in m)==ORDER,'queue order')
    need(len(read(Q1/'migration.json')['old'])==8,'old migration')
    return m
def check_module(p):
    t=ast.parse(p.read_text())
    for n in t.body:
        if isinstance(n,ast.Import):need(all(a.name in LIBS for a in n.names),'nonstdlib top-level import')
        elif isinstance(n,ast.ImportFrom):need(n.module in LIBS,'nonstdlib top-level import')
        elif isinstance(n,ast.If):need(ast.unparse(n.test)=="__name__ == '__main__'",'unexpected top-level control')
        else:need(isinstance(n,(ast.Assign,ast.Expr,ast.FunctionDef)),'unexpected top-level statement')
    c=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='controller']
    need(len(c)==1 and not any(isinstance(n,(ast.Import,ast.ImportFrom)) for n in ast.walk(c[0])),'controller scope')
def load(rec):
    p=pathlib.Path(rec['source'])
    need(sha(p)==rec['sha256'],'worker source drift')
    check_module(p)
    ns=runpy.run_path(str(p),run_name='r38r4_control_plane')
    need(pathlib.Path(ns['__file__'])==p and (ns.get('BATCH') or ns.get('RUN'))==rec['new_batch'],'module identity')
    need(pathlib.Path(ns['LEASE'])==LEASE,'manager identity')
    return ns
def old_guard(rec):
    need(inactive(rec['old_unit']),'old controller active')
    need(read(R/rec['old_dir']/'terminal.json')['status']=='SUPERSEDED_QUEUE_NO_WORKER','old handoff')
def fresh(rec,allow_waiter=False):
    p=pathlib.Path(rec['source']).parent
    need(rec['new_batch'] not in history(),'prior lease history')
    need(not (p/'terminal.json').exists() and not (p/'result.json').exists() and not list(p.glob('*.result.json')),'prior result')
    if allow_waiter:need(read(p/'controller.json')=={'status':'WAITING_RESOURCE','batch':rec['new_batch']},'waiter state')
    else:need(not (p/'controller.json').exists(),'prior controller')
    if rec['key'].startswith('native_') or rec['key']=='segment':need(not (R/rec['new_batch']).exists(),'prior native run')
def check_all():
    m=manifest()
    need(inactive('el03-r38-r4-long-context-v1.service'),'long context active')
    progress=[json.loads(x) for x in (R/'r38r4-long-context-20261213-v1/progress.ndjson').read_text().splitlines()]
    need(len(progress)==6 and all(x['ok'] for x in progress),'long context incomplete')
    for i,rec in enumerate(m):
        old_guard(rec);fresh(rec,allow_waiter=i==0)
        ns=load(rec);(ns.get('pin_small') or ns['check'])()
    return m
def inspect_old(m):
    u=show(OLD);need(u['ActiveState']=='active' and u['InvocationID']==OLD_INV,'old queue identity')
    parent=int(u['MainPID']);need(parent>0,'old main PID')
    children=(pathlib.Path('/proc')/str(parent)/'task'/str(parent)/'children').read_text().split()
    need(len(children)==1,'unexpected queue children')
    child=int(children[0]);d=pathlib.Path('/proc')/str(child)
    argv=d.joinpath('cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    ns=load(m[0]);need(argv==[str(ns['PY']),'-B',m[0]['source'],'controller'],'unexpected child argv')
    need(not d.joinpath('task',str(child),'children').read_text().strip(),'waiter has child')
    s=status();need(resource_free(s,1),'unexpected resource state')
    return dict(old_unit=u,parent=parent,child=child,argv=argv,resource=s,controller_sha=sha(pathlib.Path(m[0]['source']).parent/'controller.json'))
def stage():
    m=check_all();old=inspect_old(m)
    print(json.dumps(dict(scope='CPU_ONLY_CONTROL_PLANE_STAGE',sources=len(m),manifest=MANIFEST_SHA,lease_sha=LEASE_SHA,old=old),ensure_ascii=False))
def activate():
    m=check_all();old=inspect_old(m)
    need(inactive(NEW),'new unit active')
    Q2.mkdir(mode=0o700)
    dump(Q2/'before_stop.json',old)
    subprocess.run(['systemctl','--user','stop',OLD],check=True,timeout=30)
    need(inactive(OLD) and not pathlib.Path('/proc',str(old['child'])).exists(),'old queue not terminated')
    for i,rec in enumerate(m):fresh(rec,allow_waiter=i==0)
    p=pathlib.Path(m[0]['source']).parent
    need(sha(p/'controller.json')==old['controller_sha'],'controller changed')
    saved=p/'controller.v1-no-worker.json';need(not saved.exists(),'old receipt already archived')
    os.rename(p/'controller.json',saved)
    for rec in m:fresh(rec)
    s=status();need(resource_free(s,0),'resource changed during migration')
    dump(Q2/'migration.json',dict(scope='NO_WORKER_CONTROL_PLANE_MIGRATION',old=old,archive=str(saved),archive_sha=sha(saved),manifest_sha=MANIFEST_SHA,lease_sha=LEASE_SHA,resource_after=s))
    subprocess.run(['systemd-run','--user','--unit='+NEW,'-p','KillMode=control-group','-p','Restart=no','/usr/bin/python3','-B',str(pathlib.Path(__file__).resolve()),'run'],check=True,timeout=20)
    print(json.dumps(dict(status='STARTED',new_unit=show(NEW),old_unit=show(OLD)),ensure_ascii=False))
def run():
    m=manifest();receipt=read(Q2/'migration.json')
    need(receipt['manifest_sha']==MANIFEST_SHA and receipt['lease_sha']==LEASE_SHA,'migration identity')
    need(sha(pathlib.Path(receipt['archive']))==receipt['archive_sha'],'archive drift')
    need(inactive(OLD) and inactive('el03-r38-r4-long-context-v1.service'),'old queue active')
    for rec in m:
        old_guard(rec);fresh(rec);ns=load(rec)
        log(event='NEXT',key=rec['key'],batch=rec['new_batch'],execution='IN_PROCESS_STDLIB_CONTROL_PLANE',source_sha256=rec['sha256'])
        try:rc=ns['controller']()
        except Exception as e:
            log(event='CONTROLLER_EXCEPTION',key=rec['key'],batch=rec['new_batch'],error=repr(e))
            raise
        p=pathlib.Path(rec['source']).parent/'terminal.json'
        need(p.is_file(),'missing terminal')
        terminal=read(p)
        log(event='TERMINAL',key=rec['key'],batch=rec['new_batch'],rc=rc,receipt=terminal)
        need(not (LD/'lease.json').exists(),'lease remains after controller')
        need(sha(LEASE)==LEASE_SHA,'manager drift')
    log(event='QUEUE_TERMINAL')
    return 0
if __name__=='__main__':
    os.umask(0o077)
    cmd=sys.argv[1]
    if cmd=='stage':stage()
    elif cmd=='activate':activate()
    elif cmd=='run':sys.exit(run())
    else:raise SystemExit(64)
