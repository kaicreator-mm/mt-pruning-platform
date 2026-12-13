"""Owner-approved no-worker queue migration. Original workers and actual prerequisite gates retained.
Two phases: stage and CPU preflight; then explicit migrate. Never stop an acquired worker."""
import pathlib,subprocess,json,hashlib,os,sys,time,re,ast,datetime
R=pathlib.Path('/home/cc/.cache/mt-pruning')
LD=pathlib.Path('/home/cc/.cache/v100-shared-lease')
Q=R/'r38r4-priority-queue-20261214-v1'
PY=R/'r29-k64-qlora-feas-v1/venv/bin/python'
LONG='el03-r38-r4-long-context-v1.service'
UNIT='el03-r38-r4-priority-queue-v1.service'
SPEC=[["numeric","numeric-contrast-v2","r38r4-numeric-contrast-20261214-v2","numeric_contrast_successor.py","171f6bfc8fdcbecbdfe6c0209563043625f47e6e44996a573c35016ffbb35ab7","r38r4-numeric-contrast-20261214-v3","r38r4-numeric-contrast-20261214-v3","45d99d6165eb4825b24a951f4fbff9c3"],["engram","engram-position-v1","r38r4-engram-position-20261214-v1","engram_position.py","01c0243bd10adf12194f94705e2cdb7c6f3b18ba79dabbe12057ca8768a234d4","r38r4-engram-position-20261214-v2","r38r4-engram-position-20261214-v2","aeca9459781e4981b6d43c462f03d913"],["loop","loop-semantic-v1","r38r4-loop-semantic-20261214-v1","loop_semantic.py","9f2720bc55b6db0ebc08881b92902fa2616186e1f2fb3247fa6fb16fe5fa0c6d","r38r4-loop-semantic-20261214-v2","r38r4-loop-semantic-20261214-v2","74770c85a27d4250be4cfe1d2d05e093"],["native_numeral","native-numeral-v1","r38r4-native-numeral-controller-20261214-v1","native_numeral.py","88b69354bd55ec806e6a351581e7a53cb98e727230d2cfd7658cbf6bdbd46cee","r38r4-native-numeral-controller-20261214-v2","r38r4-native-numeral-20261214-v2","4bbc35f9f3c745d785168da4e5ad23ee"],["route","numeral-route-v1","r38r4-numeral-route-20261214-v1","numeral_route.py","15b51699b488c2659e84eb6a34fb5214fcb3aa58931e7c74d2535c2351d0d830","r38r4-numeral-route-20261214-v2","r38r4-numeral-route-20261214-v2","dde0c62fb7cd4a4597fdee4fb633bd41"],["native_long","native-longtext-v1","r38r4-native-longtext-controller-20261214-v1","native_longtext.py","d010ce73c8386037f17245546ca3c39ca370bb00e2bc89fa48fb7f023e11ccaf","r38r4-native-longtext-controller-20261214-v2","r38r4-native-longtext-20261214-v2","745ad605a3cc41d09c6594150ad8c1f6"],["eos","long-eos-v1","r38r4-long-eos-20261214-v1","long_eos.py","3c5725b4e11183ca5589147f7611ca095c7ad8621b95410bb6f85c23bea4ddb6","r38r4-long-eos-20261214-v2","r38r4-long-eos-20261214-v2","aa49c417c95e451387491990e20d76d1"],["segment","native-segment-v1","r38r4-native-segment-controller-20261214-v1","native_segment.py","b5ec87c662371b546be78d22de8a60e197b3392a7a0de09f7e72d5f9f5d9c990","r38r4-native-segment-controller-20261214-v2","r38r4-native-segment-20261214-v2","ff2c6ee06abd4414b05024e7d327d241"]]
def need(x,m):
    if not x:raise RuntimeError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(p.read_text())
def write(p,v):
    with p.open('x') as f:json.dump(v,f,ensure_ascii=False,allow_nan=False);f.write('\n')
def log(v):
    v={'utc':now(),**v}
    with (Q/'events.ndjson').open('a') as f:f.write(json.dumps(v,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
    print(json.dumps(v,ensure_ascii=False),flush=True)
def show(u):
    return dict(x.split('=',1) for x in subprocess.check_output(['systemctl','--user','show',u,'-p','ActiveState','-p','MainPID','-p','InvocationID','-p','ControlGroup'],text=True,timeout=10).splitlines() if '=' in x)
def unit(s):return 'el03-r38-r4-'+s[1]+'.service'
def lease():
    return json.loads((LD/'lease.json').read_text().replace('""""','""'))
def history():return (LD/'history.ndjson').read_text()
def old_check(s,active=True):
    k,u,d,f,h,nd,nb,iv=s;p=R/d;c=read(p/'controller.json');b=c['batch']
    need(sha(p/f)==h and c['status'] in ('WAITING_RESOURCE','WAITING_PREVIOUS_AND_RESOURCE'),'old identity '+k)
    need(not (p/'terminal.json').exists() and not list(p.glob('*.result.json')) and not (p/'result.json').exists() and b not in history(),'old not no-worker '+k)
    if '-controller-' in d:need(not (R/b).exists(),'native output already exists '+k)
    st=show(unit(s))
    if active:need(st['ActiveState']=='active' and st['InvocationID']==iv and int(st['MainPID'])>0,'old unit changed '+k)
    return b,st
def change(s):
    k,u,d,f,h,nd,nb,iv=s;p=R/d;raw=(p/f).read_text()
    old=read(p/'controller.json')['batch']
    name='RUN' if '-controller-' in d else 'BATCH'
    a=name+"='"+old+"'";b=name+"='"+nb+"'"
    need(raw.count(a)==1,'batch assignment '+k)
    v=raw.replace(a,b,1)
    if k=='numeric':
        # Old v1 no-worker check remains; this new dispatch also proves v2 never executed.
        v=v.replace('    prior_no_worker();pin_small()','    prior_no_worker();pin_small()\n    need(json.loads((ROOT/\'r38r4-numeric-contrast-20261214-v2\'/\'terminal.json\').read_text())[\'status\']==\'SUPERSEDED_QUEUE_NO_WORKER\',\'v2 handoff\')',1)
    elif k=='loop':
        v=v.replace("PREVIOUS=ROOT/'r38r4-numeric-contrast-20261214-v1'","PREVIOUS=ROOT/'r38r4-numeric-contrast-20261214-v3'",1)
        # This prior terminal is ordering only; independent loop diagnostic still runs if numeric fails.
    else:
        v,n=re.subn(r'^PREVIOUS=.*$', 'PREVIOUS=()', v, count=1, flags=re.M);need(n==1,'previous list '+k)
    if k=='engram':
        v=v.replace("NUMERIC=ROOT/'r38r4-numeric-contrast-20261214-v1'","NUMERIC=ROOT/'r38r4-numeric-contrast-20261214-v3'",1)
        v=v.replace("    rr=json.loads((NUMERIC/'result.json').read_text())['rows']\n    need(len(rr)==18 and all(r['arm'] in ('BASE','NGRAM','HIERARCHICAL') for r in rr),'numeric result shape')",
"""    nt=json.loads((NUMERIC/'terminal.json').read_text())
    nr=json.loads((NUMERIC/'result.json').read_text());rr=nr['rows']
    release=nt.get('release') or {}
    need(nt.get('rc')==0 and release.get('batch')=='r38r4-numeric-contrast-20261214-v3' and release.get('rc')==0 and release.get('tree_terminated') is True,'numeric exact release')
    need(nr.get('status')=='DEVELOPMENT_DIAGNOSTIC_COMPLETE' and nr.get('training_steps')==0 and nr.get('free_generation_requests')==0 and nr.get('promotion_eligible') is False,'numeric scope')
    need(len(rr)==18 and {(r['case'],r['arm']) for r in rr}=={(i,a) for i in range(6) for a in ('BASE','NGRAM','HIERARCHICAL')},'numeric exact row set')
    need(all(len(r['alternatives'])==2 and [x['label'] for x in r['alternatives']]==['correct','wrong'] for r in rr),'numeric paired alternatives')""",1)
        need('numeric exact release' in v,'engram strengthened guard')
    if k=='native_long':v=v.replace("NATIVE=R/'r38r4-native-numeral-controller-20261214-v1'","NATIVE=R/'r38r4-native-numeral-controller-20261214-v2'",1)
    if k=='segment':
        v=v.replace("NATIVE_CTRL=R/'r38r4-native-longtext-controller-20261214-v1'","NATIVE_CTRL=R/'r38r4-native-longtext-controller-20261214-v2'",1).replace("NATIVE_RUN=R/'r38r4-native-longtext-20261214-v1'","NATIVE_RUN=R/'r38r4-native-longtext-20261214-v2'",1)
    # Require identical executable worker/preflight logic, only module-level identity / dependency and controller changes.
    a,b=ast.parse(raw),ast.parse(v)
    def func(t,n):return ast.dump(next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name==n),include_attributes=False)
    for n in ('worker','preflight'):need(func(a,n)==func(b,n),'worker/preflight altered '+k)
    return v
def stage():
    need(not Q.exists(),'queue already exists')
    for s in SPEC:old_check(s);need(not (R/s[5]).exists() and s[6] not in history(),'new identity already used')
    Q.mkdir(mode=0o700);manifest=[]
    for s in SPEC:
        k,u,d,f,h,nd,nb,iv=s
        p=R/nd;p.mkdir(mode=0o700);f=p/f;f.write_text(change(s));f.chmod(0o600)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
        r=subprocess.run([str(PY),'-B',str(f),'preflight'],env=env,capture_output=True,text=True,timeout=90)
        receipt=dict(key=k,old_dir=d,old_unit=unit(s),old_invocation=iv,old_source_sha256=h,new_dir=nd,new_batch=nb,source=str(f),sha256=sha(f),preflight_rc=r.returncode,stdout=r.stdout,stderr=r.stderr)
        write(p/'queue-preflight-receipt.json',receipt);log(dict(event='PREFLIGHT',**receipt))
        need(r.returncode==0 and 'CPU_PREFLIGHT_PASS' in r.stdout,'preflight '+k)
        manifest.append(receipt)
    write(Q/'manifest.json',manifest)
    log(dict(event='STAGED',count=len(manifest)))
def migrate():
    m=read(Q/'manifest.json');need(len(m)==8 and not (Q/'migration.json').exists(),'stage or migration identity')
    for s,rec in zip(SPEC,m):
        need(sha(pathlib.Path(rec['source']))==rec['sha256'] and rec['preflight_rc']==0,'new preflight pin')
        t=R/s[2]/'terminal.json'
        if t.exists():
            prior=read(t)
            need(prior.get('status')=='SUPERSEDED_QUEUE_NO_WORKER' and prior.get('new_batch')==rec['new_batch'] and prior.get('new_source_sha256')==rec['sha256'] and prior.get('old_invocation')==s[7] and show(unit(s))['ActiveState'] in ('inactive','failed') and prior['old_batch'] not in history(),'invalid previous partial migration')
        else:old_check(s)
    # Require existing long-context lease throughout the short migration. No worker may be interrupted.
    initial=lease();need(initial['holder']=='mt-r38r4-long-context' and initial['project']=='mt-pruning-platform','not protected by current long-context lease')
    old=[]
    for s,rec in zip(SPEC,m):
        t=R/s[2]/'terminal.json'
        if t.exists():
            record=read(t);old.append(record);log(dict(event='RECOVERED_SUPERSEDED_RECEIPT',**record));continue
        b,st=old_check(s);v=lease();need(v['batch']==initial['batch'] and v['holder']==initial['holder'],'lease changed before cancellation')
        # Freeze only the exact waiting controller main PID, not the active GPU worker or a process group.
        # Verify no acquired lease and no child process before stopping the exact waiting unit.
        pid=int(st['MainPID'])
        children=pathlib.Path('/proc')/str(pid)/'task'/str(pid)/'children'
        # Poll for a child-free wait interval, never interrupt a live lease subprocess.
        for _ in range(40):
            need(lease()['batch']==initial['batch'] and b not in history(),'lease changed while waiting for controller')
            os.kill(pid,19)
            time.sleep(.05)
            if not children.read_text().strip():break
            os.kill(pid,18);time.sleep(.25)
        else:raise RuntimeError('controller did not reach child-free wait')
        try:
            current=show(unit(s))
            need(current['MainPID']==str(pid) and current['InvocationID']==s[7],'controller identity changed')
            need(not children.read_text().strip(),'controller has child, refuse cancellation')
            need(b not in history() and lease()['batch']==initial['batch'],'lease changed or worker acquired')
            # Resume only after scheduling stop is queued; systemd stops the waiting process, not any worker.
            subprocess.run(['systemctl','--user','stop','--no-block',unit(s)],check=True,timeout=10)
        finally:
            try:os.kill(pid,18)
            except ProcessLookupError:pass
        for _ in range(100):
            if show(unit(s))['ActiveState'] in ('inactive','failed'):break
            time.sleep(.1)
        need(show(unit(s))['ActiveState'] in ('inactive','failed') and b not in history(),'stop not clean '+s[0])
        record=dict(status='SUPERSEDED_QUEUE_NO_WORKER',old_batch=b,old_unit=unit(s),old_invocation=s[7],new_batch=rec['new_batch'],new_source_sha256=rec['sha256'],utc=now(),lease_acquired=False,reason='Owner-approved priority and true dependency migration')
        write(R/s[2]/'terminal.json',record);old.append(record);log(dict(event='SUPERSEDED',**record))
    write(Q/'migration.json',dict(utc=now(),current_long_context_batch=initial['batch'],old=old))
    log(dict(event='MIGRATION_COMPLETE',count=len(old)))
def run():
    m=read(Q/'manifest.json');migration=read(Q/'migration.json');need(len(migration['old'])==8,'incomplete migration')
    # Current long-context controller completes normally, including b06 if eligible.
    log(dict(event='WAITING_CURRENT_LONG_CONTEXT',unit=LONG))
    end=time.monotonic()+86400
    while show(LONG)['ActiveState'] not in ('inactive','failed'):
        if time.monotonic()>end:log(dict(event='RESOURCE_DEFERRED_QUEUE_NO_WORKER'));return 4
        time.sleep(30)
    for rec,s in zip(m,SPEC):
        p=pathlib.Path(rec['source']);need(sha(p)==rec['sha256'],'source drift '+s[0])
        need(show(unit(s))['ActiveState'] in ('inactive','failed') and read(R/s[2]/'terminal.json')['status']=='SUPERSEDED_QUEUE_NO_WORKER','old resumed')
        need(rec['new_batch'] not in history() and not (p.parent/'controller.json').exists() and not (p.parent/'terminal.json').exists(),'successor already attempted')
        log(dict(event='NEXT',key=s[0],batch=rec['new_batch']))
        rc=subprocess.call([str(PY),'-B',str(p),'controller'])
        t=p.parent/'terminal.json'
        result=read(t) if t.is_file() else None
        log(dict(event='TERMINAL',key=s[0],batch=rec['new_batch'],rc=rc,receipt=result))
        # No replay. Independent tasks still proceed; their real prerequisite gates decide.
        if result is None:log(dict(event='HOLD_MISSING_TERMINAL',key=s[0],rc=rc))
    log(dict(event='QUEUE_TERMINAL'))
    return 0
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='stage':stage()
    elif sys.argv[1]=='migrate':migrate()
    elif sys.argv[1]=='run':sys.exit(run())
    else:raise SystemExit(64)
