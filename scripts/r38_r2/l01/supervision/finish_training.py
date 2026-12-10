"""One finite source-owned continuation through the original 110 updates.
Wait for v4 without GPU; no automatic retries, no evaluation dispatch.
"""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
from source_batch_v4 import durable,current
from monitor import sha,check
ARMS=('L15_18_LOOP','L15_18_PAR','L3_LOOP','L3_PAR','L3_RESIDUAL')
MAX_SECONDS=43200
LEASE_SECONDS=1500
MARGIN_SECONDS=150
def remaining(counts):
    check(set(counts)==set(ARMS) and all(type(n)==int and 12<=n<=22 and n%2==0 for n in counts.values()),'remaining scope')
    n=dict(counts);work=[]
    while sum(n.values())<110:
        arm=min((k for k in ARMS if n[k]<22),key=n.get)
        work.append(dict(arm=arm,start=n[arm]+1,end=n[arm]+2,updates=2));n[arm]+=2
    check(len(work)<=25,'remaining budget')
    return work

def predecessor(root,cfg,snapshot):
    t=json.loads((root/'terminal.json').read_text())
    check(t['status'] in ('PASS_FIXED_BATCH','CLEAN_TIME_BOUND_STOP'),'predecessor HOLD')
    old=json.loads((root/'attempt.json').read_text())
    check(old['config']==cfg,'predecessor config mismatch')
    counts=dict(cfg['starting_counts'])
    pins=dict(cfg['starting_checkpoint_pins'])
    n=0
    for i,seg in enumerate(cfg['segments'],1):
        a=root/f'{i:02}.attempt.json';r=root/f'{i:02}.result.json'
        check(a.exists()==r.exists(),'predecessor incomplete segment')
        if not a.exists():break
        att=json.loads(a.read_text());res=json.loads(r.read_text())
        check(att['segment']==seg and res['batch']==att['batch'] and res['rc']==0,'predecessor receipt drift')
        current(att['before'],counts)
        check({k:v['latest_checkpoint_sha256'] for k,v in att['before']['arms'].items()}==pins,'predecessor input pins drift')
        counts[seg['arm']]=seg['end']
        current(res['after'],counts)
        pins={k:v['latest_checkpoint_sha256'] for k,v in res['after']['arms'].items()}
        n=i
    check(len(list(root.glob('*.attempt.json')))==n and len(list(root.glob('*.result.json')))==n,'predecessor noncontiguous receipts')
    check(t['counts']==counts and t['completed']==sum(counts.values()),'predecessor terminal mismatch')
    check(t['status']!='PASS_FIXED_BATCH' or n==len(cfg['segments']),'incomplete PASS')
    current(snapshot,counts)
    check({k:v['latest_checkpoint_sha256'] for k,v in snapshot['arms'].items()}==pins,'current predecessor checkpoint drift')
    return counts

def run(out,counts,probe,launch,*,clock=time.monotonic,start=None):
    start=clock() if start is None else start
    counts=dict(counts);work=remaining(counts);i=0;phase='before segment'
    try:
        for i,seg in enumerate(work,1):
            check(clock()-start<MAX_SECONDS-LEASE_SECONDS-MARGIN_SECONDS,'outer time bound')
            before=probe();current(before,counts)
            phase=f'segment {i}'
            arm=seg['arm']
            batch=f"r38-r2-l01-{arm.lower().replace('_','-')}-u{seg['start']}-{seg['end']}-finish-v1"
            durable(out/f'{i:02}.attempt.json',dict(segment=seg,batch=batch,before=before))
            rc=launch(batch,arm,out/f'{i:02}.stdout',out/f'{i:02}.stderr')
            check(rc==0,'lease or trainer exit '+str(rc))
            target={**counts,arm:seg['end']}
            after=probe();current(after,target)
            durable(out/f'{i:02}.result.json',dict(batch=batch,rc=rc,after=after))
            counts=target
            print('ACTUAL_SEGMENT_PASS',arm,seg['end'],sum(counts.values()),flush=True)
        final=probe();current(final,{k:22 for k in ARMS})
        durable(out/'terminal.json',dict(status='PASS_ALL_ORIGINAL_TRAINING',completed=110,counts=counts,final=final,evaluation='HOLD'))
    except BaseException as exc:
        durable(out/'terminal.json',dict(status='HOLD_NO_REPLAY',phase=phase,segment=i,last_reconciled=sum(counts.values()),counts=counts,error_type=type(exc).__name__,error=str(exc)[:500]))
        raise

def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);a.add_argument('--config-sha',required=True);args=a.parse_args()
    os.umask(0o077);start=time.monotonic()
    check(sha(args.config)==args.config_sha,'config hash')
    cfg=json.loads(args.config.read_text());check(cfg['schema']=='r38-r2-l01-finish/v1','schema')
    home=Path.home();ops=home/'.cache/mt-pruning/r38-r2-l01-supervision-v1';stage=home/'.cache/mt-pruning/r38-r2-l01-matched-v1'
    for name,h in cfg['ops_pins'].items():check(sha(ops/name)==h,'ops pin '+name)
    check(sha(stage/'continuation-authority.json')==cfg['authority_sha256'],'authority drift')
    check(not (stage/'eval').exists(),'evaluation hold')
    out=ops/'finish-training-v1';out.mkdir(mode=0o700,exist_ok=False)
    durable(out/'dispatch.json',dict(config_sha256=args.config_sha,scope='remaining original 110 only',predecessor='source-batch-v4'))
    def probe():return json.loads(subprocess.check_output([sys.executable,'-B',str(ops/'monitor.py')],text=True,timeout=30))
    def launch(batch,arm,stdout,stderr):
        script=home/'audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh'
        python=home/'.cache/mt-pruning/r29-k64-qlora-feas-v1/venv/bin/python'
        with stdout.open('xb') as o,stderr.open('xb') as e:
            return subprocess.run([str(script),'run','--holder',batch,'--project','mt-pruning-platform','--batch',batch,'--kind','gpu','--max-minutes','25','--hold-akg-lock','--',str(python),'-B',str(stage/'scripts/r38_r2/l01/run_packed.py'),'train','--stage',str(stage),'--batch',batch,'--arm',arm,'--updates','2'],cwd=stage,stdout=o,stderr=e).returncode
    try:
        while True:
            raw=subprocess.check_output(['systemctl','--user','show','mt-pruning-l01-controller-v4.service','-p','SubState','-p','ExecMainStatus','-p','Result'],text=True,timeout=10)
            state=dict(x.split('=',1) for x in raw.splitlines() if '=' in x)
            if state.get('SubState')=='exited':
                check(state.get('ExecMainStatus')=='0' and state.get('Result')=='success','predecessor failed');break
            check(state.get('SubState')=='running' and time.monotonic()-start<3600,'predecessor unavailable or wait bound')
            time.sleep(15)
        with (ops/'controller.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            prior=json.loads((ops/'source-batch-v4.json').read_text())
            snapshot=probe()
            counts=predecessor(ops/'source-batch-v4',prior,snapshot)
            durable(out/'handoff.json',dict(counts=counts,source_snapshot=snapshot,predecessor_terminal_sha256=sha(ops/'source-batch-v4/terminal.json'),segments=remaining(counts)))
            run(out,counts,probe,launch,start=start)
    except BaseException as exc:
        if not (out/'terminal.json').exists():durable(out/'terminal.json',dict(status='HOLD_NO_REPLAY',phase='predecessor handoff',error_type=type(exc).__name__,error=str(exc)[:500]))
        raise
if __name__=='__main__':main()
