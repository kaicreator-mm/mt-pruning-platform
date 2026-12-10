"""Finite controller-owned source-host batch, independent of SSH lifetime.
No restart or replay. Existing trainer and per-segment GPU lease unchanged.
"""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from short_batch import plan
from monitor import sha,check
def durable(p,x):
    with p.open('x') as f:
        json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    fd=os.open(p.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)
def current(snapshot,expected):
    check(snapshot['status']=='IDLE_OR_OTHER_WORK' and not snapshot['active_lease'] and not snapshot['other_lease'],'resource/active state')
    check(snapshot.get('gpu_used_mib')==0 and not snapshot['pending'] and not snapshot['errors'],'source not idle/sealed')
    check(snapshot['evaluation']=='HOLD' and snapshot['kv']=='REJECTED_CONSUMED' and snapshot['planned_updates']==110,'scope drift')
    check(set(snapshot['arms'])==set(expected),'arm drift')
    check(all(snapshot['arms'][k]['verified']==n==snapshot['arms'][k]['attempted'] for k,n in expected.items()),'unexpected arm count')
    check(sum(expected.values())==snapshot['verified_updates']==snapshot['attempted_updates']==snapshot['release_verified_updates'],'unsealed total')
def execute(cfg,out,probe,launch,clock=time.monotonic):
    # Caller owns an exclusive source controller lock. Directory presence
    # consumes the outer dispatch even if a subsequent receipt is incomplete.
    first=probe();current(first,cfg['starting_counts'])
    check({k:v['latest_checkpoint_sha256'] for k,v in first['arms'].items()}==cfg['starting_checkpoint_pins'],'starting checkpoint drift')
    proposal=plan(first,segments=len(cfg['segments']))
    check(proposal['segments']==cfg['segments'],'fixed bounded schedule drift')
    out.mkdir(mode=0o700,exist_ok=False)
    durable(out/'attempt.json',dict(config=cfg,source_snapshot=first))
    counts=dict(cfg['starting_counts']);start=clock()
    phase='before segment';i=0
    try:
        for i,seg in enumerate(cfg['segments'],1):
            if clock()-start>=1950:
                durable(out/'terminal.json',dict(status='CLEAN_TIME_BOUND_STOP',completed=sum(counts.values()),counts=counts))
                return 0
            before=probe();current(before,counts)
            phase='segment '+str(i)
            arm=seg['arm']
            check(seg['start']==counts[arm]+1 and seg['end']==counts[arm]+2<=22,'step scope')
            batch=f"r38-r2-l01-{arm.lower().replace('_','-')}-u{seg['start']}-{seg['end']}-{cfg['batch_id']}"
            durable(out/f'{i:02}.attempt.json',dict(segment=seg,batch=batch,before=before))
            rc=launch(batch,arm,out/f'{i:02}.stdout',out/f'{i:02}.stderr')
            check(rc==0,'lease or trainer exit '+str(rc))
            target={**counts,arm:seg['end']}
            after=probe();current(after,target)
            durable(out/f'{i:02}.result.json',dict(batch=batch,rc=rc,after=after))
            counts=target
            print('ACTUAL_SEGMENT_PASS',arm,seg['end'],sum(counts.values()),flush=True)
        durable(out/'terminal.json',dict(status='PASS_FIXED_BATCH',completed=sum(counts.values()),counts=counts))
        return 0
    except BaseException as exc:
        durable(out/'terminal.json',dict(status='HOLD_NO_REPLAY',phase=phase,segment=i,last_reconciled=sum(counts.values()),counts=counts,error_type=type(exc).__name__,error=str(exc)[:500]))
        raise
def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);a.add_argument('--config-sha',required=True);args=a.parse_args()
    os.umask(0o077)
    check(sha(args.config)==args.config_sha,'exact config hash')
    cfg=json.loads(args.config.read_text())
    check(cfg['schema']=='r38-r2-l01-source-batch/v1' and cfg['batch_id']=='source-v1','bounded batch identity')
    home=Path.home();stage=home/'.cache/mt-pruning/r38-r2-l01-matched-v1'
    ops=home/'.cache/mt-pruning/r38-r2-l01-supervision-v1'
    monitor=ops/'monitor.py'
    check(sha(monitor)==cfg['monitor_sha256'],'monitor drift')
    check(sha(stage/'continuation-authority.json')==cfg['authority_sha256'],'training authority drift')
    check(sha(Path(__file__))==cfg['source_controller_sha256'],'controller code drift')
    check(sha(Path(__file__).with_name('short_batch.py'))==cfg['planner_sha256'],'planner drift')
    check(not (stage/'eval').exists(),'evaluation hold')
    out=ops/'source-batch-v1'
    def probe():
        return json.loads(subprocess.check_output([sys.executable,'-B',str(monitor)],text=True,timeout=30))
    def launch(batch,arm,stdout,stderr):
        script=home/'audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh'
        python=home/'.cache/mt-pruning/r29-k64-qlora-feas-v1/venv/bin/python'
        with stdout.open('xb') as o,stderr.open('xb') as e:
            return subprocess.run([str(script),'run','--holder',batch,'--project','mt-pruning-platform','--batch',batch,'--kind','gpu','--max-minutes','25','--hold-akg-lock','--',str(python),'-B',str(stage/'scripts/r38_r2/l01/run_packed.py'),'train','--stage',str(stage),'--batch',batch,'--arm',arm,'--updates','2'],cwd=stage,stdout=o,stderr=e).returncode
    with (ops/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return execute(cfg,out,probe,launch)
if __name__=='__main__':sys.exit(main())
