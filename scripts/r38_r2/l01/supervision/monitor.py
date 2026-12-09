"""Read-only L01 supervision. No torch, model loading, dispatch, or writes.
Run on the source host via local agent's existing SSH route. Stdout metadata only.
"""
import argparse,hashlib,json,math,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
PLAN='ae76b29ca2d19a73ce0716790d6ca1f79689720fd51db20bcb0b43f6b3889802'
GATE='d0eb95261b5b51522e9494177cacdbabbc58791e530814af25820602c1b92832'
ARMS=('L15_18_LOOP','L15_18_PAR','L3_LOOP','L3_PAR','L3_RESIDUAL')
DEFAULT=Path.home()/'.cache/mt-pruning/r38-r2-l01-matched-v1'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def read(p):return json.loads(p.read_text())
def check(v,reason):
    if not v:raise ValueError(reason)
def finite(v):return type(v) in (int,float) and math.isfinite(v)
def lease_state(path):
    try:s=path.read_text()
    except FileNotFoundError:return None
    try:return json.loads(s)
    except json.JSONDecodeError:
        bad='"mt_units":'+chr(34)*4
        if s.count(bad)==1:return json.loads(s.replace(bad,'"mt_units":'+chr(34)*2))
        raise
def releases(path):
    result={};malformed=0
    for line in path.read_bytes().splitlines():
        try:x=json.loads(line)
        except (ValueError,UnicodeError):
            malformed+=1;continue
        if x.get('event')=='release' and x.get('project')=='mt-pruning-platform':
            result.setdefault(x['unit'],[]).append(x)
    return result,malformed
def inspect(stage,lease,terminal,now):
    check(sha(stage/'bounded-plan.json')==PLAN,'plan pin drift')
    check(sha(stage/'continuation-authority.json')==GATE,'authority pin drift')
    plan=read(stage/'bounded-plan.json');gate=read(stage/'continuation-authority.json')
    check(plan['total_optimizer_steps']==110 and plan['max_new_generation_requests']==192,'budget drift')
    check(gate['review_id']==7558885338 and gate['controller_id']==7558941148 and gate['status']=='CONTROLLER_ACCEPTED_ACTUAL_PREFLIGHT_ALL_ARMS','admission drift')
    for name,h in gate['source_hashes'].items():check(sha(stage/name)==h,'source hash drift '+name)
    check(not (stage/'eval').exists(),'evaluation path exists while evaluation HOLD')
    check(read(stage/'kv-forced-prefix-diagnostic-v1/terminal.json')['status']=='HOLD_NUMERICAL_OR_ARGMAX_MISMATCH','KV negative state drift')
    arms={a['id']:a for a in plan['arms'] if a['updates']}
    check(set(arms)==set(ARMS) and all(x['updates']==22 for x in arms.values()),'arm drift')
    owned=bool(lease and lease.get('project')=='mt-pruning-platform' and lease.get('kind')=='gpu' and str(lease.get('batch','')).startswith('r38-r2-l01-'))
    active=lease['unit'] if owned else None
    errors=[];progress={};verified=sealed=attempted=0;pending=[]
    if owned:
        try:
            if now>datetime.fromisoformat(lease['deadline_utc'].replace('Z','+00:00')):errors.append('LEASE_DEADLINE_EXCEEDED')
        except (ValueError,KeyError):errors.append('LEASE_DEADLINE_INVALID')
    for arm in ARMS:
        d=stage/'runs'/arm;prev_missing=False;count=done=0;last=None;peak=0;wall=0;loss={'my-zh':[],'zh-my':[]}
        try:
            check(sha(d/'02.pt')==gate['preflight_checkpoints'][arm] and sha(d/'02.result.json')==gate['preflight_receipts'][arm],'preflight drift')
            for i in range(1,23):
                a=d/f'{i:02}.attempt.json';r=d/f'{i:02}.result.json';ck=d/f'{i:02}.pt'
                exists=a.exists()
                if not exists:
                    check(not r.exists() and not ck.exists() and not ck.with_suffix('.partial').exists(),f'{i}: artifact without attempt')
                    prev_missing=True;continue
                check(not prev_missing,f'{i}: gap in attempts')
                count+=1;attempted+=1
                try:att=read(a)
                except (ValueError,OSError):
                    if owned and not r.exists():pending.append(f'{arm}:{i}:attempt-write');continue
                    raise
                s=plan['fit_schedule'][i-1]
                check(att['arm']==arm and att['update']==i and att['plan_sha256']==PLAN and att['schedule_sha256']==hashlib.sha256(canon(s)).hexdigest(),f'{i}: attempt identity')
                unit=att['lease'];end=terminal.get(unit,[])
                check(len(end)<=1,f'{i}: duplicate releases')
                if not r.exists():
                    check(unit==active and not end,f'{i}: incomplete consumed attempt outside active lease')
                    pending.append(f'{arm}:{i}:in-flight');continue
                try:x=read(r)
                except (ValueError,OSError):
                    if unit==active and not end:pending.append(f'{arm}:{i}:result-write');continue
                    raise
                check(ck.is_file() and sha(ck)==x['checkpoint_sha256'],f'{i}: checkpoint digest')
                check(x['arm']==arm and x['update']==i and x['lease']==unit and x['plan_sha256']==PLAN,f'{i}: result identity')
                check(x['groups']==10 and x['tokens']==s['tokens'] and x['forward_routed_expert_calls']==8*(47+arms[arm]['extra_physical_block_visits'])*s['tokens'],f'{i}: workload mismatch')
                check(len(x['losses'])==10,f'{i}: loss rows')
                for row,g in zip(x['losses'],s['groups']):
                    check(row['direction']==g['direction'] and row['tokens']==g['tokens'] and row['response_tokens']==g['response_tokens'] and finite(row['loss']),f'{i}: fit order/loss mismatch')
                g=x['grads'];check(set(g)=={'A','B','g','b'} and all(finite(v) and v>=0 for v in g.values()) and g['g']+g['b']>0,f'{i}: invalid gradient')
                check((g['A']==g['B']==0) if i==1 else (g['A']>0 and g['B']>0),f'{i}: adapter gradient transition')
                m=x['memory'];check(0<m['peak_allocated_mib']<=m['peak_reserved_mib']<=15000,f'{i}: memory gate')
                check(finite(x['wall_seconds']) and x['wall_seconds']>0,f'{i}: timing')
                verified+=1;done+=1
                if end:
                    check(end[0]['rc']==0 and end[0]['tree_terminated'] is True,f'{i}: unsuccessful release')
                    sealed+=1
                else:
                    check(unit==active,f'{i}: missing terminal lease')
                    pending.append(f'{arm}:{i}:result-pending-release')
                last=x['checkpoint_sha256'];peak=max(peak,m['peak_reserved_mib']);wall+=x['wall_seconds']
                for row in x['losses']:loss[row['direction']].append(row['loss'])
            check(not any(p.name[:2].isdigit() and int(p.name[:2])>22 for p in d.iterdir()),'out-of-budget artifact')
        except (ValueError,OSError,KeyError,TypeError,AssertionError) as exc:errors.append(f'{arm}: {exc}')
        progress[arm]=dict(attempted=count,verified=done,latest_checkpoint_sha256=last,peak_reserved_mib=peak,update_wall_seconds=round(wall,3),mean_group_training_ce={k:round(sum(v)/len(v),6) if v else None for k,v in loss.items()})
    check(attempted<=110 and verified<=attempted,'aggregate cap')
    return dict(status='HOLD_ALERT' if errors else 'RUNNING' if owned else 'IDLE_OR_OTHER_WORK',verified_updates=verified,release_verified_updates=sealed,attempted_updates=attempted,planned_updates=110,arms=progress,pending=pending,errors=errors,active_lease=active,active_batch=lease.get('batch') if owned else None,other_lease=bool(lease and not owned),evaluation='HOLD',kv='REJECTED_CONSUMED',allowed_action='READ_ONLY_REPORT_NO_DISPATCH')
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,default=DEFAULT);p.add_argument('--lease-dir',type=Path,default=Path.home()/'.cache/v100-shared-lease');args=p.parse_args()
    now=datetime.now(timezone.utc)
    try:
        l1=lease_state(args.lease_dir/'lease.json')
        terminal,malformed=releases(args.lease_dir/'history.ndjson')
        report=inspect(args.stage,l1,terminal,now)
        l2=lease_state(args.lease_dir/'lease.json')
        if l1!=l2:
            report=dict(status='RESCAN',reason='lease changed during read-only snapshot',allowed_action='READ_ONLY_REPORT_NO_DISPATCH')
        else:
            report['malformed_history_rows_observed']=malformed
            # Query only device telemetry, no CUDA context or compute allocation.
            try:
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=5).strip().split(',')
                report['gpu_used_mib']=int(raw[0]);report['gpu_util_pct']=int(raw[1])
            except (OSError,subprocess.SubprocessError,ValueError,IndexError):report['gpu_telemetry']='UNAVAILABLE'
    except (ValueError,OSError,KeyError,TypeError,AssertionError) as exc:
        report=dict(status='HOLD_ALERT',errors=[str(exc)],allowed_action='READ_ONLY_REPORT_NO_DISPATCH')
    report['utc']=now.isoformat();print(json.dumps(report,sort_keys=True,allow_nan=False))
    return 2 if report['status']=='HOLD_ALERT' else 0
if __name__=='__main__':sys.exit(main())
