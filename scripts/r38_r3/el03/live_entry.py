"""EL03 source-host one-shot controller and worker entry.

No admission receipt is issued here. Only an externally independently reviewed
exact bundle, current native Claim and authenticated receipt pins may enter.
The shared lease wrapper owns the transient unit and all cross-project locks.
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from packed_entry import digest,pin_file,need
from bounded_witness_run import durable_json
from refusal_collect import history_snapshot,no_unit_or_worker,collect
from fresh_authority import read_pins
from admission_wait import settle as admission_settle

REPO='kaicreator-mm/mt-pruning-platform'
LEASE=Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LEASE_SHA='29b3efbdc9f751963686f5d7abac112fc20803973fc6f3bdd0aa703a6fe84ad8'
ROOT=Path('/home/cc/.cache/mt-pruning')
STATE=ROOT.parent/'v100-shared-lease/lease.json'
HISTORY=STATE.with_name('history.ndjson')
LOCKS=(STATE.with_name('lease.lock'),ROOT/'r23-admissions/pipeline.lock',ROOT/'r23-admissions/batch.lock',Path('/home/cc/audio-kg-full-two-r10/manual-full.lock'))
PLAN_SHA='39cd57ca21a8599405c59b45e9f08658d9e9b548dad46adca5dc55fd5409fca7'
CONTROLLER_PYTHON=Path('/usr/bin/python3')
CONTROLLER_PYTHON_SHA='52e0a13e60a981d8c4b6478be2ba5176f69da07948a056bf49cf6f077e30cb41'
WORKER_PYTHON=ROOT/'r29-k64-qlora-feas-v1/venv/bin/python'
WORKER_PYTHON_SHA='859cbadfb597ccfd15156304d3b42b0479983f1b7fc43d7467a0559337159f1c'
MAX_MIN=120
WORKER_SECONDS=6600
FIXED_REFS=(7616252652,7616129933,7616484355,7552719856,7554178279,7594104143,7611284674,7613248930,7619993664,7621201457,7621240329,7624110983,7624313955,7624394493,7625347004,7625380173,7625497460,7625772911,7626074059,7626387980,7653714983,7653871204,7653944669,7653945824,7654877245,7654913046,7654532188,7654926551)
SUCCESSOR_BRANCH='task/r38-r3-el03-v7'
SUCCESSOR_DISPATCH='R38-R3-EL03-5'
SUCCESSOR_STAGE=ROOT/'r38-r3-el03-executable-v7-deadline'
SUCCESSOR_BATCH='r38-r3-el03-v7-7654926551-once'

def api(path):
    return json.loads(subprocess.check_output(['gh','api','repos/'+REPO+'/'+path],timeout=20))

def comments(issue):
    result=[]
    for page in range(1,11):
        chunk=api(f'issues/{issue}/comments?per_page=100&page={page}')
        result.extend(chunk)
        if len(chunk)<100:return result
    raise ValueError('comment page limit')

def read_json(path):
    return json.loads(Path(path).read_text())

def legacy_lease_json(raw):
    # Known upstream serializer emits extra quotes for empty mt_units only.
    try:return json.loads(raw)
    except json.JSONDecodeError:
        for key in ('mt_units','mt_active_units'):
            bad='"'+key+'":'+chr(34)*4
            if raw.count(bad)==1:raw=raw.replace(bad,'"'+key+'":'+chr(34)*2)
        # status_json also double-quotes the known lock description.
        raw=re.sub(r'("locks":)""([^"\\\r\n]*)""(?=,)',r'\1"\2"',raw,count=1)
        return json.loads(raw)

def sha_text(body):
    import hashlib
    return hashlib.sha256(body.encode()).hexdigest()

def claim_data(body):
    prefix='<!-- ads:github -->\n```yaml\n'
    need(body.startswith(prefix) and body.endswith('\n```'),'claim format')
    obj=json.loads(body[len(prefix):-4])
    need(obj['schema']=='ads/github/v3' and obj['kind']=='event','claim envelope')
    return obj['data']

def validate_ticket(t):
    need(set(t)=={'head','tree','bundle','bundle_sha256','bundle_files','stage','batch','unit','holder','review_id','claim_id','receipt_pins','native_body_sha256','tokenizer_files'},'ticket schema')
    for k in ('head','tree'):need(re.fullmatch('[0-9a-f]{40}',t[k]) is not None,'exact git identity')
    for k in ('bundle_sha256','native_body_sha256'):need(re.fullmatch('[0-9a-f]{64}',t[k]) is not None,'exact digest')
    for k in ('batch','unit','holder'):need(re.fullmatch('[a-zA-Z0-9_-]{1,100}',t[k]) is not None,'execution identity')
    need(t['batch']==SUCCESSOR_BATCH and t['unit']==t['batch'] and t['holder']=='r38-r3-el03-controller','unique unit')
    need(type(t['review_id']) is int and type(t['claim_id']) is int and t['review_id']!=t['claim_id'],'receipt IDs')
    need(set(t['receipt_pins'])=={str(i) for i in (*FIXED_REFS,t['review_id'],t['claim_id'])},'exact receipt coverage')
    from hashlib import sha256
    def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    need(sha256(canonical(t['bundle'])).hexdigest()==t['bundle_sha256'],'bundle digest')
    need(type(t['bundle_files']) is dict and all(re.fullmatch(r'[a-zA-Z0-9_]+\.py',k) and re.fullmatch('[0-9a-f]{64}',v) for k,v in t['bundle_files'].items()),'manifest syntax')
    from fit_witness_input import validate_plan
    b=t['bundle'];need(validate_plan(b['plan'])==PLAN_SHA,'exact plan hash');need(b['plan_sha256']==PLAN_SHA and b['required_context']==253 and b['reserved_limit_mib']==15000,'accepted bounded plan')
    need(b['plan']['seed']==20261211 and b['plan']['atol']==.002 and b['plan']['rtol']==0 and [r['tokens'] for r in b['plan']['rows']]==[253,249],'fixed rows and tolerances')
    need(b['assets']['model_sha256']=='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170' and b['assets']['model_bytes']==11294002976,'model identity')
    need(b['bridge']['sha256']=='d55b61e610df4fb0582463df6d5a5b7014f3aa9d68f3a3054d51fd8cd62023f6','bridge identity')
    need(Path(t['stage'])==SUCCESSOR_STAGE and Path(b['fit_source'])==SUCCESSOR_STAGE/'prepare_inputs.py' and Path(__file__).resolve().parent==Path(t['stage']),'source stage')
    need(set(t['tokenizer_files'].values())=={'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7','3b5adc69f617f4999e636a53f0024aaded19d0b1830d2c8b4ac43b7af044fd7f'},'tokenizer pins')
    return t

def authenticate(t):
    validate_ticket(t)
    issue=api('issues/127')
    need(issue['state']=='open' and 'state:implementing' in [x['name'] for x in issue['labels']] and sha_text(issue['body'])==t['native_body_sha256'],'live task contract')
    deps=api('issues/127/dependencies/blocked_by')
    need([x['number'] for x in deps]==[126] and api('issues/126')['state']=='closed','EL02 terminal dependency')
    head=api('git/ref/heads/'+SUCCESSOR_BRANCH)['object']['sha']
    need(head==t['head'] and api('git/commits/'+head)['tree']['sha']==t['tree'],'current exact head/tree')
    receipts=read_pins(api,sha_text,t['receipt_pins'])
    bodies={k:v['body'] for k,v in receipts.items()}
    need(all(receipts[str(k)]['issue_url'].endswith('/127') for k in (t['review_id'],t['claim_id'],7621240329,7624313955)),'task receipt issue')
    review=bodies[str(t['review_id'])]
    import hashlib
    manifest_sha=hashlib.sha256(json.dumps(t['bundle_files'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    need('STAGE_MANIFEST_SHA256='+manifest_sha in review.splitlines(),'reviewed stage manifest')
    need('SOURCE_STAGE='+t['stage'] in review.splitlines(),'reviewed source stage')
    need(all(s in review.splitlines() for s in ('OUTPUT_LABEL=MT_PRUNING_R38_R3_EL03_V7_BOUNDED_WAIT_JIT_INDEPENDENT_ACCEPTANCE','VERDICT=ACCEPT_SCOPED_EXECUTION_JIT','LIVE_RESOURCE_GATE=ACCEPT_SCOPED','EXACT_HEAD='+t['head'],'EXACT_TREE='+t['tree'],'BUNDLE_SHA256='+t['bundle_sha256'])),'independent exact execution review')
    claim=claim_data(bodies[str(t['claim_id'])])
    need(claim['event']=='DISPATCH_CLAIMED' and claim['dispatch_state']=='CLAIMED' and claim['sha']==head and claim['task']=='#127','exact live claim')
    need(claim['dispatch']['repository']==REPO and claim['dispatch']['branch']==SUCCESSOR_BRANCH and claim['dispatch']['requested_head_sha']==head,'claim target')
    need(claim['dispatch_id']==SUCCESSOR_DISPATCH and claim['claim_generation']==5 and claim['dispatch']['admission_generation']==5,'successor generation')
    previous=claim_data(bodies['7621240329'])
    need(previous['dispatch_id']=='R38-R3-EL03-1' and previous['dispatch_state']=='SUPERSEDED','consumed dispatch terminal')
    previous3=claim_data(bodies['7624313955'])
    need(previous3['dispatch_id']=='R38-R3-EL03-2' and previous3['dispatch_state']=='SUPERSEDED','consumed v3 terminal')
    previous4=claim_data(bodies['7625380173'])
    need(previous4['dispatch_id']=='R38-R3-EL03-3' and previous4['dispatch_state']=='SUPERSEDED','consumed v4 terminal')
    previous5=claim_data(bodies['7654913046'])
    need(previous5['dispatch_id']=='R38-R3-EL03-4' and previous5['dispatch_state']=='SUPERSEDED','consumed v6 terminal')
    need('VERDICT=ACCEPT_SCOPED_PREWORKER_RESOURCE_REFUSAL' in bodies['7654877245'].splitlines(),'v6 actual terminal disposition')
    need('BUNDLE_SHA256='+t['bundle_sha256'] in claim['reason'] and 'BATCH='+t['batch'] in claim['reason'],'claim scope')
    # No newer event for this dispatch may terminate or supersede the claim.
    for c in comments(127):
        if c['id']>t['claim_id'] and c['body'].startswith('<!-- ads:github -->'):
            d=claim_data(c['body'])
            need(d.get('dispatch_id')!=claim['dispatch_id'],'later dispatch event')
    hold=api('issues/95')
    need(hold['state']=='open' and 'state:implementing' in [x['name'] for x in hold['labels']],'A02 live authority')
    need(comments(95)[-1]['id']==7594104143,'A02 authority changed')
    for n in (94,120):
        x=api(f'issues/{n}')
        need(x['state']=='closed' and 'state:done' in [a['name'] for a in x['labels']],'CORE_LIMITED authority changed')
    return True

def verify_stage(t):
    stage=Path(t['stage'])
    need(stage.resolve()==stage and stage.is_dir(),'immutable stage directory')
    files=t['bundle_files']
    need(type(files) is dict and bool(files) and set(files)=={p.name for p in stage.glob('*.py')},'complete staged Python manifest')
    for name,h in sorted(files.items()):pin_file(stage/name,h)
    for path,h in t['tokenizer_files'].items():pin_file(Path(path).resolve(),h)
    pin_file(LEASE,LEASE_SHA)
    pin_file(CONTROLLER_PYTHON.resolve(),CONTROLLER_PYTHON_SHA)
    pin_file(WORKER_PYTHON.resolve(),WORKER_PYTHON_SHA)
    return True

def lease_live(t):
    try:
        a=legacy_lease_json(STATE.read_text())
        need(a['project']=='mt-pruning-platform' and a['kind']=='gpu' and a['batch']==t['batch'] and a['unit']==t['unit'] and a['holder']==t['holder'] and a['max_minutes']==MAX_MIN,'live lease identity')
        need(set(a['locks_held'])=={'shared','mt-pipeline','mt-batch','akg-manual-full'},'lease lock contract')
        need('/'+t['unit']+'.service' in Path('/proc/self/cgroup').read_text(),'worker unit identity')
        for lock in LOCKS:need(lock.is_file() and subprocess.run(['flock','-n',str(lock),'true'],timeout=3).returncode==1,'live lock')
        deadline=datetime.datetime.fromisoformat(a['deadline_utc'].replace('Z','+00:00')).timestamp()
        need(time.time()<deadline,'lease deadline')
        return True
    except (OSError,ValueError,KeyError,subprocess.SubprocessError):return False

def matching_release(t,lines):
    events=[]
    for line in lines:
        if not line.strip():continue
        # Ignore unrelated historical records before parsing.
        if '"batch":"'+t['batch']+'"' not in line:continue
        a=legacy_lease_json(line)
        need(a.get('batch')==t['batch'] and a.get('unit')==t['unit'] and a.get('holder')==t['holder'] and a.get('project')=='mt-pruning-platform' and a.get('kind')=='gpu','release identity')
        events.append(a)
    need([x['event'] for x in events]==['acquire','release'],'exact one acquire and release')
    a,r=events
    need(a['max_minutes']==MAX_MIN and a['gpu_used_mib']==0,'lease acquire')
    need(r['tree_terminated'] is True and r['control_pid']=='0' and r['sub_state'] in ('exited','dead','failed'),'release tree')
    need(type(r['wall_ms']) is int and 0<=r['wall_ms']<=MAX_MIN*60000,'lease wall bound')
    return r

def check_interpreter(mode):
    expected=CONTROLLER_PYTHON if mode=='controller' else WORKER_PYTHON
    sha=CONTROLLER_PYTHON_SHA if mode=='controller' else WORKER_PYTHON_SHA
    need(Path(sys.executable)==expected,'exact mode interpreter')
    pin_file(expected.resolve(),sha)
    if mode=='controller':need('torch' not in sys.modules,'controller must remain CPU-only')

def check_gpu_capacity():
    # No CUDA initialization: query the single device and active compute apps.
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,memory.total','--format=csv,noheader,nounits'],text=True,timeout=10)
    rows=raw.strip().splitlines()
    need(len(rows)==1,'exact single GPU')
    fields=[v.strip() for v in rows[0].split(',')]
    need(len(fields)==3 and all(re.fullmatch(r'[0-9]+',v) for v in fields),'known GPU capacity')
    used,free,total=map(int,fields)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10)
    need(used==0 and free>=15000 and total>=15000 and free<=total and not apps.strip(),'GPU capacity or compute busy')
    return dict(used_mib=used,free_mib=free,total_mib=total)
    
def worker(t,ticket,expected,out):
    check_interpreter('worker')
    need(authenticate(t) and verify_stage(t) and lease_live(t),'worker authority')
    # Recheck under the already verified shared locks before importing model code.
    check_gpu_capacity()
    from technical_worker import run_worker
    began=time.monotonic()
    a=legacy_lease_json(STATE.read_text())
    lease_remaining=datetime.datetime.fromisoformat(a['deadline_utc'].replace('Z','+00:00')).timestamp()-time.time()
    deadline=began+min(WORKER_SECONDS-15,lease_remaining-120)
    need(deadline>began,'worker deadline')
    # Remote receipts verified at entry, exact local ticket and lease at each
    # checkpoint; controller reauthenticates GitHub after worker exits.
    def auth():return digest(ticket)==expected and lease_live(t)
    return run_worker(t['bundle'],expected_bundle_sha256=t['bundle_sha256'],authenticate=auth,lease_check=lambda:lease_live(t),deadline_monotonic=deadline,output=out)

def controller(t,ticket,expected,out,*,resource_check,quick_check,deadline,record):
    check_interpreter('controller')
    need(authenticate(t) and verify_stage(t),'controller authority')
    # P1-01: after the bounded resource wait, authority and stage files are
    # re-verified before the shared wrapper; resources re-occupied during the
    # authority reads rewait under the same original deadline, and an expired
    # deadline forbids the wrapper launch. No duplicate Claim is created here.
    def reauth():
        need(authenticate(t) and verify_stage(t),'post-wait controller authority')
        return True
    admission_settle(deadline,record,gate=resource_check,quick=quick_check,reauth=reauth,clock=time.monotonic)
    need(time.monotonic()<deadline,'admission deadline before wrapper')
    # Check unique unit and batch before reservation; no automatic reacquire.
    before=history_snapshot(HISTORY)
    need(t['batch'].encode() not in before[1],'batch already consumed')
    unit_before=no_unit_or_worker(t,out/'worker')
    need(time.monotonic()<deadline,'admission deadline before controller reservation')
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    durable_json(out/'controller-attempt.json',dict(batch=t['batch'],ticket_sha256=expected,status='RESERVED_NO_REPLAY'))
    command=[str(LEASE),'run','--holder',t['holder'],'--project','mt-pruning-platform','--batch',t['batch'],'--kind','gpu','--max-minutes',str(MAX_MIN),'--unit',t['unit'],'--hold-akg-lock','--','/usr/bin/timeout','--signal=TERM','--kill-after=10s','6590s',str(WORKER_PYTHON),'-B',str(Path(__file__).resolve()),'worker','--ticket',str(ticket),'--sha256',expected,'--output',str(out/'worker')]
    rc=None
    local_evidence_sha=None
    try:
        need(time.monotonic()<deadline,'admission deadline before wrapper invocation')
        rc=subprocess.run(command).returncode
        if rc==75:
            # A refusal is not a release; ambiguous or acquired rc75 remains HOLD.
            evidence=collect(t,out/'worker',HISTORY,STATE,before,unit_before,rc)
            # Preserve local raw evidence before any external authority read.
            local=out/'controller-local-evidence.json'
            durable_json(local,dict(status='LOCAL_REFUSAL_EVIDENCE_AUTHORITY_PENDING',evidence=evidence,ticket_sha256=expected,return_code=rc))
            local_evidence_sha=digest(local)
            need(authenticate(t),'post-refusal authority drift')
            durable_json(out/'controller-terminal.json',dict(evidence,authority_status='REAUTHENTICATED',local_evidence_sha256=local_evidence_sha))
            return 75
        release=matching_release(t,HISTORY.read_text().splitlines())
        status=legacy_lease_json(subprocess.check_output([str(LEASE),'status'],text=True,timeout=20))
        need(status['lease'] is None and status['locks_all_free']==1 and status['gpu_used_mib']==0 and status['gpu_compute_apps']==0 and status['mt_procs']==0 and status['mt_active_units']=='','post-release resource not quiescent')
        need(rc==0 and release['rc']==0,'worker nonzero')
        terminal=read_json(out/'worker/terminal.json')
        need(terminal['status']=='COMPUTE_COMPLETE_RELEASE_UNVERIFIED' and terminal['bundle_sha256']==t['bundle_sha256'] and terminal['completed_rows']==2 and terminal['observed_max_context']==253,'worker result')
        local=out/'controller-local-evidence.json'
        evidence=dict(release=release,post_release=status,worker_terminal_sha256=digest(out/'worker/terminal.json'))
        durable_json(local,dict(status='LOCAL_COMPUTE_RELEASE_EVIDENCE_AUTHORITY_PENDING',evidence=evidence,ticket_sha256=expected,return_code=rc))
        local_evidence_sha=digest(local)
        need(authenticate(t),'post-run authority drift')
        durable_json(out/'controller-terminal.json',dict(status='ACTUAL_COMPUTE_AND_RELEASE_EVIDENCE_PENDING_INDEPENDENT_ACCEPTANCE',authority_status='REAUTHENTICATED',local_evidence_sha256=local_evidence_sha,**evidence))
    except Exception as e:
        failure=dict(status='HOLD_NO_REPLAY',return_code=rc,error_type=type(e).__name__,reason=str(e))
        if local_evidence_sha is not None:failure.update(authority_status='NOT_CONFIRMED',local_evidence_sha256=local_evidence_sha)
        durable_json(out/'controller-terminal.json',failure)
        raise

def controller_probe():
    # Read-only live guard probe; no ticket/Claim, no lease acquisition.
    check_interpreter('controller')
    pin_file(LEASE,LEASE_SHA)
    before=legacy_lease_json(subprocess.check_output([str(LEASE),'status'],text=True,timeout=20))
    argv=Path('/proc/self/cmdline').read_bytes().split(b'\0')
    need(argv[0].decode()==str(CONTROLLER_PYTHON),'actual controller argv')
    after=legacy_lease_json(subprocess.check_output([str(LEASE),'status'],text=True,timeout=20))
    print(json.dumps(dict(pid=os.getpid(),argv0=argv[0].decode(),executable=sys.executable,pre=before,post=after,torch_imported='torch' in sys.modules),sort_keys=True))

def main():
    if sys.argv[1:]==['controller-probe']:
        controller_probe();return
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['controller','worker'])
    a.add_argument('--ticket',type=Path,required=True);a.add_argument('--sha256',required=True);a.add_argument('--output',type=Path,required=True)
    x=a.parse_args();os.umask(0o077)
    need(x.ticket==ROOT/(SUCCESSOR_BATCH+'-ticket.json'),'exact successor ticket path')
    need(x.output==(ROOT/SUCCESSOR_BATCH if x.mode=='controller' else ROOT/SUCCESSOR_BATCH/'worker'),'exact successor output path')
    ticket=pin_file(x.ticket,x.sha256);t=validate_ticket(read_json(ticket))
    need(x.mode=='worker','controller requires source-local live-resource agent')
    worker(t,ticket,x.sha256,x.output)
if __name__=='__main__':main()
