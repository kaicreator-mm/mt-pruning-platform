"""Source-local EL03 V6 admission and one invocation. No SSH inside the agent.
Run only as the reviewed persistent user service, not in a remote shell.
Any ambiguity after journal reservation stops without retry.
"""
import argparse, datetime, hashlib, json, os, subprocess, sys, time
from admission_wait import wait_gate,quick_blockers,settle
from pathlib import Path
import live_entry as l
from refusal import unique
from refusal_collect import history_snapshot,no_unit_or_worker
from bounded_witness_run import durable_json
from fit_witness_input import validate_plan
from fresh_authority import read_pins

DRAFT_ONLY=False  # Exact pack still requires independent JIT and live Claim.
PROPOSAL_PATH='.agent/execution/R38-R3-EL03/executable-jit-v7-proposal.json'
REVIEW_LABEL='MT_PRUNING_R38_R3_EL03_V7_BOUNDED_WAIT_JIT_INDEPENDENT_ACCEPTANCE'
AGENT_UNIT='el03-admission-v7-7654926551'
JOURNAL=l.ROOT/(l.SUCCESSOR_BATCH+'-agent')
TICKET=l.ROOT/(l.SUCCESSOR_BATCH+'-ticket.json')
OUTPUT=l.ROOT/l.SUCCESSOR_BATCH
OLD_EVENTS=[7618134096,7618134464,7621240329,7623649363,7623649910,7624313955,7625092632,7625094140,7625380173,7653944669,7653945824,7654913046]
V2_HEAD='46b5bf529cb7f092a8751b9138fac18b8d0a7f17'
OLD_PATH='.agent/execution/R38-R3-EL03/executable-jit-proposal.json'
OP='chatgpt-web:r38-r3-el03-source-local-agent'

def strict(raw):
    return json.loads(raw,object_pairs_hook=unique,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite')))
def canonical(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def raw_git(path,head):
    return subprocess.check_output(['gh','api','-H','Accept: application/vnd.github.raw+json','repos/'+l.REPO+'/contents/'+path+'?ref='+head],timeout=25)
def proposal(raw,original_raw):
    q=strict(raw); old=strict(original_raw)
    l.need(validate_plan(old['bundle']['plan'])==l.PLAN_SHA,'original raw plan')
    l.need(canonical(q['bundle']['plan'])==canonical(old['bundle']['plan']) and validate_plan(q['bundle']['plan'])==l.PLAN_SHA,'nested exact plan')
    expected=dict(old['bundle'],fit_source=str(l.SUCCESSOR_STAGE/'prepare_inputs.py'))
    l.need(canonical(q['bundle'])==canonical(expected),'only fit verifier pathname may differ')
    l.need(q['caps']==old['caps'] and q['lease_minutes']==l.MAX_MIN and q['hard_worker_seconds']==l.WORKER_SECONDS,'frozen limits')
    for k in ('lease_script','lease_sha256','controller_python','controller_python_sha256','python','worker_python_sha256','tokenizer_files','native_body_sha256'):
        l.need(q[k]==old[k],'inherited '+k)
    l.need(q['stage']==str(l.SUCCESSOR_STAGE) and q['successor']['batch']==l.SUCCESSOR_BATCH and q['successor']['generation']==5,'v7 identity')
    l.need(q['bundle_sha256']==sha(canonical(q['bundle'])) and q['stage_manifest_sha256']==sha(canonical(q['bundle_files'])),'bundle and manifest digests')
    l.need(set(q['receipt_pins'])=={str(i) for i in l.FIXED_REFS},'fixed receipt coverage')
    return q

def ticket(q,head,tree,review_id,review_sha,claim_id,claim_sha):
    t={k:q[k] for k in ('bundle','bundle_sha256','bundle_files','stage','native_body_sha256','tokenizer_files')}
    t.update(head=head,tree=tree,batch=l.SUCCESSOR_BATCH,unit=l.SUCCESSOR_BATCH,holder='r38-r3-el03-controller',review_id=review_id,claim_id=claim_id,receipt_pins=dict(q['receipt_pins']))
    t['receipt_pins'].update({str(review_id):review_sha,str(claim_id):claim_sha})
    raw=(json.dumps(t,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    l.validate_ticket(strict(raw))
    l.need(canonical(strict(raw)['bundle']['plan'])==canonical(q['bundle']['plan']),'roundtrip nested plan')
    return raw
def preclaim_ticket(q,head,tree,review_id,review_sha):
    # Claim id 0 is an explicitly inert structural test slot, not an event.
    # Never persist it as the actual ticket, never call authenticate with it.
    l.need(type(review_id) is int and review_id>0,'review id')
    return ticket(q,head,tree,review_id,review_sha,0,'0'*64)
def api_post(path,payload):
    # One call, no retry. Ambiguous response is HOLD.
    return strict(subprocess.check_output(['gh','api','--method','POST','repos/'+l.REPO+'/'+path,'--input','-'],input=canonical(payload),timeout=25))
def exact_authority(head,tree,review_id,q):
    issue=l.api('issues/127')
    l.need(issue['state']=='open' and 'state:implementing' in [x['name'] for x in issue['labels']] and l.sha_text(issue['body'])==q['native_body_sha256'],'native task')
    l.need(l.api('git/ref/heads/'+l.SUCCESSOR_BRANCH)['object']['sha']==head and l.api('git/commits/'+head)['tree']['sha']==tree,'current exact git')
    l.need([x['number'] for x in l.api('issues/127/dependencies/blocked_by')]==[126],'dependencies')
    for n in (94,120,126):
        x=l.api('issues/'+str(n));l.need(x['state']=='closed' and 'state:done' in [a['name'] for a in x['labels']],'CORE_LIMITED')
    a=l.api('issues/95');l.need(a['state']=='open' and 'state:implementing' in [x['name'] for x in a['labels']] and l.comments(95)[-1]['id']==7594104143,'A02')
    events=[x for x in l.comments(127) if x['body'].startswith('<!-- ads:github -->')]
    l.need([x['id'] for x in events]==OLD_EVENTS,'native ledger drift')
    read_pins(l.api,l.sha_text,q['receipt_pins'])
    rv=l.api('issues/comments/'+str(review_id))
    l.need(rv['issue_url'].endswith('/127'),'review issue')
    for line in ('OUTPUT_LABEL='+REVIEW_LABEL,'ROLE=OTHER_CONVERSATION_INDEPENDENT_NON_IMPLEMENTER','VERDICT=ACCEPT_SCOPED_EXECUTION_JIT','P1_PLAN_SERIALIZATION=CLOSED','P1_POST_WAIT_AUTHORITY=CLOSED','SOURCE_LOCAL_ADMISSION=ACCEPT_SCOPED','P1_LOCAL_EVIDENCE_ORDER=CLOSED','LIVE_RESOURCE_GATE=ACCEPT_SCOPED','EXACT_HEAD='+head,'EXACT_TREE='+tree,'BUNDLE_SHA256='+q['bundle_sha256'],'STAGE_MANIFEST_SHA256='+q['stage_manifest_sha256'],'SOURCE_STAGE='+q['stage'],'AUTHORIZED_NEW_ONE_SHOT_ATTEMPTS_REMAINING=1'):
        l.need(line in rv['body'].splitlines(),'review '+line)
    return rv
def resource_record(event):
    raw=(json.dumps(event,sort_keys=True,allow_nan=False)+'\n').encode()
    print(raw.decode().rstrip(),flush=True)
    if JOURNAL.is_dir():
        with (JOURNAL/'resources.ndjson').open('ab') as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
        fd=os.open(JOURNAL,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)

def check_resources(*,deadline=None,record=resource_record):
    return wait_gate(l,time.monotonic()+1 if deadline is None else deadline,record)

def check_resources_once(*,deadline=None,record=resource_record):
    return quick_blockers(l,time.monotonic()+1 if deadline is None else deadline,record)

def unique_source():
    l.need(not os.path.lexists(OUTPUT) and not os.path.lexists(TICKET),'output or ticket exists')
    t=dict(batch=l.SUCCESSOR_BATCH,unit=l.SUCCESSOR_BATCH,holder='r38-r3-el03-controller')
    no_unit_or_worker(t,OUTPUT/'worker')
    l.need(l.SUCCESSOR_BATCH.encode() not in history_snapshot(l.HISTORY)[1],'batch history exists')

def post_event(q,head,review_id,event,state,role,request_id=None):
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    pack='https://github.com/'+l.REPO+'/blob/6d379d771eb0c4409aa241af8db72e8b7d8b43a1/docs/research/r38-r3/activation/effective-task-packs.json (key EL03)'
    jit='https://github.com/'+l.REPO+'/blob/'+head+'/'+PROPOSAL_PATH
    rev='933c4fd3e0e1b9f1a73ed6a9b552077baaf5376c'
    disp=dict(dispatch_id=l.SUCCESSOR_DISPATCH,repository=l.REPO,version='R38-R3',task='R38-R3-EL03',issue='#127',role='builder',execution_profile='WEB_BUILDER',branch=l.SUCCESSOR_BRANCH,expected_base_sha='21e87a21af3b0e9dbc80d8e4168c72ed89e89cc0',requested_head_sha=head,task_pack_ref=pack,execution_pack_ref=jit,pinned_standard_revision=rev,agent_freedom='F1_BOUNDED_IMPLEMENTATION',created_by=OP,created_at=now,execution_environment='WEB',admission_generation=5,scheduler_origin='WEB',dispatch_state=state)
    d=dict(schema='ai-dev/event-v2',operator_kind='chatgpt-web',operator_id=OP,session_ref=AGENT_UNIT,transport_actor='kaicreator-mm',task='#127',issue='#127',sha=head,standard_revision=rev,dispatch_id=l.SUCCESSOR_DISPATCH,execution_profile='WEB_BUILDER',expected_base_sha=disp['expected_base_sha'],task_pack_ref=pack,execution_pack_ref=jit,protected_claim_key=l.REPO+'#127:builder:__default__',admission_mode='SINGLE_WRITER_ADMISSION',claim_generation=5,event=event,actor_role=role,dispatch_state=state,occurred_at=now,reason='Owner direction #127/7654532188 and bound scope #127/7654926551; prior retirement #127/7654913046; independent #127/'+str(review_id)+'; BUNDLE_SHA256='+q['bundle_sha256']+' BATCH='+l.SUCCESSOR_BATCH+'; 2 fit rows, 4 arms, zero optimizer/generation, one attempt.',dispatch=disp)
    if request_id is not None:
        d['canonical_admission_ref']='#127@'+str(request_id);disp['claimed_by']=OP
    body='<!-- ads:github -->\n```yaml\n'+json.dumps(dict(schema='ads/github/v3',kind='event',data=d),ensure_ascii=False,indent=2)+'\n```'
    x=api_post('issues/127/comments',dict(body=body))
    l.need(x['body']==body and x['issue_url'].endswith('/127'),'event write')
    y=l.api('issues/comments/'+str(x['id']))
    l.need(y['body']==body and y['issue_url'].endswith('/127'),'event readback')
    return y
def durable_bytes(path,raw):
    with Path(path).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    fd=os.open(Path(path).parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def run(head,tree,review_id):
    l.need(not DRAFT_ONLY,'unbound successor draft: no dispatch')
    deadline=time.monotonic()+900
    def resource_gate(record=resource_record):return check_resources(deadline=deadline,record=record)
    def resource_quick(record=resource_record):return check_resources_once(deadline=deadline,record=record)
    l.check_interpreter('controller')
    l.need('/'+AGENT_UNIT+'.service' in Path('/proc/self/cgroup').read_text(),'persistent source-local agent unit required')
    q=proposal(raw_git(PROPOSAL_PATH,head),raw_git(OLD_PATH,V2_HEAD))
    rv=exact_authority(head,tree,review_id,q)
    def refresh():
        # P1-01: binding re-verification after any actual resource wait and
        # before the quick recheck or any side effect: current exact HEAD,
        # tree, review receipt, dependencies, ledger pins and uniqueness.
        fresh=exact_authority(head,tree,review_id,q)
        unique_source()
        return fresh
    raw=preclaim_ticket(q,head,tree,review_id,l.sha_text(rv['body']))
    t=strict(raw);l.verify_stage(t)
    unique_source()
    fresh,resource=settle(deadline,resource_record,gate=resource_gate,quick=resource_quick,reauth=refresh,clock=time.monotonic)
    if fresh is not None:rv=fresh
    # Journal mkdir is the exclusive source-local one-shot reservation.
    # No preclaim busy or bad-ticket failure creates a journal or a Claim.
    l.need(time.monotonic()<deadline,'admission deadline before reservation')
    JOURNAL.mkdir(mode=0o700,parents=False,exist_ok=False)
    fd=os.open(JOURNAL.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    durable_json(JOURNAL/'reservation.json',dict(status='RESERVED_NO_REPLAY',head=head,tree=tree,review_id=review_id,preclaim_ticket_sha256=sha(raw),resource=resource,admission='LIVE_RESOURCE'))
    phase='pre-request'
    try:
        rv=exact_authority(head,tree,review_id,q)
        unique_source()
        fresh,ready=settle(deadline,resource_record,gate=resource_gate,quick=resource_quick,reauth=refresh,clock=time.monotonic)
        if fresh is not None:rv=fresh
        phase='request'
        l.need(time.monotonic()<deadline,'admission deadline before dispatch')
        request=post_event(q,head,review_id,'DISPATCH_REQUEST','QUEUED','scheduler')
        durable_json(JOURNAL/'request.json',dict(id=request['id'],body_sha256=l.sha_text(request['body'])))
        phase='claim'
        l.need(time.monotonic()<deadline,'admission deadline before claim')
        claim=post_event(q,head,review_id,'DISPATCH_CLAIMED','CLAIMED','builder',request['id'])
        durable_json(JOURNAL/'claim.json',dict(id=claim['id'],body_sha256=l.sha_text(claim['body'])))
        phase='ticket'
        raw=ticket(q,head,tree,review_id,l.sha_text(rv['body']),claim['id'],l.sha_text(claim['body']))
        durable_bytes(TICKET,raw)
        expected=sha(raw)
        l.pin_file(TICKET,expected)
        t=strict(TICKET.read_bytes())
        l.validate_ticket(t)
        durable_json(JOURNAL/'invocation.json',dict(ticket_sha256=expected,status='INVOCATION_RESERVED_NO_REPLAY'))
        phase='controller'
        # Direct local call in the same durable process; no second SSH connection.
        rc=l.controller(t,TICKET,expected,OUTPUT,resource_check=resource_gate,quick_check=resource_quick,deadline=deadline,record=resource_record)
        phase='terminal'
        durable_json(JOURNAL/'terminal.json',dict(status='CONTROLLER_RETURNED_NO_REPLAY',return_code=0 if rc is None else rc,controller_terminal_sha256=l.digest(OUTPUT/'controller-terminal.json')))
        return 0 if rc is None else rc
    except Exception as e:
        durable_json(JOURNAL/'terminal.json',dict(status='HOLD_NO_REPLAY',phase=phase,error_type=type(e).__name__,reason=str(e)))
        raise

def main():
    a=argparse.ArgumentParser();a.add_argument('--head',required=True);a.add_argument('--tree',required=True);a.add_argument('--review-id',required=True,type=int);x=a.parse_args()
    os.umask(0o077)
    sys.exit(run(x.head,x.tree,x.review_id))
if __name__=='__main__':main()
