"""Trusted owner-controller admission via live GitHub, not caller JSON.
Trusted boundary: authenticated gh, source-host OS and approved entrypoint.
This is workflow integrity, not protection from a compromised owner/host.
"""
import base64,hashlib,json,os,subprocess
from pathlib import Path
REPO='kaicreator-mm/mt-pruning-platform'
OWNER=274507369
ISSUE=97
CLAIM=7554555568
DISPATCH='R38-R2-L01-1'
INTEGRATION='1490a8b8d3374bfbc73371582508c35a98eb48ef'
PREFLIGHT='3047554fd9da2504b17c2c1f0e2a4d374d5ad883'
PREFLIGHT_TREE='09a2f69e0aad4352b6e853f02ad701faf77ccbca'
BRANCH='research/r38-r2-l01-packed-kv-candidate'
STAGE=Path.home()/'.cache/mt-pruning/r38-r2-l01-matched-v1'
CODE=STAGE/'kv-candidate-v1'
OUT=STAGE/'kv-forced-prefix-diagnostic-v1'
PLAN='ae76b29ca2d19a73ce0716790d6ca1f79689720fd51db20bcb0b43f6b3889802'
ROLE='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0'
PREFIX='OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_PACKED_KV_EXACT_DIAGNOSTIC_ADMISSION\n'
REVIEW_LABEL='MT_PRUNING_R38_R2_L01_PACKED_KV_FORCED_PREFIX_TARGETED_DELTA_INDEPENDENT_ACCEPTANCE'
REL='scripts/r38_r2/l01/'
CAND=REL+'eval_candidate/'
SCOPE='docs/research/r38-r2/l01/eval-candidate/forced-prefix-plan.json'
LEDGER='docs/research/r38-r2/l01/preflight/'
ARMS=('L3_LOOP','L3_PAR','L15_18_LOOP','L15_18_PAR','L3_RESIDUAL')
CLOSURE=(REL+'run_packed.py',REL+'prepare_inputs.py',REL+'matched_loop.py',CAND+'packed_kv_candidate.py',CAND+'qualification_plan.py',CAND+'qualify_packed_kv.py',CAND+'admission.py',CAND+'runtime_identity.py',CAND+'operation_ledger.py',SCOPE)
def require(x,msg):
    if not x:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def api(path):
    # Fixed trusted gh path, explicit GitHub host, no arbitrary URL/command.
    return json.loads(subprocess.check_output(['/usr/local/bin/gh','api','--hostname','github.com','--method','GET','repos/'+REPO+('/'+path if path else '')],timeout=30))
def branch(name):
    from urllib.parse import quote
    return api('branches/'+quote(name,safe=''))['commit']['sha']
def remote_file(path,ref):
    from urllib.parse import quote
    x=api('contents/'+quote(path,safe='/')+'?ref='+ref)
    require(x['type']=='file' and x['encoding']=='base64' and x['path']==path,'remote file identity')
    return base64.b64decode(x['content'])
def comment(cid):
    require(type(cid)==int and cid>0,'invalid comment id')
    x=api('issues/comments/'+str(cid))
    require(x['id']==cid and x['user']['id']==OWNER and x['issue_url']=='https://api.github.com/repos/'+REPO+'/issues/97','comment owner/issue mismatch')
    require(x['created_at']==x['updated_at'],'edited receipt')
    return x
def fields(body):
    result={}
    for line in body.splitlines():
        if '=' not in line:continue
        k,v=line.split('=',1)
        if k.isupper() and k.replace('_','').replace('0','').replace('1','').replace('2','').isalnum():
            require(k not in result,'duplicate receipt field '+k);result[k]=v
    return result
def check_review(x,a):
    require(sha(x['body'].encode())==a['review_body_sha256'],'review body drift')
    f=fields(x['body'])
    for k,v in {'OUTPUT_LABEL':REVIEW_LABEL,'ROLE':'INDEPENDENT_NON_IMPLEMENTER','EXACT_HEAD':a['head'],'EXACT_TREE':a['tree'],'SCOPE_SHA256':a['scope_sha256'],'DRIVER_SHA256':a['driver_sha256'],'VERDICT':'ACCEPT_SCOPED','P0':'0','P1':'0','P2':'0'}.items():
        require(f.get(k)==v,'independent review mismatch '+k)
def read_event(x):
    b=x['body']
    if not b.startswith('<!-- ads:github -->\n```yaml\n'):return None
    return json.loads(b.split('```yaml\n',1)[1].split('\n```',1)[0])['data']
def issue_comments():
    out=[]
    for n in range(1,21):
        batch=api(f'issues/97/comments?per_page=100&page={n}')
        out.extend(batch)
        if len(batch)<100:return out
    raise ValueError('comment pagination bound')
def verify_live(cid,*,code=CODE,stage=STAGE):
    require(code==CODE and stage==STAGE,'noncanonical stage/code')
    ctrl=comment(cid)
    require(ctrl['body'].startswith(PREFIX),'not controller admission')
    a=json.loads(ctrl['body'][len(PREFIX):])
    require(set(a)=={'schema','head','tree','scope_sha256','driver_sha256','review_id','review_body_sha256','claim_id','preflight_head','preflight_tree','integration','runtime_identity_sha256','checkpoint_pins','execution_id','batch'},'controller schema mismatch')
    require(a['schema']=='r38-r2-kv-exact-admission/v1' and a['claim_id']==CLAIM and a['preflight_head']==PREFLIGHT and a['preflight_tree']==PREFLIGHT_TREE and a['integration']==INTEGRATION and a['execution_id']==OUT.name and a['batch']=='r38-r2-l01-kv-forced-prefix-v1','controller scope mismatch')
    require(api('')['owner']['id']==OWNER,'repo owner drift')
    require(branch(BRANCH)==a['head'] and api('git/commits/'+a['head'])['tree']['sha']==a['tree'],'candidate branch/head/tree drift')
    require(branch('task/r38-r2-l01')==PREFLIGHT and api('git/commits/'+PREFLIGHT)['tree']['sha']==PREFLIGHT_TREE and branch('research/r38-r2-design')==INTEGRATION,'task/integration drift')
    rev=comment(a['review_id']);check_review(rev,a)
    require(rev['created_at']<ctrl['created_at'] or (rev['created_at']==ctrl['created_at'] and rev['id']<ctrl['id']),'review must precede controller')
    claim=read_event(comment(CLAIM))
    require(claim['dispatch_id']==DISPATCH and claim['event']=='DISPATCH_CLAIMED' and claim['dispatch_state']=='CLAIMED' and claim['claim_generation']==1,'claim mismatch')
    issue=api('issues/97')
    require(issue['state']=='open' and 'state:implementing' in [x['name'] for x in issue['labels']],'task not active')
    require(sorted(x['number'] for x in api('issues/97/dependencies/blocked_by'))==[94,120],'dependency drift')
    for n in (94,120):
        i=api('issues/'+str(n))
        require(i['state']=='closed' and 'state:done' in [x['name'] for x in i['labels']],'prerequisite not done')
    preflight_comment=comment(7556474487)
    require('STATUS=ACTUAL_PREFLIGHT_5_OF_5_PASS_TRAINING_CONTINUATION_HOLD' in preflight_comment['body'] and ('HEAD='+PREFLIGHT+' TREE='+PREFLIGHT_TREE) in preflight_comment['body'],'actual preflight terminal receipt mismatch')
    for x in issue_comments():
        if x['id']<=CLAIM:continue
        e=read_event(x)
        if e and e.get('event')=='DISPATCH_CLAIMED' and e.get('actor_role')=='builder':raise ValueError('newer builder claim')
        if e and e.get('dispatch_id')==DISPATCH:
            require(e.get('dispatch_state') not in ('DONE','FAILED','SUPERSEDED','CANCELLED','PARKED') and e.get('event') not in ('DISPATCH_CLAIMED','DISPATCH_RELEASED'),'claim superseded or terminal')
        if x['id']>cid and x['body'].startswith(PREFIX):raise ValueError('newer controller admission')
        if x['id']>a['review_id'] and 'OUTPUT_LABEL='+REVIEW_LABEL in x['body'] and fields(x['body']).get('VERDICT')=='HOLD':raise ValueError('later HOLD')
    for rel in CLOSURE:
        content=remote_file(rel,a['head'])
        require(hash_file(code/rel)==sha(content),'local closure drift '+rel)
        if rel in (REL+'run_packed.py',REL+'prepare_inputs.py',REL+'matched_loop.py'):
            require(content==remote_file(rel,PREFLIGHT),'inherited trainer drift '+rel)
    require(hash_file(code/SCOPE)==a['scope_sha256'] and hash_file(code/(CAND+'qualify_packed_kv.py'))==a['driver_sha256'],'scope/driver pin mismatch')
    require(hash_file(stage/'bounded-plan.json')==PLAN and hash_file(stage/'final-research-contract.json')==ROLE,'plan/role drift')
    ledger=json.loads(remote_file(LEDGER+'ledger-all-five.json',PREFLIGHT))
    require(ledger['status']=='ACTUAL_PREFLIGHT_LEDGER_COMPLETE_CONTROLLER_GATE_PENDING' and ledger['complete_arms']==5 and ledger['completed_updates']==10 and not ledger['continuation_authority_created'],'preflight ledger not terminal complete')
    require(set(a['checkpoint_pins'])==set(ARMS),'checkpoint set mismatch')
    history=[]
    for line in (stage.parent.parent/'v100-shared-lease/history.ndjson').read_text().splitlines():
        try:history.append(json.loads(line))
        except json.JSONDecodeError:continue
    for k in ARMS:
        p=ledger['arms'][k];d=stage/'runs'/k
        require(p['completed']==2 and not (d/'03.attempt.json').exists(),'preflight checkpoint scope drift '+k)
        require(a['checkpoint_pins'][k]=={'checkpoint_sha256':p['checkpoint_hashes'][1],'result_sha256':p['result_hashes'][1]},'authorized pin drift '+k)
        for n in (1,2):
            for f in (f'{n:02}.attempt.json',f'{n:02}.result.json'):
                require(hash_file(d/f)==sha(remote_file(LEDGER+k+'/'+f,PREFLIGHT)),'source receipt drift '+k+'/'+f)
            require(hash_file(d/f'{n:02}.pt')==p['checkpoint_hashes'][n-1],'checkpoint drift '+k)
        require(hash_file(d/'identity.json')==p['identity_sha256'],'identity drift '+k)
        lease=json.loads((d/'identity.json').read_text())['lease']
        terminal=[x for x in history if x.get('unit')==lease and x.get('event')=='release']
        require(len(terminal)==1 and terminal[0].get('rc')==0 and terminal[0].get('tree_terminated') is True,'missing actual release '+k)
    require(not (stage/'continuation-authority.json').exists() and not (stage/'eval').exists(),'training/evaluation already advanced')
    return a,dict(controller_id=cid,controller_body_sha256=sha(ctrl['body'].encode()),review_id=rev['id'],review_body_sha256=a['review_body_sha256'],candidate_head=a['head'],candidate_tree=a['tree'],preflight_head=PREFLIGHT,claim_id=CLAIM)
def sync_dir(p):
    fd=os.open(p,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def durable(p,d):
    with p.open('x') as f:
        json.dump(d,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    sync_dir(p.parent)
def reserve(receipt,lease,*,stage=STAGE):
    require(stage==STAGE,'noncanonical reservation')
    # Directory existence itself is the once-only durable consumption sentinel.
    # Even a crash before attempt.json means HOLD; no alternate path/retry.
    OUT.mkdir(mode=0o700,parents=False,exist_ok=False)
    sync_dir(OUT.parent)
    durable(OUT/'attempt.json',dict(receipt=receipt,lease=lease,execution_id=OUT.name))
    return OUT
