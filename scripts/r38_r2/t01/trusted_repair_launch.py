"""Trusted jump-controller entrypoint. Live GitHub authority before every #27 lease.
No model launch while the reviewed delta is absent or held. No caller-supplied plan/root."""
import base64,hashlib,json,pathlib as P,re,shlex,subprocess as SP,sys,tempfile
from execution_authority import (ROOT,CONTROL,RESULT,LEASE,LEASE_SHA,PLAN_SHA,CANDIDATE,GATES,SCRIPTS,sha,proposal_check)
REPO='kaicreator-mm/mt-pruning-platform'
DESIGN='research/r38-r2-design';TASK='task/r38-r2-t01'
DIR='docs/research/r38-r2/t01/complete-witness-delta'
ACT='docs/research/r38-r2/activation/t01-complete-witness-activation.json'
STAGE=ROOT/'r38-r2-t01-complete-witness-v1'
PYTHON=ROOT/'r29-k64-qlora-feas-v1/venv/bin/python'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','-p','22022','cc@localhost']
def gh(path):
 return json.loads(SP.check_output(['gh','api',path],text=True))
def comments(issue):
 s=SP.check_output(['gh','api','--paginate','--slurp',f'repos/{REPO}/issues/{issue}/comments?per_page=100'],text=True)
 return [c for page in json.loads(s) for c in page]
def ref(branch):return gh(f'repos/{REPO}/git/ref/heads/{branch}')['object']['sha']
def content(path,rev):
 x=gh(f'repos/{REPO}/contents/{path}?ref={rev}');assert x['encoding']=='base64'
 return base64.b64decode(x['content'])
def json_at(path,rev):return json.loads(content(path,rev))
def comment(n,issue):
 c=gh(f'repos/{REPO}/issues/comments/{n}')
 assert c['issue_url'].endswith('/issues/'+str(issue))
 assert c['author_association'] in ('OWNER','MEMBER','COLLABORATOR')
 return c
def fields(body):
 pairs={}
 for l in body.splitlines():
  if re.fullmatch(r'[A-Z][A-Z_0-9]*=[^\r\n]+',l):
   k,v=l.split('=',1);assert k not in pairs,(k,'duplicate field');pairs[k]=v
 return pairs
def structured(c):
 b=c['body']
 if not b.startswith('<!-- ads:github -->\n```yaml\n'):return None
 return json.loads(b.split('```yaml\n',1)[1].split('\n```',1)[0])['data']
def verify(tmp):
 integration=ref(DESIGN)
 m=json_at(ACT,integration) # currently absent => HOLD; do not infer from latest comment alone
 assert m['status']=='ACTIVE_EXACT_REVIEWED_DELTA' and m['cap']==38 and m['consumed_before']==9 and m['candidate_head']==CANDIDATE
 h=m['review_head'];tree=m['review_tree']
 assert gh(f'repos/{REPO}/git/commits/{h}')['tree']['sha']==tree
 for name in ('bound-plan.json','frozen-execution-contract.json'):
  p=tmp/name;p.write_bytes(content(DIR+'/'+name,h))
  assert content(DIR+'/'+name,integration)==p.read_bytes()
 plan=tmp/'bound-plan.json';prop=tmp/'frozen-execution-contract.json'
 p,c=proposal_check(plan,prop)
 assert m['proposal_sha256']==sha(prop) and m['bound_plan_sha256']==PLAN_SHA
 rv=comment(m['review_id'],30);r=fields(rv['body'])
 assert 'MT_PRUNING_R38_R2_T01_COMPLETE_WITNESS_EXECUTION_DELTA_INDEPENDENT_ACCEPTANCE' in rv['body']
 assert r['VERDICT']=='ACCEPT_SCOPED' and all(r[k]=='0' for k in ('P0','P1','P2'))
 assert r['EXACT_HEAD']==h and r['EXACT_TREE']==tree and r['FROZEN_CONTRACT_SHA256']==sha(prop)
 own=comment(m['owner_id'],30);o=fields(own['body'])
 assert own['id']>rv['id'] and own['user']['login']==REPO.split('/')[0]
 assert o=={'OUTPUT_LABEL':'MT_PRUNING_R38_R2_T01_COMPLETE_WITNESS_OWNER_ACTIVATION','OWNER_SCOPE':'ACTIVATE_EXACT_38_ONLY','REVIEW_ID':str(rv['id']),'EXACT_HEAD':h,'EXACT_TREE':tree,'FROZEN_CONTRACT_SHA256':sha(prop),'BOUND_PLAN_SHA256':PLAN_SHA,'CAP':'38','CONSUMED_BEFORE':'9'}
 pack=json_at('docs/research/r38-r2/activation/effective-task-packs.json',integration)
 old=json_at('docs/research/r38-r2/activation/effective-task-packs.json','ca20f5dd0b73dbcd0e228d5b167c9dd47668c196')
 assert set(pack)==set(old) and all(pack[k]==old[k] for k in old if k!='T01') and pack['T01']['cap']['candidate_arms']==38
 assert all(pack['T01'][k]==old['T01'][k] for k in old['T01'] if k not in ('cap','authority_refs','acceptance'))
 assert {k:v for k,v in pack['T01']['cap'].items() if k!='candidate_arms'}=={k:v for k,v in old['T01']['cap'].items() if k!='candidate_arms'}
 assert gh(f'repos/{REPO}/issues/93')['state']=='closed'
 assert {x['number'] for x in gh(f'repos/{REPO}/issues/96/dependencies/blocked_by')}=={93}
 assert {x['number'] for x in gh(f'repos/{REPO}/issues/96/dependencies/blocking')}=={106,115}
 issue=gh(f'repos/{REPO}/issues/96')
 assert issue['state']=='open' and 'state:implementing' in {x['name'] for x in issue['labels']}
 es=[(x,structured(x)) for x in comments(96)];es=[(x,d) for x,d in es if d and d.get('protected_claim_key')==REPO+'#96:builder:__default__']
 claims=[(x,d) for x,d in es if d.get('event')=='DISPATCH_CLAIMED' and d.get('claim_generation')==3]
 assert len(claims)==1
 cl,d=claims[0];jit=ref(TASK)
 prior=[(x,z) for x,z in es if z.get('event')=='DISPATCH_CLAIMED' and z.get('claim_generation')==2]
 assert len(prior)==1
 assert any(prior[0][0]['id']<x['id']<cl['id'] and z.get('claim_generation')==2 and z.get('dispatch_state')=='SUPERSEDED' for x,z in es)
 assert d['standard_revision']=='933c4fd3e0e1b9f1a73ed6a9b552077baaf5376c'
 assert d['admission_mode']=='SINGLE_WRITER_ADMISSION'
 assert d['dispatch']['repository']==REPO and d['dispatch']['task']=='R38-R2-T01'
 assert d['task_pack_ref']==f'https://github.com/{REPO}/blob/{integration}/docs/research/r38-r2/activation/effective-task-packs.json (key T01)'
 assert d['sha']==jit and d['expected_base_sha']==integration and d['dispatch_state']=='CLAIMED'
 assert not any(x['id']>cl['id'] and z.get('dispatch_state') in ('SUPERSEDED','RELEASED','CLOSED','REVOKED','CLAIMED') for x,z in es)
 rq=int(d['canonical_admission_ref'].split('@')[1]);req=structured(comment(rq,96))
 assert req['event']=='DISPATCH_REQUEST' and req['dispatch_state']=='QUEUED'
 assert req['claim_generation']==3 and req['dispatch_id']==d['dispatch_id'] and req['sha']==jit and req['expected_base_sha']==integration
 jm=json_at('.agent/execution/R38-R2-T01/MANIFEST.yaml',jit)
 assert jm['base_sha']==integration and d['dispatch']['requested_head_sha']==jit and d['dispatch']['expected_base_sha']==integration
 assert d['execution_pack_ref']==f'https://github.com/{REPO}/tree/{jit}/.agent/execution/R38-R2-T01'
 for name,hashval in c['runtime_scripts'].items():
  path='scripts/r38_r2/t01/'+name
  q=tmp/name;q.write_bytes(content(path,h));assert sha(q)==hashval and content(path,jit)==q.read_bytes()
 assert content(DIR+'/frozen-execution-contract.json',jit)==prop.read_bytes()
 assert content(DIR+'/bound-plan.json',jit)==plan.read_bytes()
 handoff={'status':'CANONICAL_GITHUB_AUTHORITY_VERIFIED','repository':REPO,'review_id':rv['id'],'owner_id':own['id'],'review_head':h,'review_tree':tree,'integration':integration,'jit':jit,'claim_id':cl['id'],'claim_generation':3,'request_id':rq,'proposal_sha256':sha(prop),'bound_plan_sha256':PLAN_SHA,'runtime_scripts':c['runtime_scripts'],'causal_runner':c['causal_runner'],'root':str(RESULT),'control':str(CONTROL),'activation_manifest_sha256':hashlib.sha256(content(ACT,integration)).hexdigest()}
 (tmp/'verified-handoff.json').write_text(json.dumps(handoff,indent=2)+'\n')
 return handoff
def remote(*args):return SP.check_output(SSH+[' '.join(map(lambda x:shlex.quote(str(x)),args))],text=True)
def checkpoint_comments(h):
 xs=[]
 for c in comments(96):
  b=c['body']
  if not b.startswith('MT_PRUNING_R38_R2_T01_CANONICAL_EXECUTION_CHECKPOINT\n'):continue
  assert c['user']['login']==REPO.split('/')[0] and c['author_association']=='OWNER'
  x=json.loads(b.split('\n',1)[1])
  assert x['claim_id']==h['claim_id'] and x['proposal_sha256']==h['proposal_sha256']
  xs.append(x)
 return xs
def post_checkpoint(x):
 body='MT_PRUNING_R38_R2_T01_CANONICAL_EXECUTION_CHECKPOINT\n'+json.dumps(x,sort_keys=True)
 res=json.loads(SP.check_output(['gh','api',f'repos/{REPO}/issues/96/comments','-X','POST','--input','-'],input=json.dumps({'body':body}),text=True))
 assert comment(res['id'],96)['body']==body
def main(mode):
 if not __debug__:raise RuntimeError('HOLD: assertions must be enabled')
 assert mode in ('verify','initialize','run')
 with tempfile.TemporaryDirectory(prefix='t01-canonical-') as q:
  tmp=P.Path(q);h=verify(tmp)
  if mode=='verify':print(json.dumps(h,indent=2));return
  cs=checkpoint_comments(h)
  if mode=='initialize':
   assert not cs
   # Create the sole canonical execution; no automatic reinitialization or restore.
   remote('test','!','-e',CONTROL);remote('test','!','-e',RESULT)
   SP.run(['scp','-q','-P','22022',*map(str,tmp.iterdir()),f'cc@localhost:{STAGE}/'],check=True)
   x=json.loads(remote(PYTHON,'-B',STAGE/'dispatch_repaired_arm.py','initialize'))
   assert x['consumed']==9 and x['events']==0
   post_checkpoint(dict(x,claim_id=h['claim_id'],proposal_sha256=h['proposal_sha256']))
   print(json.dumps(x));return
  assert cs and cs[0]['consumed']==9 and cs[0]['events']==0
  assert all(x['anchor_sha256']==cs[0]['anchor_sha256'] for x in cs)
  assert all(b['events']==a['events']+2 and b['consumed']==a['consumed']+1 for a,b in zip(cs,cs[1:]))
  last=cs[-1]
  # Source readback has to match external checkpoint, including immutable anchor.
  x=json.loads(remote(PYTHON,'-B',STAGE/'dispatch_repaired_arm.py','status',last['anchor_sha256']))
  for k in ('anchor_sha256','checkpoint_sha256','consumed','events'):assert x[k]==last[k]
  assert x['authority_sha256']==sha(tmp/'verified-handoff.json') and not x['hold'] and x['next']
  assert remote('sha256sum',LEASE).split()[0]==LEASE_SHA
  unit=f'lease-r38-r2-t01-repair-g3-{x["consumed"]+1:02d}';holder=f'r38-r2-t01-repair-g3-{x["consumed"]+1:02d}'
  # Every invocation is exactly one #27 lease. No alternate source-host entry.
  remote(LEASE,'run','--holder',holder,'--project','mt-pruning-platform','--batch',holder,'--unit',unit,'--kind','gpu','--max-minutes','15','--hold-akg-lock','--',PYTHON,'-B',STAGE/'dispatch_repaired_arm.py','run',last['anchor_sha256'],last['checkpoint_sha256'],unit,holder)
  # Successful release and source readback must precede publishing new checkpoint.
  receipt=json.loads(remote(PYTHON,'-B',STAGE/'dispatch_repaired_arm.py','release',unit,holder,last['anchor_sha256']))
  assert receipt['events']==last['events']+2 and receipt['consumed']==last['consumed']+1
  post_checkpoint(dict(receipt,claim_id=h['claim_id'],proposal_sha256=h['proposal_sha256']))
  print(json.dumps(receipt,indent=2))
if __name__=='__main__':main(sys.argv[1])
