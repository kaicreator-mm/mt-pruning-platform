"""One finite, independently loaded, fit-only parity qualification.
Requires exact live controller admission. No training, held evaluation or retry.
"""
import argparse,fcntl,hashlib,json,math,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from segments import require,sha,read,write,sync
from receipt_binding import file_hash
from parity_witness import CASES,compare,checked,EOS
from training_evidence import verify
ROOT=Path.home()/'.cache/mt-pruning'
STAGE=ROOT/'r38-r2-l01-matched-v1'
OPS=ROOT/'r38-r2-l01-supervision-v1'
CODE=STAGE/'reference-parity-driver-v1'
OUT=STAGE/'reference-parity-witness-v1'
PYTHON=ROOT/'r29-k64-qlora-feas-v1/venv/bin/python'
LEASE=Path.home()/'audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh'
PLAN='ae76b29ca2d19a73ce0716790d6ca1f79689720fd51db20bcb0b43f6b3889802'
SEAL='e74a2bf8309c9c364421343c12d87c2a613df1cc926ba297cd46e07305bedb62'
REPO='kaicreator-mm/mt-pruning-platform'
TASK='3525dc8289c0afb1ef3347d444da9cc7bb2f849f'
INTEGRATION='1490a8b8d3374bfbc73371582508c35a98eb48ef'
REVIEW=7581559244
REVIEW_HEAD='8e0e790866e9e7197b3aae8da1d0406c392ff234'
BRANCH='research/r38-r2-l01-final-training-evidence'
OWNER=274507369
FILES=('parity_driver.py','parity_witness.py','training_evidence.py','segments.py','receipt_binding.py','runtime-fingerprint/runtime_identity.py','runtime-fingerprint/admission.py')
ORIGINAL={'run_packed.py':'87712dd5abc4445d0c2a7d13f059436f7160d494f3526feaf7216ddb1a8e2077','prepare_inputs.py':'9ec5619ffef6016c844063453828432110c3b3275cdf2738dde50915437155d4','matched_loop.py':'4bad225ee64cd1810c9f733734413f6fa6e8274aaa9c58764cdc5188149f6660'}
MONITOR='5342757034e0245717a224e7ab8ea07e5ccb13ad397e166c2d862323554e2cfa'
RUNTIME_FILES={'runtime_identity.py':'b8e35b9a4bd44f47db83e0635b10303cd6828a399f3921c6370197a142e0e59b','admission.py':'23c982611cbf59a96ab84b141deae95ff53fcfab0f15929f2eed62b91bd0101e'}
LABEL='OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_REFERENCE_PARITY_EXACT_DRIVER_ADMISSION\n'
def api(path):
    return json.loads(subprocess.check_output(['/usr/local/bin/gh','api','--hostname','github.com','--method','GET','repos/'+REPO+'/'+path],timeout=30))
def branch(name):
    from urllib.parse import quote
    return api('branches/'+quote(name,safe=''))['commit']['sha']
def comment(cid):
    x=api('issues/comments/'+str(cid))
    require(x['id']==cid and x['user']['id']==OWNER and x['issue_url']=='https://api.github.com/repos/'+REPO+'/issues/97' and x['created_at']==x['updated_at'],'receipt owner/issue/edit drift')
    return x['body']
def admit(cid):
    body=comment(cid);require(body.startswith(LABEL),'missing exact controller admission')
    c=json.loads(body[len(LABEL):])
    require(c['schema']=='r38-r2-l01-reference-parity-admission/v1' and c['review_id']==REVIEW and c['training_seal']==SEAL and c['max_invocations']==6 and c['max_decisions']==68,'admission scope')
    rev=comment(REVIEW)
    require('VERDICT=ACCEPT_SCOPED' in rev and 'EXACT_HEAD='+REVIEW_HEAD in rev and 'BOUNDED_QUALIFICATION_SCOPE_AND_BUDGET=ACCEPT_SCOPED' in rev and hashlib.sha256(rev.encode()).hexdigest()==c['review_body_sha256'],'review drift')
    require(branch(BRANCH)==c['head'] and api('git/commits/'+c['head'])['tree']['sha']==c['tree'],'candidate drift')
    require(branch('task/r38-r2-l01')==TASK and branch('research/r38-r2-design')==INTEGRATION,'task drift')
    require(set(c['files'])==set(FILES),'driver file closure')
    for f,h in c['files'].items():require(file_hash(CODE/f)==h,'driver code drift '+f)
    require(Path(__file__).resolve()==CODE/'parity_driver.py','noncanonical driver')
    issue=api('issues/97');require(issue['state']=='open' and 'state:implementing' in [x['name'] for x in issue['labels']],'task state')
    require(not (STAGE/'eval').exists(),'legacy/panel evaluation already exists')
    return c
def releases():
    rr=[]
    for line in (ROOT.parent/'v100-shared-lease/history.ndjson').read_bytes().splitlines():
        try:x=json.loads(line)
        except (ValueError,UnicodeError):continue
        if x.get('event')=='release':rr.append(x)
    return rr
def snapshot():
    require(file_hash(OPS/'monitor.py')==MONITOR,'monitor drift')
    x=json.loads(subprocess.check_output(['/usr/bin/python3','-B',str(OPS/'monitor.py')],text=True,timeout=30))
    require(x['status']=='IDLE_OR_OTHER_WORK' and x['gpu_used_mib']==0 and not x['active_lease'] and not x['other_lease'] and not x['errors'] and not x['pending'] and x['verified_updates']==x['attempted_updates']==x['release_verified_updates']==110,'source not idle/sealed')
    return x
def runtime_pin():
    d=CODE/'runtime-fingerprint'
    for f,h in RUNTIME_FILES.items():require(file_hash(d/f)==h,'runtime fingerprint tool drift')
    raw=subprocess.check_output([str(PYTHON),'-I','-B','-X','pycache_prefix='+str(STAGE/'kv-no-pyc-v1'),str(d/'runtime_identity.py')],timeout=180)
    return hashlib.sha256(raw.rstrip(b'\n')).hexdigest()
def prepare():
    for f,h in ORIGINAL.items():require(file_hash(STAGE/'scripts/r38_r2/l01'/f)==h,'original code drift')
    sys.path.insert(0,str(STAGE/'scripts/r38_r2/l01'))
    import run_packed as original
    p,c,fit,*_=original.prepare(STAGE,include_eval=False)
    e=read(ROOT/'r38-r2-l01-final-evidence-v1/training-evidence.json')
    pins=verify(STAGE,p,PLAN,releases(),original.contiguous_receipts,e,SEAL)
    inputs=[]
    for (arm,group,direction),length in zip(CASES,(150,54)):
        row=fit[group];prompt=row['ids'][:row['start']]
        require(row['direction']==direction and len(prompt)==length,'fixed fit identity')
        inputs.append(dict(arm=arm,group=group,direction=direction,prompt=prompt,fit_token_sha256=row['token_record_sha256'],checkpoint_sha256=pins[arm] if arm in pins else p['base_sha256']))
    require(not original.torch.cuda.is_initialized(),'unexpected CUDA initialization')
    return original,p,c,inputs
def execute_cases(inputs,invoke):
    """Strict sequential budget. invoke returns only after successful release."""
    used=0;reserved=0;reports=[]
    for case in inputs:
        local=[]
        def call(ids,n,eos):
            nonlocal used,reserved
            expected=(17,16,1)
            require(len(local)<3 and n==expected[len(local)] and eos==EOS and used<6 and reserved+n<=68,'global invocation/decision budget')
            require(ids==case['prompt']+(local[-1][0] if n==1 else []),'prefix drift')
            used+=1;reserved+=n
            result=checked(invoke(used,case,ids,n),n);local.append(result)
            return result
        report=compare(case['prompt'],call,call)
        reports.append(dict(arm=case['arm'],group=case['group'],**report))
        if report['status']!='PASS_BOUNDARY_WITNESS':break
    return dict(status='PASS_TWO_FIXED_BOUNDARY_WITNESSES' if len(reports)==2 and all(r['status']=='PASS_BOUNDARY_WITNESS' for r in reports) else 'HOLD_WITNESS',reserved_decisions=reserved,invocations=used,cases=reports)
def worker(cid,slot):
    a=admit(cid);require(1<=slot<=6,'slot')
    d=OUT/f'{slot:02}'
    att=read(d/'attempt.json')
    require(att['slot']==slot and att['admission']==cid and att['cap'] in (17,16,1) and att['batch']==f'r38-r2-l01-reference-parity-v1-{slot:02}','attempt scope')
    require(runtime_pin()==a['runtime_sha256'],'effective runtime drift')
    original,p,c,inputs=prepare()
    case=inputs[(slot-1)//3];cap=(17,16,1)[(slot-1)%3]
    require(att['cap']==cap and att['case']=={k:v for k,v in case.items() if k!='prompt'},'fixed case/cap drift')
    ids=case['prompt']
    if cap==1:
        prev=OUT/f'{slot-1:02}'/'worker.json'
        require(file_hash(prev)==att['prior_worker_sha256'],'prior worker drift')
        x=read(prev);require(x['stop']=='LENGTH' and len(x['tokens'])==16,'tail prefix')
        ids=ids+x['tokens']
    require(sha(ids)==att['prefix_sha256'],'exact prefix drift')
    lease=original.validate_lease(att['batch'])
    require(not (d/'worker-attempt.json').exists(),'worker replay')
    write(d/'worker-attempt.json',dict(attempt_sha256=file_hash(d/'attempt.json'),lease=lease))
    t=time.monotonic();torch=original.torch
    torch.cuda.init();torch.cuda.reset_peak_memory_stats();original.mem()
    arm=next(x for x in p['arms'] if x['id']==case['arm'])
    m,decode,path=original.model_load(c);adapter=None
    if arm['updates']:
        ck=STAGE/'runs'/arm['id']/'22.pt'
        require(file_hash(ck)==case['checkpoint_sha256'],'adapter checkpoint drift')
        state=torch.load(ck,map_location='cpu',weights_only=True)
        require(state['arm']==arm['id'] and state['update']==22 and state['plan_sha256']==PLAN,'adapter state drift')
        adapter=original.WindowAdapter().cuda();adapter.load_state_dict(state['adapter'])
    original.mem()
    tokens,stop,calls=checked(original.greedy(m,decode,adapter,arm,ids,cap,EOS),cap)
    mem=original.mem();require(0<mem['peak_allocated_mib']<=mem['peak_reserved_mib']<=15000,'memory')
    require(file_hash(path)==p['base_sha256'],'base changed')
    decisions=len(tokens)+(stop=='EOS')
    require(calls==8*(47+arm['extra_physical_block_visits'])*(decisions*len(ids)+decisions*(decisions-1)//2),'actual routed visit drift')
    write(d/'worker.json',dict(lease=lease,batch=att['batch'],attempt_sha256=file_hash(d/'attempt.json'),worker_attempt_sha256=file_hash(d/'worker-attempt.json'),tokens=tokens,stop=stop,calls=calls,decisions=decisions,memory=mem,load_inclusive_seconds=time.monotonic()-t))
def controller(cid):
    a=admit(cid)
    with (OPS/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        snapshot();require(runtime_pin()==a['runtime_sha256'],'runtime drift')
        original,p,c,inputs=prepare()
        OUT.mkdir(mode=0o700,exist_ok=False);sync(OUT.parent)
        write(OUT/'dispatch.json',dict(admission=cid,training_seal=SEAL,scope='fit-only parity; no evaluation'))
        start=time.monotonic();seals=[]
        def invoke(slot,case,ids,cap):
            require(time.monotonic()-start<10800-1650,'outer time bound')
            require(admit(cid)==a,'admission changed')
            snapshot()
            d=OUT/f'{slot:02}';d.mkdir(mode=0o700,exist_ok=False);sync(OUT)
            batch=f'r38-r2-l01-reference-parity-v1-{slot:02}'
            att=dict(slot=slot,admission=cid,batch=batch,case={k:v for k,v in case.items() if k!='prompt'},prefix_sha256=sha(ids),cap=cap,prior_worker_sha256=seals[-1]['worker_sha256'] if cap==1 else None)
            write(d/'attempt.json',att)
            with (d/'stdout').open('xb') as o,(d/'stderr').open('xb') as e:
                rc=subprocess.run([str(LEASE),'run','--holder',batch,'--project','mt-pruning-platform','--batch',batch,'--kind','gpu','--max-minutes','25','--hold-akg-lock','--',str(PYTHON),'-I','-B','-X','pycache_prefix='+str(STAGE/'kv-no-pyc-v1'),str(CODE/'parity_driver.py'),'worker',str(cid),str(slot)],stdout=o,stderr=e).returncode
            require(rc==0,'lease or worker failed')
            x=read(d/'worker.json');w=read(d/'worker-attempt.json')
            require(x['attempt_sha256']==w['attempt_sha256']==file_hash(d/'attempt.json') and x['worker_attempt_sha256']==file_hash(d/'worker-attempt.json') and x['lease']==w['lease'] and x['batch']==batch,'worker receipt drift')
            rr=[r for r in releases() if r.get('unit')==x['lease']]
            require(len(rr)==1 and rr[0]['batch']==batch and rr[0]['project']=='mt-pruning-platform' and rr[0]['kind']=='gpu' and rr[0]['rc']==0 and rr[0]['tree_terminated'] is True,'actual release missing')
            require(x['lease'] not in {s['lease'] for s in seals},'lease reuse')
            snapshot()
            result=checked((x['tokens'],x['stop'],x['calls']),cap)
            require(x['decisions']==len(result[0])+(result[1]=='EOS') and 0<x['memory']['peak_allocated_mib']<=x['memory']['peak_reserved_mib']<=15000 and math.isfinite(x['load_inclusive_seconds']) and x['load_inclusive_seconds']>0,'worker resource/decision receipt')
            seal=dict(slot=slot,lease=x['lease'],batch=batch,worker_sha256=file_hash(d/'worker.json'),release_sha256=sha(rr[0]),token_sha256=sha(x['tokens']),memory=x['memory'],load_inclusive_seconds=x['load_inclusive_seconds'],decisions=x['decisions'],cap=cap)
            write(d/'seal.json',seal);seals.append(seal)
            return result
        try:
            report=execute_cases(inputs,invoke);snapshot()
            write(OUT/'terminal.json',dict(**report,seals=seals,evaluation='HOLD'))
            print(json.dumps(report,sort_keys=True),flush=True)
            return 0 if report['status']=='PASS_TWO_FIXED_BOUNDARY_WITNESSES' else 2
        except BaseException as exc:
            write(OUT/'terminal.json',dict(status='HOLD_NO_REPLAY',error_type=type(exc).__name__,completed_releases=len(seals),seals=seals,evaluation='HOLD'))
            raise
def main():
    os.umask(0o077)
    require(sys.flags.isolated and sys.dont_write_bytecode and sys.flags.optimize==0 and sys.pycache_prefix==str(STAGE/'kv-no-pyc-v1') and not Path(sys.pycache_prefix).exists(),'isolated interpreter required')
    require(Path(sys.executable)==PYTHON,'interpreter drift')
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['controller','worker']);p.add_argument('cid',type=int);p.add_argument('slot',type=int,nargs='?');a=p.parse_args()
    if a.mode=='worker':worker(a.cid,a.slot);return 0
    require(a.slot is None,'controller slot');return controller(a.cid)
if __name__=='__main__':sys.exit(main())
