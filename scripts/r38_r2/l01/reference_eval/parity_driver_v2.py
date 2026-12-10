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
CODE=STAGE/'reference-parity-driver-v2'
OUT=STAGE/'reference-parity-witness-v2'
PRIOR=STAGE/'reference-parity-witness-v1'
SYSTEM_PYTHON=Path('/usr/bin/python3')
RUNTIME_PIN='2c2d067a7328beedd74f95778adcee2637e13b3c9f4e734e51db29dd89355f56'
LEASE_PIN='29b3efbdc9f751963686f5d7abac112fc20803973fc6f3bdd0aa703a6fe84ad8'
REFUSAL={'dispatch.json':'3651935fac52d70f9c034420b93c432083683f710c646b838b5f64878d3bd659','terminal.json':'5ae580e5921e2d9c70955baa93351a96af68cc8bd319afb6fd1523a82504544d','01/attempt.json':'86f696447e1503acb955856f24256ca9745a1cdb2c8575387a4f653e1d480f0c','01/stderr':'9fa87d17a41a26599918ea4afd780a92e3d4b41a02702dff43604b41c55899e4','01/stdout':'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'}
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
FILES=('parity_driver_v2.py','parity_witness.py','training_evidence.py','segments.py','receipt_binding.py','runtime-fingerprint/runtime_identity.py','runtime-fingerprint/admission.py')
ORIGINAL={'run_packed.py':'87712dd5abc4445d0c2a7d13f059436f7160d494f3526feaf7216ddb1a8e2077','prepare_inputs.py':'9ec5619ffef6016c844063453828432110c3b3275cdf2738dde50915437155d4','matched_loop.py':'4bad225ee64cd1810c9f733734413f6fa6e8274aaa9c58764cdc5188149f6660'}
MONITOR='5342757034e0245717a224e7ab8ea07e5ccb13ad397e166c2d862323554e2cfa'
RUNTIME_FILES={'runtime_identity.py':'b8e35b9a4bd44f47db83e0635b10303cd6828a399f3921c6370197a142e0e59b','admission.py':'23c982611cbf59a96ab84b141deae95ff53fcfab0f15929f2eed62b91bd0101e'}
LABEL='OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_REFERENCE_PARITY_V2_EXACT_DRIVER_ADMISSION\n'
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
    require(c['schema']=='r38-r2-l01-reference-parity-admission/v2' and c['review_id']==REVIEW and c['training_seal']==SEAL and c['max_invocations']==6 and c['max_decisions']==68,'admission scope')
    require(c['prior_admission']==7582244197 and c['prior_refusal']==7582328206 and c['prior_reserved_invocations']==1 and c['prior_reserved_decisions']==17 and c['max_combined_reserved_invocations']==7 and c['max_combined_reserved_decisions']==85,'replacement accounting')
    require(c['max_cases']==2 and c['max_logical_generations']==4 and c['max_lease_minutes']==25 and c['max_memory_mib']==15000 and c['unit_max_seconds']==10800 and c['unit']=='mt-pruning-l01-reference-parity-v2','fixed scope')
    require(c['runtime_sha256']==RUNTIME_PIN and c['lease_sha256']==LEASE_PIN,'runtime or lease admission drift')
    review=comment(c['driver_review_id'])
    require('OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_REFERENCE_PARITY_V2_ROLE_SEPARATION_INDEPENDENT_ACCEPTANCE' in review,'review type')
    require(hashlib.sha256(review.encode()).hexdigest()==c['driver_review_body_sha256'] and 'ROLE=INDEPENDENT_NON_IMPLEMENTER' in review and 'VERDICT=ACCEPT_SCOPED' in review and 'EXACT_HEAD='+c['head'] in review and 'EXACT_TREE='+c['tree'] in review,'v2 driver review drift')
    refusal()
    rev=comment(REVIEW)
    require('VERDICT=ACCEPT_SCOPED' in rev and 'EXACT_HEAD='+REVIEW_HEAD in rev and 'BOUNDED_QUALIFICATION_SCOPE_AND_BUDGET=ACCEPT_SCOPED' in rev and hashlib.sha256(rev.encode()).hexdigest()==c['review_body_sha256'],'review drift')
    require(branch(BRANCH)==c['head'] and api('git/commits/'+c['head'])['tree']['sha']==c['tree'],'candidate drift')
    require(branch('task/r38-r2-l01')==TASK and branch('research/r38-r2-design')==INTEGRATION,'task drift')
    require(set(c['files'])==set(FILES),'driver file closure')
    for f,h in c['files'].items():require(file_hash(CODE/f)==h,'driver code drift '+f)
    require(Path(__file__).resolve()==CODE/'parity_driver_v2.py','noncanonical driver')
    issue=api('issues/97');require(issue['state']=='open' and 'state:implementing' in [x['name'] for x in issue['labels']],'task state')
    require(not (STAGE/'eval').exists(),'legacy/panel evaluation already exists')
    return c
def refusal():
    require(PRIOR.is_dir() and {str(p.relative_to(PRIOR)) for p in PRIOR.rglob('*') if p.is_file()}==set(REFUSAL),'prior refusal shape')
    for f,h in REFUSAL.items():require(file_hash(PRIOR/f)==h,'prior refusal byte drift '+f)
    require(read(PRIOR/'terminal.json')['status']=='HOLD_NO_REPLAY' and read(PRIOR/'terminal.json')['completed_releases']==0,'prior terminal')
    require(read(PRIOR/'01/attempt.json')['cap']==17 and read(PRIOR/'01/attempt.json')['admission']==7582244197,'prior attempt identity')
    require(not any(r.get('batch')=='r38-r2-l01-reference-parity-v1-01' for r in releases()),'prior acquired release')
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
def cpu_boundary():
    require(Path(sys.executable)==SYSTEM_PYTHON and 'torch' not in sys.modules and 'run_packed' not in sys.modules,'CPU coordinator imported model runtime')
def child_preflight():
    # No persistent model runtime in the coordinator. This child uses the
    # pinned interpreter, imports original prepare only, and exits before
    # resource admission; raw fit prefix is confined to local pipe.
    require(Path(sys.executable)==PYTHON,'preflight interpreter drift')
    h=runtime_pin();require(h==RUNTIME_PIN,'runtime drift')
    original,p,c,inputs=prepare()
    require(not original.torch.cuda.is_initialized(),'CPU preflight initialized CUDA')
    print(json.dumps(dict(runtime_sha256=h,inputs=inputs),sort_keys=True),flush=True)
def checked_preflight(result):
    require(result['runtime_sha256']==RUNTIME_PIN and len(result['inputs'])==2,'preflight shape/runtime')
    for case,(arm,group,direction),length in zip(result['inputs'],CASES,(150,54)):
        require((case['arm'],case['group'],case['direction'])==(arm,group,direction) and len(case['prompt'])==length,'fixed input drift')
        require(all(type(t)==int and 0<=t<120832 for t in case['prompt']),'fit prefix token drift')
        require(len(case['checkpoint_sha256'])==64 and len(case['fit_token_sha256'])==64,'fit/checkpoint pin')
    expected=(
        ('38f411476951cff9ea4e380abb3de3cd3921c30409fcbafa99e62551ecaabd16','56c877d60af22ad68e4b0f9f3c3c75772c90224b4cc1c76cd63ff0987f1bf8c5','a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'),
        ('a6138c4da5692d8905032d316c4fa6d02cde141a8e7540a672c1edcd9b96fa69','c010cbc47ce7b06bac0a2b3e07deddd27250d8dac8a47691fcf3dda596c777e5','a2bf438624791f7c01ee8b58bac01e84ebddb500c31aad8ea9fb2d9ba393c116'))
    for case,pins in zip(result['inputs'],expected):
        require((sha(case['prompt']),case['fit_token_sha256'],case['checkpoint_sha256'])==pins,'sealed preflight identity drift')
    return result['inputs']
def cpu_preflight():
    cpu_boundary()
    result=json.loads(subprocess.check_output([str(PYTHON),'-I','-B','-X','pycache_prefix='+str(STAGE/'kv-no-pyc-v1'),str(CODE/'parity_driver_v2.py'),'preflight'],timeout=240))
    cpu_boundary()
    return checked_preflight(result)
def guard_idle():
    cpu_boundary()
    require(file_hash(LEASE)==LEASE_PIN,'lease script drift')
    # Existing status contains legacy non-JSON quoting of locks/units.
    # Use the exact numeric/null fields only; original guard still decides.
    import re
    raw=subprocess.check_output([str(LEASE),'status'],text=True,timeout=20)
    for name,want in {'lease':'null','locks_all_free':'1','gpu_used_mib':'0','gpu_compute_apps':'0','mt_procs':'0'}.items():
        require(len(re.findall(r'"'+name+r'"\s*:\s*'+want+r'(?=\s*[,}])',raw))==1,'actual resource guard not idle: '+name)
    return {'lease':None,'locks_all_free':1,'gpu_used_mib':0,'gpu_compute_apps':0,'mt_procs':0}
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
    require(att['slot']==slot and att['admission']==cid and att['cap'] in (17,16,1) and att['batch']==f'r38-r2-l01-reference-parity-v2-{slot:02}','attempt scope')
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
    start=time.monotonic();cpu_boundary();a=admit(cid)
    with (OPS/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        snapshot();guard_idle();inputs=cpu_preflight();snapshot();guard_idle()
        OUT.mkdir(mode=0o700,exist_ok=False);sync(OUT.parent)
        write(OUT/'dispatch.json',dict(admission=cid,training_seal=SEAL,scope='fit-only parity; no evaluation',prior_refused_slots=1,prior_reserved_decisions=17,actual_model_load_cap=6,actual_decision_cap=68))
        seals=[]
        def invoke(slot,case,ids,cap):
            require(time.monotonic()-start<10800-1650,'outer time bound')
            require(admit(cid)==a,'admission changed')
            snapshot();guard_idle()
            require(time.monotonic()-start<10800-1800,'outer time bound before lease')
            d=OUT/f'{slot:02}';d.mkdir(mode=0o700,exist_ok=False);sync(OUT)
            batch=f'r38-r2-l01-reference-parity-v2-{slot:02}'
            att=dict(slot=slot,admission=cid,batch=batch,case={k:v for k,v in case.items() if k!='prompt'},prefix_sha256=sha(ids),cap=cap,prior_worker_sha256=seals[-1]['worker_sha256'] if cap==1 else None)
            write(d/'attempt.json',att)
            cpu_boundary()
            with (d/'stdout').open('xb') as o,(d/'stderr').open('xb') as e:
                rc=subprocess.run([str(LEASE),'run','--holder',batch,'--project','mt-pruning-platform','--batch',batch,'--kind','gpu','--max-minutes','25','--hold-akg-lock','--',str(PYTHON),'-I','-B','-X','pycache_prefix='+str(STAGE/'kv-no-pyc-v1'),str(CODE/'parity_driver_v2.py'),'worker',str(cid),str(slot)],stdout=o,stderr=e).returncode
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
            report=execute_cases(inputs,invoke);snapshot();guard_idle()
            write(OUT/'terminal.json',dict(**report,seals=seals,evaluation='HOLD',combined_reserved_invocations=1+report['invocations'],combined_reserved_decisions=17+report['reserved_decisions']))
            print(json.dumps(report,sort_keys=True),flush=True)
            return 0 if report['status']=='PASS_TWO_FIXED_BOUNDARY_WITNESSES' else 2
        except BaseException as exc:
            write(OUT/'terminal.json',dict(status='HOLD_NO_REPLAY',error_type=type(exc).__name__,completed_releases=len(seals),seals=seals,combined_reserved_invocations=1+len(list(OUT.glob('*/attempt.json'))),combined_reserved_decisions=17+sum(read(f)['cap'] for f in OUT.glob('*/attempt.json')),evaluation='HOLD'))
            raise
def main():
    os.umask(0o077)
    require(sys.flags.isolated and sys.dont_write_bytecode and sys.flags.optimize==0 and sys.pycache_prefix==str(STAGE/'kv-no-pyc-v1') and not Path(sys.pycache_prefix).exists(),'isolated interpreter required')
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['controller','worker','preflight']);p.add_argument('cid',type=int,nargs='?');p.add_argument('slot',type=int,nargs='?');a=p.parse_args()
    if a.mode=='preflight':
        require(a.cid is None and a.slot is None,'preflight scope');child_preflight();return 0
    require(a.cid is not None,'admission required')
    if a.mode=='worker':
        require(Path(sys.executable)==PYTHON and a.slot is not None,'worker interpreter/slot');worker(a.cid,a.slot);return 0
    require(a.slot is None,'controller slot');cpu_boundary();return controller(a.cid)
if __name__=='__main__':sys.exit(main())
