"""Candidate source-owned formal evaluator. Requires exact scoped runtime admission.
No diagnostic replay, no legacy CLI, no implicit feasibility or execution authority.
"""
import argparse,datetime,fcntl,hashlib,json,math,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from segments import Segments,read,write,sha,require,sync
from receipt_binding import file_hash,manifest,verify
from grouped_continuation import run_group,reconcile,budget,progress,check_resource,WALL_CAP,LEASE_CAP,REQUEST_CAP,DECISION_CAP,SEGMENT_CAP,EOS
from continuation_resource_plan import plan as make_plan
import parity_driver_v2 as base
STAGE=base.STAGE
V2_CODE=STAGE/'reference-grouped-recovery-v2'
CODE=STAGE/'reference-grouped-recovery-v3'
OLD_OUT=STAGE/'reference-formal-grouped-v1'
V2_OUT=STAGE/'reference-formal-recovery-v2'
OUT=STAGE/'reference-formal-recovery-v3'
OLD_CTRL=base.OPS/'reference-formal-grouped-v1'
V2_CTRL=base.OPS/'reference-formal-recovery-v2'
CTRL=base.OPS/'reference-formal-recovery-v3'
OLD_ADMISSION=7585731456
OLD_EVIDENCE='207eea544dd94ae8cb2c4a0597b86adf40f9d82815f2de49506d651410f22fdf'
OLD_WALL=2162.754
V2_WALL=4687.412
INHERITED_WALL=6851.0  # conservative upward rounding of both actual service lifetimes
V2_ADMISSION=7588164338
V2_HEAD='0e9db01b16e15104af9a04b49adba22945b09a9f'
V2_TREE='711929c43979449997cb0ca826c6c7ff80bdb163'
V2_CLOSURE='6b7109be1cf55396f2d6051af84d1345a0ac9b47591d4a877941cacfcce9eee5'
V2_RECOVERY_TERMINAL='0c3c76be6f7c601b16e83f89b0725d1d4dff747466bb26ad27afb9859136b196'
V3_BRANCH='research/r38-r2-l01-recovery-v3'
ORIGINAL_DEADLINE=1797510014.8991466
WAIT_CAP=1800
POLL=30
PLAN_SHA='47cdfb66298cccc9324e8c6f5db1b56c706730da4e9ff4652faf86a3bcaa203c'
META_SHA='5b5df2a5bf47f28e44765969698f8b95b41b772819793884098f6fd4b9e9242b'
V2_TERMINAL='ce3308b7bf605fc662dc1b18ca0f2b458881825c59fbb5ab9f6bd06e20bfe67a'
DESIGN_REVIEW=7584640428
METRIC_PIN='730e75e91cf7bc3c2dfeb27fe8f93b3ab41ea980229b155310d898c9fe42f52f'
METRIC_META_SHA='9a4d5f4f76089c097914ac303c812bbea61e877bdd7fc474de920cd94311448b'
METRIC_EXE=base.ROOT/'r37-d04-matched-eval-v1/venv/bin/python'
METRIC_CACHE=base.ROOT/'metric-no-pyc-v1'
LABEL='OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_GROUPED_FORMAL_RECOVERY_EXACT_ADMISSION\n'
REVIEW_LABEL='OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_FORMAL_RECOVERY_V2_FOCUSED_INDEPENDENT_ACCEPTANCE'
UNIT='mt-pruning-l01-formal-recovery-v2'
V3_UNIT='mt-pruning-l01-formal-recovery-v3'
V3_LABEL='OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_GROUPED_FORMAL_RECOVERY_V3_EXACT_ADMISSION\n'
V3_REVIEW='MT_PRUNING_R38_R2_L01_FORMAL_RECOVERY_V3_FOCUSED_INDEPENDENT_ACCEPTANCE'
FILES=('grouped_recovery.py','grouped_continuation.py','continuation_resource_plan.py','direct_feasibility.py','request_registry.py','segments.py','receipt_binding.py','training_evidence.py','parity_witness.py','parity_driver_v2.py','runtime-fingerprint/admission.py','runtime-fingerprint/runtime_identity.py','all-request-feasibility.json','continuation-resource-plan.json','metric_identity.py','metric-identity.json','actual-formal-partial-v1.json')
def plan_projection(p):
    # Only non-executable aggregate display hours depend on Python's summation
    # implementation (3.10 vs 3.14). All actual row/group fields and every
    # executable bound remain exact. Frozen plan file bytes are still pinned.
    return {**p,'scenarios':[{**r,'scenario_hours':round(r['scenario_hours'],6)} for r in p['scenarios']]}
def config():
    require(file_hash(CODE/'all-request-feasibility.json')==META_SHA and file_hash(CODE/'continuation-resource-plan.json')==PLAN_SHA,'frozen resource plan bytes')
    x=read(CODE/'all-request-feasibility.json');p=read(CODE/'continuation-resource-plan.json')
    require(plan_projection(make_plan(x))==plan_projection(p),'resource plan derivation drift')
    return p
def historical():
    base.refusal()
    require(file_hash(STAGE/'reference-parity-witness-v2/terminal.json')==V2_TERMINAL,'v2 terminal drift')
    require(not (STAGE/'eval').exists() and not (STAGE/'reference-execution-receipts').exists(),'mixed legacy evaluation')
def admit_v2(cid):
    body=base.comment(cid);require(body.startswith(LABEL),'exact admission required')
    a=json.loads(body[len(LABEL):])
    require(a['schema']=='r38-r2-l01-grouped-recovery/v2' and a['design_review_id']==DESIGN_REVIEW and a['training_seal']==base.SEAL and a['resource_plan_sha256']==PLAN_SHA and a['runtime_sha256']==base.RUNTIME_PIN and a['lease_sha256']==base.LEASE_PIN and a['metric_sha256']==METRIC_PIN and a['metric_metadata_sha256']==METRIC_META_SHA,'scope pins')
    require(a['unit']==UNIT and a['wall_seconds']==WALL_CAP and a['lease_count']==LEASE_CAP and a['request_count']==192 and a['decision_cap']==640 and a['segment_quantum']==16 and a['lease_minutes']==180 and a['gpu_mib']==15000,'approved budget')
    require(a['prior_admission']==OLD_ADMISSION and a['prior_evidence_sha256']==OLD_EVIDENCE and a['replacement_logical_index']==12 and a['max_outer_request_reservations']==193 and a['original_deadline_epoch']==ORIGINAL_DEADLINE and a['wait_cap_seconds']==WAIT_CAP,'recovery authority')
    require(a['prior_review_id']==7585632193 and hashlib.sha256(base.comment(a['prior_review_id']).encode()).hexdigest()==a['prior_review_body_sha256'],'prior driver review binding')
    require(a['resource_policy']=='ACCEPT_SCOPED_BOUNDED_ACTUAL_PROGRESS_WITH_HOLD','no approved resource policy')
    require(base.branch(base.BRANCH)==a['head'] and base.api('git/commits/'+a['head'])['tree']['sha']==a['tree'],'candidate drift')
    require(base.branch('task/r38-r2-l01')==base.TASK and base.branch('research/r38-r2-design')==base.INTEGRATION,'task drift')
    review=base.comment(a['review_id']);design=base.comment(DESIGN_REVIEW)
    require(hashlib.sha256(design.encode()).hexdigest()==a['design_review_body_sha256'] and 'STATELESS_FULL_PREFIX_CONTINUATION_DESIGN=ACCEPT_SCOPED' in design,'design review drift')
    require(hashlib.sha256(review.encode()).hexdigest()==a['review_body_sha256'] and REVIEW_LABEL in review and 'VERDICT=ACCEPT_SCOPED' in review and 'EXACT_HEAD='+a['head'] in review and 'EXACT_TREE='+a['tree'] in review and 'RESOURCE_POLICY=ACCEPT_SCOPED_BOUNDED_ACTUAL_PROGRESS_WITH_HOLD' in review,'independent driver/resource gate')
    require(set(a['files'])==set(FILES) and a['head']==V2_HEAD and a['tree']==V2_TREE,'v2 exact file closure')
    for f,h in a['files'].items():require(file_hash(V2_CODE/f)==h,'v2 code pin '+f)
    issue=base.api('issues/97');require(issue['state']=='open' and 'state:implementing' in [x['name'] for x in issue['labels']],'task state')
    historical();return a

def retry_get(path, *, run=subprocess.run, sleep=time.sleep, clock=time.time):
    """Only bounded idempotent GET transport retries; no POST or semantic retries."""
    for attempt in range(3):
        require(clock()+30<ORIGINAL_DEADLINE,'absolute deadline before GET')
        try:
            result=run(['/usr/local/bin/gh','api','--hostname','github.com','--method','GET','repos/'+base.REPO+'/'+path],
                       stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30,check=False)
        except subprocess.TimeoutExpired:
            if attempt==2:raise
        else:
            if result.returncode==0:
                return json.loads(result.stdout)
            error=result.stderr.decode(errors='replace').lower()
            transient=any(x in error for x in ('unexpected eof','connection reset by peer','i/o timeout','tls handshake timeout','temporary failure in name resolution','connection refused','network is unreachable','http 502','http 503','http 504'))
            if not transient or attempt==2:
                raise subprocess.CalledProcessError(result.returncode,result.args,output=result.stdout,stderr=result.stderr)
        delay=(2,5)[attempt]
        require(clock()+delay+30<ORIGINAL_DEADLINE,'absolute deadline before GET backoff')
        sleep(delay)
    raise AssertionError('unreachable')

def admit(cid):
    # Prior exact reviewed authority remains live and independently checked.
    old=admit_v2(V2_ADMISSION)
    body=base.comment(cid);require(body.startswith(V3_LABEL),'v3 exact admission required')
    a=json.loads(body[len(V3_LABEL):])
    require(a['schema']=='r38-r2-l01-grouped-recovery/v3' and a['prior_admission']==V2_ADMISSION and a['prior_terminal_sha256']==V2_RECOVERY_TERMINAL and a['prior_closure_sha256']==V2_CLOSURE,'v3 inherited authority')
    require(a['completed']==19 and a['reserved_leases']==20 and a['reserved_requests']==20 and a['next_logical']==20 and a['next_physical']==21 and a['inherited_wall_seconds']==INHERITED_WALL,'v3 exact continuation boundary')
    require(a['unit']==V3_UNIT and a['original_deadline_epoch']==ORIGINAL_DEADLINE and a['wait_cap_seconds']==WAIT_CAP and a['wall_seconds']==WALL_CAP and a['lease_count']==LEASE_CAP and a['request_count']==192 and a['max_outer_request_reservations']==193 and a['decision_cap']==640 and a['segment_quantum']==16 and a['lease_minutes']==180 and a['gpu_mib']==15000,'v3 unchanged budget')
    require(all(a[k]==old[k] for k in ('training_seal','resource_plan_sha256','runtime_sha256','lease_sha256','metric_sha256','metric_metadata_sha256','math_flags','resource_policy')),'v3 scientific/host pins')
    require(base.branch(V3_BRANCH)==a['head'] and base.api('git/commits/'+a['head'])['tree']['sha']==a['tree'],'v3 candidate drift')
    review=base.comment(a['review_id'])
    require(hashlib.sha256(review.encode()).hexdigest()==a['review_body_sha256'] and V3_REVIEW in review and 'ROLE=INDEPENDENT_NON_IMPLEMENTER' in review and 'VERDICT=ACCEPT_SCOPED' in review and 'EXACT_HEAD='+a['head'] in review and 'EXACT_TREE='+a['tree'] in review,'v3 independent gate')
    expected=set(FILES)-{'grouped_recovery.py'}|{'grouped_recovery_v3.py'}
    require(set(a['files'])==expected and Path(__file__).resolve()==CODE/'grouped_recovery_v3.py','v3 exact file closure')
    for f,h in a['files'].items():
        require(file_hash(CODE/f)==h,'v3 code pin '+f)
        if f!='grouped_recovery_v3.py':require(h==old['files'][f],'v3 unchanged dependency '+f)
    return a

def metric_call(hyp=None,ref=None):
    require(file_hash(CODE/'metric-identity.json')==METRIC_META_SHA,'metric metadata bytes')
    expected=read(CODE/'metric-identity.json')
    require(expected['metric_sha256']==METRIC_PIN and sha(expected['identity'])==METRIC_PIN,'metric metadata identity')
    cmd=[str(METRIC_EXE),'-I','-B','-X','pycache_prefix='+str(METRIC_CACHE),str(CODE/'metric_identity.py')]
    if hyp is None and ref is None:
        x=json.loads(subprocess.check_output(cmd+['fingerprint'],timeout=240))
        require(x==expected,'effective metric closure drift')
        return x['identity']['versions']
    require(isinstance(hyp,str) and isinstance(ref,str),'metric input')
    # The scoring process itself checks its actual closure before computing
    # the same sentence_chrf(word_order=2) as the original evaluator.
    x=json.loads(subprocess.check_output(cmd+['score'],input=json.dumps(dict(metric_sha256=METRIC_PIN,hyp=hyp,ref=ref),ensure_ascii=False).encode(),timeout=240))
    require(set(x)=={'metric_sha256','chrf2pp'} and x['metric_sha256']==METRIC_PIN and math.isfinite(x['chrf2pp']) and 0<=x['chrf2pp']<=100,'scoring receipt drift')
    return dict(chrf2pp=x['chrf2pp'])

def prepare():
    # CPU child or actual leased worker only. Use pinned original source.
    base.CODE=CODE
    require(base.runtime_pin()==base.RUNTIME_PIN,'runtime drift')
    original,p,c,_=base.prepare()
    # Original prepare's metric version check now uses the pinned isolated
    # scorer, not the original unpinned subprocess. Original source bytes,
    # tokenization, reference data and scoring formula are unchanged.
    original.prepare.__globals__['metric_call']=metric_call
    p2,c2,fit,ev,tok,spec,report=original.prepare(STAGE,include_eval=True)
    require(p==p2 and c==c2 and spec['n_predict']==640 and not original.torch.cuda.is_initialized(),'original source bindings')
    from direct_feasibility import screen
    seal=read(STAGE.parent/'r38-r2-l01-final-evidence-v1/training-evidence.json')
    pins=base.verify(STAGE,p,base.PLAN,base.releases(),original.contiguous_receipts,seal,base.SEAL)
    actual=screen(p,ev,pins,base.RUNTIME_PIN)
    require(actual['rows']==read(CODE/'all-request-feasibility.json')['rows'],'all-request metadata drift')
    return original,p,c,ev,tok,spec,report,pins
def host_check():
    # These are hard admission minima, not certified worst-case host bounds.
    import shutil
    free=shutil.disk_usage(STAGE).free
    info={l.split(':')[0]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith(('MemAvailable:','MemTotal:'))}
    require(free>=20*2**30 and info['MemAvailable']>=24*2**30,'host resource minimum')
    return dict(free_bytes=free,**info)
def preflight():
    historical();p=config()
    original,plan,c,ev,tok,spec,report,pins=prepare()
    return dict(status='CPU_PREFLIGHT_ONLY',resource_plan_sha256=PLAN_SHA,training_seal=base.SEAL,runtime_sha256=base.RUNTIME_PIN,requests=len(p['rows']),final_checkpoint_pins=pins,tokenizer=report['versions'],metric=report['metric_versions'],metric_sha256=METRIC_PIN,cuda_initialized=original.torch.cuda.is_initialized(),host=host_check())
def identity(row):
    return {k:v for k,v in row.items() if k!='lease_groups'}|dict(plan_sha256=base.PLAN,training_seal=base.SEAL,resource_plan_sha256=PLAN_SHA,role_sha256='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0',decoder='original greedy EOS120025 cap640',metric_sha256=METRIC_PIN,routed_expert_visits_per_token=408 if row['arm'].startswith('L15_18') else 384 if row['arm'] in ('L3_LOOP','L3_PAR') else 376)
def segment_dir(row):
    return Segments((OLD_OUT if row['index']<=11 else V2_OUT if row['index']<=19 else OUT)/f"{row['index']:03}"/'segments',identity(row),limit=640,eos=EOS)
def deadline(lease):
    raw=(base.ROOT.parent/'v100-shared-lease/lease.json').read_text()
    try:r=json.loads(raw)
    except json.JSONDecodeError:r=json.loads(raw.replace('"mt_units":'+chr(34)*4,'"mt_units":'+chr(34)*2))
    require(r['unit']==lease and r['max_minutes']==180,'lease deadline identity')
    return datetime.datetime.fromisoformat(r['deadline_utc'].replace('Z','+00:00')).timestamp()
def worker(cid,slot):
    a=admit(cid);p=config();d=CTRL/f'{slot:03}';att=read(d/'attempt.json')
    require(21<=slot<=LEASE_CAP and 20<=att['index']<=192 and att['outer_deadline_epoch']==ORIGINAL_DEADLINE,'successor slot/request/deadline')
    row=p['rows'][att['index']-1];g=row['lease_groups'][att['group_index']]
    require(att['slot']==slot and att['admission']==cid and att['batch']==f'r38-r2-l01-formal-recovery-v3-{slot:03}' and att['identity_sha256']==sha(identity(row)) and att['group']==g,'reserved group identity')
    original,plan,c,ev,tok,spec,report,pins=prepare();q=ev[row['group']]
    lease=original.validate_lease(att['batch']);end=min(deadline(lease),att['outer_deadline_epoch'])
    def remaining():return end-time.time()
    seg=segment_dir(row);prior=read(d/'prior.json');verify(seg,prior,trusted_manifest_sha256=att['prior_manifest_sha256'])
    require(remaining()>g['scenario_seconds']+900,'insufficient time before load')
    write(d/'worker-attempt.json',dict(attempt_sha256=sha(att),lease=lease))
    start=time.monotonic();torch=original.torch
    torch.cuda.init();torch.cuda.reset_peak_memory_stats();original.mem()
    arm=next(x for x in plan['arms'] if x['id']==row['arm'])
    m,decode,path=original.model_load(c);adapter=None
    if arm['updates']:
        ck=STAGE/'runs'/arm['id']/'22.pt'
        require(original.hash_file(ck)==row['checkpoint_sha256'],'checkpoint drift')
        state=torch.load(ck,map_location='cpu',weights_only=True)
        require(state['arm']==arm['id'] and state['update']==22 and state['plan_sha256']==base.PLAN,'adapter state')
        adapter=original.WindowAdapter().cuda().eval();adapter.load_state_dict(state['adapter'])
    frozen={n:(v,v._version) for n,v in m.named_buffers()}
    weights={n:(v,v._version) for n,v in adapter.named_parameters()} if adapter else {}
    flags=dict(tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,deterministic=torch.are_deterministic_algorithms_enabled(),dtype=str(torch.get_default_dtype()))
    require(flags==a['math_flags'],'math flags drift')
    def greedy(ids,n,eos):
        r=original.greedy(m,decode,adapter,arm,ids,n,eos)
        require(all(v._version==ver for v,ver in list(frozen.values())+list(weights.values())),'mutable model state')
        return r
    result=run_group(seg,q['ids'],g,greedy,original.mem,remaining,score=lambda hyp:metric_call(hyp,q['reference'])['chrf2pp'],decode=lambda ids:tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False))
    require(original.hash_file(path)==plan['base_sha256'],'base drift')
    terminal=result['terminal'];th=None
    if terminal is not None:
        terminal['metric_sha256']=METRIC_PIN;f=seg.root.parent/'terminal.json';write(f,terminal);th=file_hash(f)
    mem=original.mem();elapsed=time.monotonic()-start;check_resource(mem,elapsed,g['scenario_seconds'])
    write(d/'worker.json',dict(attempt_sha256=sha(att),lease=lease,batch=att['batch'],manifest=result['manifest'],segments=result['segments'],terminal_sha256=th,memory=mem,load_inclusive_seconds=elapsed,math_flags=flags,metric_sha256=METRIC_PIN))
def external_seal(cid,slot,seal,prior_external):
    # Append only metadata to GitHub, never predictions or private tokens.
    b='OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_FORMAL_GROUP_RELEASE\n'+json.dumps(dict(admission=cid,slot=slot,previous_external=prior_external,seal_sha256=sha(seal),seal=seal),sort_keys=True,separators=(',',':'))
    raw=subprocess.check_output(['/usr/local/bin/gh','api','--hostname','github.com','--method','POST','repos/'+base.REPO+'/issues/97/comments','-f','body='+b],timeout=45)
    x=json.loads(raw);require(base.comment(x['id'])==b,'external seal readback')
    return dict(comment=x['id'],body_sha256=hashlib.sha256(b.encode()).hexdigest(),seal_sha256=sha(seal))
def terminal_check(seg,pin):
    f=seg.root.parent/'terminal.json';t=read(f);state=seg.state()
    require(file_hash(f)==pin and t['prediction_tokens']==state['tokens'] and t['stop']==state['stop'] and t['forward_routed_expert_calls']==state['calls'] and hashlib.sha256(t['prediction'].encode()).hexdigest()==t['prediction_sha256'] and math.isfinite(t['chrf2pp']) and 0<=t['chrf2pp']<=100 and t['semantic_guards']=='PENDING_INDEPENDENT_REFERENCE_REVIEW' and t['metric_sha256']==METRIC_PIN,'terminal drift')
def inherited(p,verify_external=True):
    """Verify every historical byte against externally frozen evidence.
    No writes to the old request or controller roots."""
    require(file_hash(CODE/'actual-formal-partial-v1.json')==OLD_EVIDENCE,'historical evidence drift')
    e=read(CODE/'actual-formal-partial-v1.json');t=e['terminal']
    require(t['status']=='HOLD_NO_REPLAY' and t['completed']==11 and t['reserved_leases']==t['reserved_requests']==12 and t['sealed_segments']==13 and t['sealed_decisions']==163,'historical counters')
    require(e['failed_request']['index']==12 and e['failed_request']['model_loads']==0 and e['failed_request']['segment_attempts']==0,'refusal scientific scope')
    require(len(e['file_hashes'])==143,'historical file closure')
    actual={}
    for root,prefix in ((OLD_CTRL,'controller'),(OLD_OUT,'request')):
        for f in root.rglob('*'):
            if f.is_file():actual[prefix+'/'+str(f.relative_to(root))]=file_hash(f)
    require(actual==e['file_hashes'],'historical file drift or unexpected files')
    require(read(OLD_CTRL/'terminal.json')==t and read(OLD_CTRL/'dispatch.json')['outer_deadline_epoch']==ORIGINAL_DEADLINE,'historical terminal/deadline')
    rr=base.releases();seals=[];old=None
    for i in range(1,12):
        row=p['rows'][i-1];d=OLD_CTRL/f'{i:03}';seg=segment_dir(row)
        att=read(d/'attempt.json');w=read(d/'worker.json');prior=read(d/'prior.json');z=read(d/'seal.json');ext=read(d/'external.json')
        require(att['index']==att['slot']==i and att['admission']==OLD_ADMISSION and att['identity_sha256']==sha(identity(row)),'old identity')
        got=reconcile(seg,row['lease_groups'][0],att,w,rr,prior,att['prior_manifest_sha256'])
        got.update(index=i,group_index=0,metric_sha256=METRIC_PIN,attempt_sha256=file_hash(d/'attempt.json'),worker_sha256=file_hash(d/'worker.json'),worker_attempt_sha256=file_hash(d/'worker-attempt.json'))
        require(got==z and w['metric_sha256']==METRIC_PIN and z['lease'] not in {s['lease'] for s in seals},'old seal')
        if verify_external:
            body=base.comment(ext['comment'])
            require(hashlib.sha256(body.encode()).hexdigest()==ext['body_sha256'] and json.loads(body.split('\n',1)[1])==dict(admission=OLD_ADMISSION,slot=i,previous_external=old,seal_sha256=sha(z),seal=z),'old external chain')
        terminal_check(seg,z['terminal_sha256']);seals.append(z);old=ext
    require(sha(seals)==t['seal_chain_sha256'] and old==t['external'],'old chain terminal')
    failed=read(OLD_CTRL/'012/attempt.json')
    require(failed['index']==failed['slot']==12 and failed['admission']==OLD_ADMISSION and failed['identity_sha256']==sha(identity(p['rows'][11])),'refused request identity')
    require('CPU_BUSY load1=16.93>=6.0' in (OLD_CTRL/'012/stderr').read_text() and not any(r.get('batch')==failed['batch'] for r in rr),'old refusal')
    return seals,old

def inherited_all(p):
    """Reconcile old eleven and recovery-v2 eight, without writing either root."""
    seals,ext=inherited(p)
    actual={}
    for root,prefix in ((V2_CTRL,'controller'),(V2_OUT,'request')):
        for f in root.rglob('*'):
            if f.is_file():actual[prefix+'/'+str(f.relative_to(root))]=file_hash(f)
    require(len(actual)==98 and sha(actual)==V2_CLOSURE and actual['controller/terminal.json']==V2_RECOVERY_TERMINAL,'v2 historical closure')
    t=read(V2_CTRL/'terminal.json')
    require(t['status']=='HOLD_NO_REPLAY' and t['error_type']=='CalledProcessError' and t['completed']==19 and t['reserved_leases']==t['reserved_requests']==20 and t['sealed_segments']==t['attempted_segment_records']==21 and t['sealed_decisions']==288,'v2 terminal counters')
    require(not (V2_OUT/'020').exists() and not (V2_CTRL/'021').exists(),'v2 unexpected pending execution')
    require(read(V2_CTRL/'dispatch.json')['outer_deadline_epoch']==ORIGINAL_DEADLINE,'v2 deadline')
    rr=base.releases()
    for i in range(12,20):
        slot=i+1;row=p['rows'][i-1];d=V2_CTRL/f'{slot:03}';seg=segment_dir(row)
        att=read(d/'attempt.json');w=read(d/'worker.json');prior=read(d/'prior.json');z=read(d/'seal.json');e=read(d/'external.json')
        require(att['slot']==slot and att['index']==i and att['admission']==V2_ADMISSION and att['group_index']==0 and att['identity_sha256']==sha(identity(row)),'v2 identity')
        require(read(d/'worker-attempt.json')==dict(attempt_sha256=sha(att),lease=w['lease']),'v2 worker binding')
        got=reconcile(seg,row['lease_groups'][0],att,w,rr,prior,att['prior_manifest_sha256'])
        got.update(index=i,group_index=0,metric_sha256=METRIC_PIN,attempt_sha256=file_hash(d/'attempt.json'),worker_sha256=file_hash(d/'worker.json'),worker_attempt_sha256=file_hash(d/'worker-attempt.json'))
        require(got==z and z['metric_sha256']==w['metric_sha256']==METRIC_PIN and z['lease'] not in {x['lease'] for x in seals},'v2 seal')
        body=base.comment(e['comment'])
        require(hashlib.sha256(body.encode()).hexdigest()==e['body_sha256'] and e['seal_sha256']==sha(z) and json.loads(body.split('\n',1)[1])==dict(admission=V2_ADMISSION,slot=slot,previous_external=ext,seal_sha256=sha(z),seal=z),'v2 external chain')
        terminal_check(seg,z['terminal_sha256']);seals.append(z);ext=e
    require(len(seals)==19 and sum(x['segments'] for x in seals)==21 and sum(x['actual_decisions'] for x in seals)==288 and sha(seals)==t['seal_chain_sha256'] and ext==t['external'] and ext['comment']==7590485331,'v2 combined terminal')
    return seals,ext

def cpu_load():
    # Read actual load used by unchanged guard; no bypass flag.
    return float(Path('/proc/loadavg').read_text().split()[0])

def wait_admissible(elapsed,used,index,segments,decisions,completed,outer,*,clock=time.monotonic,sleep=time.sleep,wait_deadline=None):
    begin=clock();stop=begin+WAIT_CAP if wait_deadline is None else wait_deadline
    while True:
        budget(elapsed(),used,index,segments,decisions,completed=completed)
        require(clock()<=stop,'bounded pre-reservation wait exhausted')
        require(time.time()+11100<=outer,'absolute original deadline')
        try:
            base.guard_idle();host_check()
            require(cpu_load()<6.0,'CPU busy before reservation')
        except ValueError:
            require(clock()+POLL<=stop,'bounded pre-reservation wait exhausted')
            sleep(POLL);continue
        return clock()-begin

def final_reconcile(p,all_seals,cid,external):
    require(12<=len(all_seals)<=LEASE_CAP-1,'final lease accounting')
    inherited_seals,inherited_ext=inherited_all(p)
    require(all_seals[:19]==inherited_seals,'inherited seal list')
    old=None;last={};units=set();rr=base.releases()
    for ordinal,z in enumerate(all_seals,1):
        slot=ordinal if ordinal<=11 else ordinal+1
        root=OLD_CTRL if ordinal<=11 else V2_CTRL if ordinal<=19 else CTRL;authority=OLD_ADMISSION if ordinal<=11 else V2_ADMISSION if ordinal<=19 else cid
        d=root/f'{slot:03}';att=read(d/'attempt.json');ext=read(d/'external.json')
        require(att['slot']==slot and att['admission']==authority and att['index']==z['index'] and att['group_index']==z['group_index'],'final group identity')
        require(z['metric_sha256']==read(d/'worker.json')['metric_sha256']==METRIC_PIN,'final metric identity drift')
        require(read(d/'seal.json')==z and file_hash(d/'attempt.json')==z['attempt_sha256'] and file_hash(d/'worker.json')==z['worker_sha256'] and file_hash(d/'worker-attempt.json')==z['worker_attempt_sha256'],'final receipt bytes')
        body=base.comment(ext['comment']);require(hashlib.sha256(body.encode()).hexdigest()==ext['body_sha256'],'external seal byte drift')
        x=json.loads(body.split('\n',1)[1])
        require(x==dict(admission=authority,slot=slot,previous_external=old,seal_sha256=sha(z),seal=z) and ext['seal_sha256']==sha(z),'external chain mismatch')
        require(z['lease'] not in units,'final duplicate lease');units.add(z['lease'])
        release=[r for r in rr if r.get('unit')==z['lease']]
        require(len(release)==1 and sha(release[0])==z['release_sha256'] and release[0]['rc']==0 and release[0]['tree_terminated'] is True,'final actual release drift')
        seg=segment_dir(p['rows'][z['index']-1])
        require(all(file_hash(seg.root/k)==v for k,v in z['manifest']['files'].items()),'final private segment bytes drift')
        require(z['index'] in last or z['group_index']==0,'first group index')
        if z['index'] in last:
            prev=last[z['index']];require(prev['terminal_sha256'] is None and z['group_index']==prev['group_index']+1 and all(z['manifest']['files'].get(k)==v for k,v in prev['manifest']['files'].items()),'final prefix succession')
        last[z['index']]=z;old=ext
    require(old==external and set(last)==set(range(1,193)),'final complete chain')
    require({f.name for f in CTRL.iterdir() if f.is_dir()}=={f'{i:03}' for i in range(21,len(all_seals)+2)},'successor lease root accounting')
    for row in p['rows']:
        z=last[row['index']];seg=segment_dir(row)
        verify(seg,z['manifest'],trusted_manifest_sha256=z['manifest_sha256'])
        require(z['terminal_sha256'] is not None,'missing complete request');terminal_check(seg,z['terminal_sha256'])
    require({x.name for x in OUT.iterdir()}=={f'{i:03}' for i in range(20,193)},'unexpected request root')
    return dict(completed=192,leases=len(all_seals)+1,segments=sum(z['segments'] for z in all_seals),decisions=sum(z['actual_decisions'] for z in all_seals))
def controller(cid):
    base.cpu_boundary();start=time.monotonic();outer=ORIGINAL_DEADLINE;a=admit(cid);p=config()
    with (base.OPS/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        all_seals,ext=inherited_all(p)
        elapsed=lambda:INHERITED_WALL+time.monotonic()-start
        wait_admissible(elapsed,20,20,21,288,19,outer)
        base.snapshot()
        raw=subprocess.check_output([str(base.PYTHON),'-I','-B','-X','pycache_prefix='+str(STAGE/'kv-no-pyc-v1'),str(CODE/'grouped_recovery_v3.py'),'preflight'],timeout=240)
        pf=json.loads(raw);require(pf['requests']==192 and not pf['cuda_initialized'],'source CPU preflight');base.cpu_boundary();wait_admissible(elapsed,20,20,21,288,19,outer)
        require(pf['math_flags']==a['math_flags'] and pf['metric_sha256']==METRIC_PIN,'CPU preflight math/metric pins')
        OUT.mkdir(mode=0o700,exist_ok=False);CTRL.mkdir(mode=0o700,exist_ok=False);sync(OUT.parent);sync(CTRL.parent)
        write(CTRL/'dispatch.json',dict(admission=cid,preflight=pf,outer_deadline_epoch=outer,prior_evidence_sha256=OLD_EVIDENCE,inherited_completed=19,inherited_reserved_leases=20,inherited_elapsed_seconds=INHERITED_WALL,prior_v2_closure_sha256=V2_CLOSURE))
        slot,segments,decisions,completed=20,21,288,19
        try:
            for row in p['rows'][19:]:
                require(admit(cid)==a,'authority drift')
                wait_deadline=time.monotonic()+WAIT_CAP
                wait_admissible(elapsed,slot,row['index'],segments,decisions,completed,outer,wait_deadline=wait_deadline)
                budget(elapsed(),slot,row['index'],segments,decisions,completed=completed)
                progress(elapsed(),slot,completed)
                require(len(list(CTRL.glob('*/attempt.json')))==slot-20 and len(list(OUT.glob('*/segments/request.json')))==completed-19,'durable reservation accounting before request')
                seg=segment_dir(row);seg.root.parent.mkdir(mode=0o700,exist_ok=False);seg.create()
                prior=manifest(seg);pin=sha(prior)
                for gi,g in enumerate(row['lease_groups']):
                    if gi:wait_deadline=time.monotonic()+WAIT_CAP
                    budget(elapsed(),slot,row['index'],segments,decisions,completed=completed)
                    require(len(list(CTRL.glob('*/attempt.json')))==slot-20 and len(list(OUT.glob('*/segments/request.json')))==completed-18,'durable reservation accounting before lease')
                    require(admit(cid)==a,'authority drift');wait_admissible(elapsed,slot,row['index'],segments,decisions,completed,outer,wait_deadline=wait_deadline);base.snapshot()
                    if ext is not None:
                        require(hashlib.sha256(base.comment(ext['comment']).encode()).hexdigest()==ext['body_sha256'],'external chain drift')
                    verify(seg,prior,trusted_manifest_sha256=pin)
                    # Recheck after pre-dispatch overhead, before durable reservation.
                    wait_admissible(elapsed,slot,row['index'],segments,decisions,completed,outer,wait_deadline=wait_deadline)
                    observed_elapsed=elapsed();budget(observed_elapsed,slot,row['index'],segments,decisions,completed=completed)
                    # Projection only at new matched-group boundaries; the
                    # partially consumed current group is excluded from it.
                    resource_progress=dict(elapsed_seconds=observed_elapsed,used_leases=slot,completed_requests=completed,minimum_remaining_leases=192-completed)
                    if gi==0 and completed%6==0:resource_progress=progress(observed_elapsed,slot,completed)
                    slot+=1;d=CTRL/f'{slot:03}';d.mkdir(mode=0o700,exist_ok=False);sync(CTRL)
                    batch=f'r38-r2-l01-formal-recovery-v3-{slot:03}'
                    att=dict(slot=slot,admission=cid,batch=batch,index=row['index'],group_index=gi,group=g,prompt_tokens=row['prompt_tokens'],identity_sha256=sha(identity(row)),prior_manifest_sha256=pin,outer_deadline_epoch=outer,resource_progress=resource_progress)
                    write(d/'prior.json',prior);write(d/'attempt.json',att)
                    with (d/'stdout').open('xb') as o,(d/'stderr').open('xb') as e:
                        rc=subprocess.run([str(base.LEASE),'run','--holder',batch,'--project','mt-pruning-platform','--batch',batch,'--kind','gpu','--max-minutes','180','--hold-akg-lock','--',str(base.PYTHON),'-I','-B','-X','pycache_prefix='+str(STAGE/'kv-no-pyc-v1'),str(CODE/'grouped_recovery_v3.py'),'worker',str(cid),str(slot)],stdout=o,stderr=e).returncode
                    require(rc==0,'lease/worker failure no replay')
                    w=read(d/'worker.json');wa=read(d/'worker-attempt.json')
                    require(wa==dict(attempt_sha256=sha(att),lease=w['lease']) and w['math_flags']==a['math_flags'] and w['metric_sha256']==METRIC_PIN,'worker binding')
                    seal=reconcile(seg,g,att,w,base.releases(),prior,pin)
                    require(seal['lease'] not in {z['lease'] for z in all_seals},'lease reuse')
                    require((seg.root.parent/'terminal.json').exists()==(seal['terminal_sha256'] is not None),'terminal presence')
                    if seal['terminal_sha256'] is not None:
                        terminal_check(seg,seal['terminal_sha256'])
                    seal.update(index=row['index'],group_index=gi,metric_sha256=METRIC_PIN,attempt_sha256=file_hash(d/'attempt.json'),worker_sha256=file_hash(d/'worker.json'),worker_attempt_sha256=file_hash(d/'worker-attempt.json'))
                    write(d/'seal.json',seal);ext=external_seal(cid,slot,seal,ext);write(d/'external.json',ext)
                    all_seals.append(seal);segments+=seal['segments'];decisions+=seal['actual_decisions'];prior=seal['manifest'];pin=seal['manifest_sha256']
                    require(segments<=SEGMENT_CAP and decisions<=192*640 and elapsed()<=WALL_CAP and time.time()<=outer,'actual aggregate cap')
                    if seal['terminal_sha256'] is not None:completed+=1;break
                require(seg.state()['stop'] is not None,'request incomplete')
            require(completed==192,'all-panel completion')
            final=final_reconcile(p,all_seals,cid,ext)
            require(final==dict(completed=completed,leases=slot,segments=segments,decisions=decisions) and elapsed()<=WALL_CAP and time.time()<=outer,'final totals')
            write(CTRL/'terminal.json',dict(status='ALL_192_RELEASED_PENDING_INDEPENDENT_QUALITY_REVIEW',**final,external=ext,seal_chain_sha256=sha(all_seals)))
        except BaseException as exc:
            write(CTRL/'terminal.json',dict(status='HOLD_NO_REPLAY',error_type=type(exc).__name__,completed=completed,reserved_leases=slot,reserved_requests=20+len(list(OUT.glob('*/segments/request.json'))),attempted_segment_records=21+len(list(OUT.glob('*/segments/*.attempt.json'))),sealed_segments=segments,sealed_decisions=decisions,external=ext,seal_chain_sha256=sha(all_seals)))
            raise
def main():
    base.api=retry_get
    os.umask(0o077)
    require(sys.flags.isolated and sys.dont_write_bytecode and sys.flags.optimize==0 and sys.pycache_prefix==str(STAGE/'kv-no-pyc-v1') and not Path(sys.pycache_prefix).exists(),'isolated interpreter')
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('preflight','controller','worker'));p.add_argument('cid',type=int,nargs='?');p.add_argument('slot',type=int,nargs='?');a=p.parse_args()
    if a.mode=='preflight':
        require(Path(sys.executable)==base.PYTHON and a.cid is None and a.slot is None,'CPU preflight mode')
        x=preflight()
        import torch
        require(not torch.cuda.is_initialized(),'preflight CUDA')
        x['math_flags']=dict(tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,deterministic=torch.are_deterministic_algorithms_enabled(),dtype=str(torch.get_default_dtype()))
        print(json.dumps(x,sort_keys=True),flush=True);return
    require(a.cid is not None,'explicit admission')
    if a.mode=='worker':
        require(Path(sys.executable)==base.PYTHON and a.slot is not None,'worker interpreter/slot');worker(a.cid,a.slot)
    else:
        require(a.slot is None,'controller slot');controller(a.cid)
if __name__=='__main__':main()
