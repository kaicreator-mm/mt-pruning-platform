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
CODE=STAGE/'reference-grouped-driver-v1'
OUT=STAGE/'reference-formal-grouped-v1'
CTRL=base.OPS/'reference-formal-grouped-v1'
PLAN_SHA='47cdfb66298cccc9324e8c6f5db1b56c706730da4e9ff4652faf86a3bcaa203c'
META_SHA='5b5df2a5bf47f28e44765969698f8b95b41b772819793884098f6fd4b9e9242b'
V2_TERMINAL='ce3308b7bf605fc662dc1b18ca0f2b458881825c59fbb5ab9f6bd06e20bfe67a'
DESIGN_REVIEW=7584640428
METRIC_PIN='730e75e91cf7bc3c2dfeb27fe8f93b3ab41ea980229b155310d898c9fe42f52f'
METRIC_META_SHA='9a4d5f4f76089c097914ac303c812bbea61e877bdd7fc474de920cd94311448b'
METRIC_EXE=base.ROOT/'r37-d04-matched-eval-v1/venv/bin/python'
METRIC_CACHE=base.ROOT/'metric-no-pyc-v1'
LABEL='OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_GROUPED_FORMAL_EXACT_ADMISSION\n'
REVIEW_LABEL='OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_GROUPED_FORMAL_DRIVER_AND_RESOURCE_POLICY_INDEPENDENT_ACCEPTANCE'
UNIT='mt-pruning-l01-formal-grouped-v1'
FILES=('grouped_driver.py','grouped_continuation.py','continuation_resource_plan.py','direct_feasibility.py','request_registry.py','segments.py','receipt_binding.py','training_evidence.py','parity_witness.py','parity_driver_v2.py','runtime-fingerprint/admission.py','runtime-fingerprint/runtime_identity.py','all-request-feasibility.json','continuation-resource-plan.json','metric_identity.py','metric-identity.json')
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
def admit(cid):
    body=base.comment(cid);require(body.startswith(LABEL),'exact admission required')
    a=json.loads(body[len(LABEL):])
    require(a['schema']=='r38-r2-l01-grouped-formal/v1' and a['design_review_id']==DESIGN_REVIEW and a['training_seal']==base.SEAL and a['resource_plan_sha256']==PLAN_SHA and a['runtime_sha256']==base.RUNTIME_PIN and a['lease_sha256']==base.LEASE_PIN and a['metric_sha256']==METRIC_PIN and a['metric_metadata_sha256']==METRIC_META_SHA,'scope pins')
    require(a['unit']==UNIT and a['wall_seconds']==WALL_CAP and a['lease_count']==LEASE_CAP and a['request_count']==192 and a['decision_cap']==640 and a['segment_quantum']==16 and a['lease_minutes']==180 and a['gpu_mib']==15000,'approved budget')
    require(a['resource_policy']=='ACCEPT_SCOPED_BOUNDED_ACTUAL_PROGRESS_WITH_HOLD','no approved resource policy')
    require(base.branch(base.BRANCH)==a['head'] and base.api('git/commits/'+a['head'])['tree']['sha']==a['tree'],'candidate drift')
    require(base.branch('task/r38-r2-l01')==base.TASK and base.branch('research/r38-r2-design')==base.INTEGRATION,'task drift')
    review=base.comment(a['review_id']);design=base.comment(DESIGN_REVIEW)
    require(hashlib.sha256(design.encode()).hexdigest()==a['design_review_body_sha256'] and 'STATELESS_FULL_PREFIX_CONTINUATION_DESIGN=ACCEPT_SCOPED' in design,'design review drift')
    require(hashlib.sha256(review.encode()).hexdigest()==a['review_body_sha256'] and REVIEW_LABEL in review and 'VERDICT=ACCEPT_SCOPED' in review and 'EXACT_HEAD='+a['head'] in review and 'EXACT_TREE='+a['tree'] in review and 'RESOURCE_POLICY=ACCEPT_SCOPED_BOUNDED_ACTUAL_PROGRESS_WITH_HOLD' in review,'independent driver/resource gate')
    require(set(a['files'])==set(FILES) and Path(__file__).resolve()==CODE/'grouped_driver.py','exact file closure')
    for f,h in a['files'].items():require(file_hash(CODE/f)==h,'code pin '+f)
    issue=base.api('issues/97');require(issue['state']=='open' and 'state:implementing' in [x['name'] for x in issue['labels']],'task state')
    historical();return a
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
    return Segments(OUT/f"{row['index']:03}"/'segments',identity(row),limit=640,eos=EOS)
def deadline(lease):
    raw=(base.ROOT.parent/'v100-shared-lease/lease.json').read_text()
    try:r=json.loads(raw)
    except json.JSONDecodeError:r=json.loads(raw.replace('"mt_units":'+chr(34)*4,'"mt_units":'+chr(34)*2))
    require(r['unit']==lease and r['max_minutes']==180,'lease deadline identity')
    return datetime.datetime.fromisoformat(r['deadline_utc'].replace('Z','+00:00')).timestamp()
def worker(cid,slot):
    a=admit(cid);p=config();d=CTRL/f'{slot:03}';att=read(d/'attempt.json')
    row=p['rows'][att['index']-1];g=row['lease_groups'][att['group_index']]
    require(att['slot']==slot and att['admission']==cid and att['batch']==f'r38-r2-l01-formal-grouped-v1-{slot:03}' and att['identity_sha256']==sha(identity(row)) and att['group']==g,'reserved group identity')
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
def final_reconcile(p,all_seals,cid,external):
    require(1<=len(all_seals)<=LEASE_CAP,'final lease accounting')
    old=None;last={};units=set();rr=base.releases()
    for slot,z in enumerate(all_seals,1):
        d=CTRL/f'{slot:03}';att=read(d/'attempt.json');ext=read(d/'external.json')
        require(att['slot']==slot and att['admission']==cid and att['index']==z['index'] and att['group_index']==z['group_index'],'final group identity')
        require(z['metric_sha256']==read(d/'worker.json')['metric_sha256']==METRIC_PIN,'final metric identity drift')
        require(read(d/'seal.json')==z and file_hash(d/'attempt.json')==z['attempt_sha256'] and file_hash(d/'worker.json')==z['worker_sha256'] and file_hash(d/'worker-attempt.json')==z['worker_attempt_sha256'],'final receipt bytes')
        body=base.comment(ext['comment']);require(hashlib.sha256(body.encode()).hexdigest()==ext['body_sha256'],'external seal byte drift')
        x=json.loads(body.split('\n',1)[1])
        require(x==dict(admission=cid,slot=slot,previous_external=old,seal_sha256=sha(z),seal=z) and ext['seal_sha256']==sha(z),'external chain mismatch')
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
    for row in p['rows']:
        z=last[row['index']];seg=segment_dir(row)
        verify(seg,z['manifest'],trusted_manifest_sha256=z['manifest_sha256'])
        require(z['terminal_sha256'] is not None,'missing complete request');terminal_check(seg,z['terminal_sha256'])
    require({x.name for x in OUT.iterdir()}=={f'{i:03}' for i in range(1,193)},'unexpected request root')
    return dict(completed=192,leases=len(all_seals),segments=sum(z['segments'] for z in all_seals),decisions=sum(z['actual_decisions'] for z in all_seals))
def controller(cid):
    base.cpu_boundary();start=time.monotonic();outer=time.time()+WALL_CAP;a=admit(cid);p=config()
    with (base.OPS/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);base.snapshot();base.guard_idle()
        raw=subprocess.check_output([str(base.PYTHON),'-I','-B','-X','pycache_prefix='+str(STAGE/'kv-no-pyc-v1'),str(CODE/'grouped_driver.py'),'preflight'],timeout=240)
        pf=json.loads(raw);require(pf['requests']==192 and not pf['cuda_initialized'],'source CPU preflight');base.cpu_boundary();base.guard_idle()
        require(pf['math_flags']==a['math_flags'] and pf['metric_sha256']==METRIC_PIN,'CPU preflight math/metric pins')
        OUT.mkdir(mode=0o700,exist_ok=False);CTRL.mkdir(mode=0o700,exist_ok=False);sync(OUT.parent);sync(CTRL.parent)
        write(CTRL/'dispatch.json',dict(admission=cid,preflight=pf,outer_deadline_epoch=outer))
        slot=segments=decisions=completed=0;ext=None;all_seals=[]
        try:
            for row in p['rows']:
                base.guard_idle();host_check();require(admit(cid)==a,'authority drift')
                budget(time.monotonic()-start,slot,row['index'],segments,decisions,completed=completed)
                progress(time.monotonic()-start,slot,completed)
                require(len(list(CTRL.glob('*/attempt.json')))==slot and len(list(OUT.glob('*/segments/request.json')))==completed,'durable reservation accounting before request')
                seg=segment_dir(row);seg.root.parent.mkdir(mode=0o700,exist_ok=False);seg.create()
                prior=manifest(seg);pin=sha(prior)
                for gi,g in enumerate(row['lease_groups']):
                    budget(time.monotonic()-start,slot,row['index'],segments,decisions,completed=completed)
                    require(len(list(CTRL.glob('*/attempt.json')))==slot and len(list(OUT.glob('*/segments/request.json')))==completed+1,'durable reservation accounting before lease')
                    require(admit(cid)==a,'authority drift');base.snapshot();base.guard_idle();host_check()
                    if ext is not None:
                        require(hashlib.sha256(base.comment(ext['comment']).encode()).hexdigest()==ext['body_sha256'],'external chain drift')
                    verify(seg,prior,trusted_manifest_sha256=pin)
                    # Recheck after pre-dispatch overhead, before durable reservation.
                    elapsed=time.monotonic()-start;budget(elapsed,slot,row['index'],segments,decisions,completed=completed)
                    # Projection only at new matched-group boundaries; the
                    # partially consumed current group is excluded from it.
                    resource_progress=dict(elapsed_seconds=elapsed,used_leases=slot,completed_requests=completed,minimum_remaining_leases=192-completed)
                    if gi==0 and completed%6==0:resource_progress=progress(elapsed,slot,completed)
                    slot+=1;d=CTRL/f'{slot:03}';d.mkdir(mode=0o700,exist_ok=False);sync(CTRL)
                    batch=f'r38-r2-l01-formal-grouped-v1-{slot:03}'
                    att=dict(slot=slot,admission=cid,batch=batch,index=row['index'],group_index=gi,group=g,prompt_tokens=row['prompt_tokens'],identity_sha256=sha(identity(row)),prior_manifest_sha256=pin,outer_deadline_epoch=outer,resource_progress=resource_progress)
                    write(d/'prior.json',prior);write(d/'attempt.json',att)
                    with (d/'stdout').open('xb') as o,(d/'stderr').open('xb') as e:
                        rc=subprocess.run([str(base.LEASE),'run','--holder',batch,'--project','mt-pruning-platform','--batch',batch,'--kind','gpu','--max-minutes','180','--hold-akg-lock','--',str(base.PYTHON),'-I','-B','-X','pycache_prefix='+str(STAGE/'kv-no-pyc-v1'),str(CODE/'grouped_driver.py'),'worker',str(cid),str(slot)],stdout=o,stderr=e).returncode
                    require(rc==0,'lease/worker failure no replay')
                    w=read(d/'worker.json');wa=read(d/'worker-attempt.json')
                    require(wa==dict(attempt_sha256=sha(att),lease=w['lease']) and w['math_flags']==a['math_flags'] and w['metric_sha256']==METRIC_PIN,'worker binding')
                    seal=reconcile(seg,g,att,w,base.releases(),prior,pin)
                    require(seal['lease'] not in {z['lease'] for z in all_seals},'lease reuse')
                    require((seg.root.parent/'terminal.json').exists()==(seal['terminal_sha256'] is not None),'terminal presence')
                    if seal['terminal_sha256'] is not None:
                        terminal_check(seg,seal['terminal_sha256'])
                    seal.update(index=row['index'],group_index=gi,metric_sha256=METRIC_PIN,attempt_sha256=file_hash(d/'attempt.json'),worker_sha256=file_hash(d/'worker.json'),worker_attempt_sha256=file_hash(d/'worker-attempt.json'))
                    base.snapshot();base.guard_idle()
                    write(d/'seal.json',seal);ext=external_seal(cid,slot,seal,ext);write(d/'external.json',ext)
                    all_seals.append(seal);segments+=seal['segments'];decisions+=seal['actual_decisions'];prior=seal['manifest'];pin=seal['manifest_sha256']
                    require(segments<=SEGMENT_CAP and decisions<=192*640 and time.monotonic()-start<=WALL_CAP,'actual aggregate cap')
                    if seal['terminal_sha256'] is not None:completed+=1;break
                require(seg.state()['stop'] is not None,'request incomplete')
            require(completed==192,'all-panel completion')
            final=final_reconcile(p,all_seals,cid,ext)
            require(final==dict(completed=completed,leases=slot,segments=segments,decisions=decisions) and time.monotonic()-start<=WALL_CAP,'final totals')
            base.guard_idle()
            write(CTRL/'terminal.json',dict(status='ALL_192_RELEASED_PENDING_INDEPENDENT_QUALITY_REVIEW',**final,external=ext,seal_chain_sha256=sha(all_seals)))
        except BaseException as exc:
            write(CTRL/'terminal.json',dict(status='HOLD_NO_REPLAY',error_type=type(exc).__name__,completed=completed,reserved_leases=slot,reserved_requests=len(list(OUT.glob('*/segments/request.json'))),attempted_segment_records=len(list(OUT.glob('*/segments/*.attempt.json'))),sealed_segments=segments,sealed_decisions=decisions,external=ext,seal_chain_sha256=sha(all_seals)))
            raise
def main():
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
