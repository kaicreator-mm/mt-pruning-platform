"""Bounded reference integration candidate, deliberately no runnable GPU CLI.
Only a future exact-admitted controller may call run_reference_segment.
"""
import hashlib,sys,time
from execution_receipt import execute
from training_evidence import verify as verify_training_evidence
from pathlib import Path
from segments import require
from request_registry import Registry
TRAINER=Path(__file__).resolve().parent.parent
PINS={'run_packed.py':'87712dd5abc4445d0c2a7d13f059436f7160d494f3526feaf7216ddb1a8e2077','prepare_inputs.py':'9ec5619ffef6016c844063453828432110c3b3275cdf2738dde50915437155d4','matched_loop.py':'4bad225ee64cd1810c9f733734413f6fa6e8274aaa9c58764cdc5188149f6660'}
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def final_checkpoint_pins(stage,plan,contiguous):
    result={}
    for arm in plan['arms']:
        if arm['updates']:
            require(arm['updates']==22,'training cap drift')
            rows=contiguous(stage/'runs'/arm['id'],arm)
            require(len(rows)==22,'all trained arms must complete')
            ck=digest(stage/'runs'/arm['id']/'22.pt')
            require(rows[-1]['checkpoint_sha256']==ck,'final checkpoint drift')
            result[arm['id']]=ck
    require(len(result)==5,'final checkpoint set')
    return result
def callbacks(original,m,decode,adapter,arm,tok,reference,metric):
    # The original greedy algorithm and decoding/scoring contract are unchanged.
    return (lambda ids,n,eos:original.greedy(m,decode,adapter,arm,ids,n,eos),
            lambda ids:tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False),
            lambda hyp:metric(hyp,reference)['chrf2pp'])
def run_reference_segment(*,stage,plan,contract,ev,tok,spec,row,prior,prior_pin,releases,expected_final_pins,training_seal,training_seal_pin,identity_pins,batch,original,metric,clock=time.monotonic):
    # This callable is not itself an admission authority. No CLI or deployable
    # service exists. Future admission must verify current exact controller
    # receipt, all code/runtime pins, trusted prior manifest and actual release
    # history independently before entering this boundary.
    require(stage.resolve()==(Path.home()/'.cache/mt-pruning/r38-r2-l01-matched-v1').resolve(),'noncanonical stage')
    for name,pin in PINS.items():
        require(digest(TRAINER/name)==pin,'reference code drift '+name)
    require(spec['n_predict']==640 and spec['temperature']==0 and spec['top_k']==1 and spec['repeat_penalty']==1,'reference decoder drift')
    require(verify_training_evidence(stage,plan,identity_pins['plan_sha256'],releases,original.contiguous_receipts,training_seal,training_seal_pin)==expected_final_pins,'all-arm final release pins drift')
    arm=next(a for a in plan['arms'] if a['id']==row['arm']);q=ev[row['group']]
    require(q['role']==row['role'] and q['direction']==row['direction'] and q['request_sha256']==row['request_sha256'],'request drift')
    expected_ck=expected_final_pins[arm['id']] if arm['updates'] else plan['base_sha256']
    require(identity_pins['checkpoint_sha256']==expected_ck and identity_pins['base_sha256']==plan['base_sha256'],'model identity drift')
    lease=original.validate_lease(batch)
    registry=Registry(stage/'eval',plan,identity_pins['plan_sha256'])
    # Pre-model admission: no model load on altered registry or wrong order.
    registry.preflight(prior,prior_pin,releases,row,q['ids'],identity_pins,lease,batch)
    # Canonical receipt is outside private request directory; outer controller
    # must provision and protect this parent and independently retain seals.
    from segments import sha
    from request_registry import identity
    ident=identity(row,q['ids'],identity_pins)
    segment_number=1
    if registry._dir(row['index']).exists():
        segment_number=registry._seg(registry._dir(row['index'])).state()['segments']+1
    receipt_parent=stage/'reference-execution-receipts'
    require(receipt_parent.is_dir(),'controller receipt root missing')
    receipt=receipt_parent/f"{row['index']:03}-{segment_number:03}"
    def work():
        torch=original.torch
        torch.cuda.init();torch.cuda.reset_peak_memory_stats()
        original.mem()
        m,decode,path=original.model_load(contract);original.mem()
        adapter=None
        if arm['updates']:
            adapter=original.WindowAdapter().cuda()
            ck=stage/'runs'/arm['id']/'22.pt'
            state=torch.load(ck,map_location='cpu',weights_only=True)
            require(digest(ck)==expected_ck and state['arm']==arm['id'] and state['update']==22 and state['plan_sha256']==identity_pins['plan_sha256'],'loaded checkpoint drift')
            adapter.load_state_dict(state['adapter'])
        original.mem()
        greedy,dec,score=callbacks(original,m,decode,adapter,arm,tok,q['reference'],metric)
        def bounded(ids,n,eos):
            original.mem()
            result=greedy(ids,n,eos)
            original.mem()
            return result
        result=registry.run_next(prior,prior_pin,releases,row,q['ids'],identity_pins,lease,batch,bounded,dec,score,clock)
        memory=original.mem()
        require(digest(path)==plan['base_sha256'],'base drift')
        return dict(provisional_registry=result,memory=memory,lease=lease,batch=batch,status='PENDING_ACTUAL_RELEASE_AND_CONTROLLER_SEAL')
    return execute(receipt,ident,lease,batch,prior_pin,work,clock=clock)
