"""Read-only final training evidence binding for the reference evaluator.
No execution authority. A controller must capture the initial seal from
actual successful source readback, retain it externally and supply its pin.
"""
from segments import require,read,sha
from receipt_binding import file_hash
from collections import Counter
ARMS={'L3_LOOP','L3_PAR','L15_18_LOOP','L15_18_PAR','L3_RESIDUAL'}

def collect(stage,plan,plan_pin,releases,contiguous):
    require(file_hash(stage/'bounded-plan.json')==plan_pin and read(stage/'bounded-plan.json')==plan,'plan drift')
    require(plan['total_optimizer_steps']==110,'training cap')
    trained={a['id']:a for a in plan['arms'] if a['updates']}
    require(set(trained)==ARMS and all(a['updates']==22 for a in trained.values()),'arm cap')
    entries={};lease_uses={}
    for arm,a in sorted(trained.items()):
        d=stage/'runs'/arm
        rows=contiguous(d,a)
        require(len(rows)==22,'final training incomplete')
        files={}
        for i,r in enumerate(rows,1):
            ap=d/f'{i:02}.attempt.json';rp=d/f'{i:02}.result.json';cp=d/f'{i:02}.pt'
            att=read(ap)
            require(read(rp)==r and att['arm']==r['arm']==arm and att['update']==r['update']==i and att['plan_sha256']==r['plan_sha256']==plan_pin,'training receipt identity')
            require(att['lease']==r['lease'],'training lease identity')
            require(file_hash(cp)==r['checkpoint_sha256'],'training checkpoint drift')
            require(not cp.with_suffix('.partial').exists(),'partial checkpoint')
            unit=r['lease']
            lease_uses.setdefault(unit,[]).append((arm,i))
            files.update({ap.name:file_hash(ap),rp.name:file_hash(rp),cp.name:r['checkpoint_sha256']})
        require(not any(p.name[:2].isdigit() and int(p.name[:2])>22 for p in d.iterdir()),'out-of-budget training artifact')
        entries[arm]=dict(final_checkpoint_sha256=rows[-1]['checkpoint_sha256'],files=files)
    require(len(lease_uses)==55,'training lease segment count')
    seals={};batches=set()
    for unit,uses in lease_uses.items():
        require(len(uses)==2 and uses[0][0]==uses[1][0] and uses[0][1]%2==1 and uses[1][1]==uses[0][1]+1,'lease not exact two-step segment')
        rr=[r for r in releases if r.get('event')=='release' and r.get('unit')==unit]
        require(len(rr)==1,'missing or duplicate training release')
        r=rr[0];batch=r.get('batch')
        require(r.get('project')=='mt-pruning-platform' and r.get('kind')=='gpu' and r.get('rc')==0 and r.get('tree_terminated') is True and isinstance(batch,str) and batch.startswith('r38-r2-l01-') and batch not in batches,'invalid training release')
        batches.add(batch);seals[unit]=sha(r)
    return dict(status='FINAL_TRAINING_RELEASE_EVIDENCE',plan_sha256=plan_pin,updates=110,arms=entries,release_sha256=seals)

def initial_seal(stage,plan,plan_pin,releases,contiguous,source_snapshot):
    # Actual source snapshot must be obtained under controller exclusivity
    # while training is finished and no evaluation has been dispatched.
    require(not (stage/'eval').exists(),'evaluation already exists')
    require(source_snapshot['status']=='IDLE_OR_OTHER_WORK' and source_snapshot['gpu_used_mib']==0 and not source_snapshot['other_lease'] and not source_snapshot['active_lease'] and not source_snapshot['pending'] and not source_snapshot['errors'],'training source not idle/sealed')
    require(source_snapshot['verified_updates']==source_snapshot['release_verified_updates']==source_snapshot['attempted_updates']==110,'training not fully released')
    evidence=collect(stage,plan,plan_pin,releases,contiguous)
    require(set(source_snapshot['arms'])==ARMS and all(a['verified']==a['attempted']==22 and a['latest_checkpoint_sha256']==evidence['arms'][k]['final_checkpoint_sha256'] for k,a in source_snapshot['arms'].items()),'monitor checkpoint mismatch')
    return evidence

def verify(stage,plan,plan_pin,releases,contiguous,expected,expected_pin):
    require(sha(expected)==expected_pin,'externally retained training seal digest drift')
    require(collect(stage,plan,plan_pin,releases,contiguous)==expected,'actual final training evidence drift')
    return {a:v['final_checkpoint_sha256'] for a,v in expected['arms'].items()}
