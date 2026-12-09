"""Read-only controller aggregation; never issues continuation authority."""
import argparse,hashlib,json,math,statistics
from pathlib import Path
PLAN='ae76b29ca2d19a73ce0716790d6ca1f79689720fd51db20bcb0b43f6b3889802'
ARMS=('L3_LOOP','L3_PAR','L15_18_LOOP','L15_18_PAR','L3_RESIDUAL')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def read(p):return json.loads(p.read_text())
def require(v,reason):
    if not v:raise ValueError(reason)
def aggregate(plan_path,root,checkpoint_pins):
    require(sha(plan_path)==PLAN,'plan hash mismatch')
    p=read(plan_path);arms={a['id']:a for a in p['arms'] if a['updates']}
    require(set(arms)==set(ARMS) and p['total_optimizer_steps']==110 and p['max_new_generation_requests']==192,'scope drift')
    evidence={};total=0;baseline_losses=None
    for k in ARMS:
        arm=arms[k];d=root/k
        if not d.exists():continue
        ident=read(d/'identity.json')
        require(ident['arm']==k and ident['plan_sha256']==PLAN,'identity binding '+k)
        require(len(ident['rows'])==2 and {x['direction'] for x in ident['rows']}=={'my-zh','zh-my'},'identity directions '+k)
        require(all(x['hidden_and_logits_bit_identity'] and x['extra_visits']==arm['extra_physical_block_visits'] and math.isfinite(x['candidate_delta_norm']) and x['candidate_delta_norm']>0 for x in ident['rows']),'identity failure '+k)
        rr=[]
        for i in (1,2):
            a=d/f'{i:02}.attempt.json';b=d/f'{i:02}.result.json'
            require(a.is_file()==b.is_file(),'incomplete attempt '+k)
            if not a.exists():
                require(not (d/'02.result.json').exists(),'noncontiguous '+k)
                break
            a0,x=read(a),read(b);s=p['fit_schedule'][i-1]
            require(a0['arm']==x['arm']==k and a0['update']==x['update']==i and a0['plan_sha256']==x['plan_sha256']==PLAN,'attempt binding '+k)
            require(a0['schedule_sha256']==hashlib.sha256(canon(s)).hexdigest(),'schedule mismatch '+k)
            require(a0['lease']==x['lease']==ident['lease'],'lease mismatch '+k)
            require(x['groups']==10 and x['tokens']==s['tokens'],'training count '+k)
            require(len(x['losses'])==10,'loss count '+k)
            for l,g in zip(x['losses'],s['groups']):
                require(l['direction']==g['direction'] and l['tokens']==g['tokens'] and l['response_tokens']==g['response_tokens'] and math.isfinite(l['loss']),'fit sample order '+k)
            require(x['forward_routed_expert_calls']==8*(47+arm['extra_physical_block_visits'])*s['tokens'],'forward visit count '+k)
            require(0<x['memory']['peak_allocated_mib']<=x['memory']['peak_reserved_mib']<=15000,'memory gate '+k)
            require(math.isfinite(x['wall_seconds']) and x['wall_seconds']>0,'invalid wall time '+k)
            grad=x['grads']
            require(set(grad)=={'A','B','b','g'} and all(math.isfinite(v) and v>=0 for v in grad.values()) and grad['g']+grad['b']>0,'grad gate '+k)
            require((grad['A']==grad['B']==0) if i==1 else (grad['A']>0 and grad['B']>0),'gradient transition '+k)
            require(checkpoint_pins.get(k,{}).get(str(i))==x['checkpoint_sha256'],'source checkpoint hash missing/drift '+k)
            if i==1:
                if baseline_losses is None:baseline_losses=x['losses']
                require(x['losses']==baseline_losses,'first loss differs '+k)
            rr.append(x)
        require(len(rr)<=2,'preflight cap')
        total+=len(rr)
        evidence[k]=dict(completed=len(rr),identity_sha256=sha(d/'identity.json'),result_hashes=[sha(d/f'{i:02}.result.json') for i in range(1,len(rr)+1)],checkpoint_hashes=[x['checkpoint_sha256'] for x in rr],wall_seconds=sum(x['wall_seconds'] for x in rr),peak_reserved_mib=max((x['memory']['peak_reserved_mib'] for x in rr),default=None),forward_calls=sum(x['forward_routed_expert_calls'] for x in rr))
    pairs=[]
    for left,right in [('L3_LOOP','L3_PAR'),('L15_18_LOOP','L15_18_PAR')]:
        if all(evidence.get(k,{}).get('completed')==2 for k in (left,right)):
            a,b=evidence[left],evidence[right]
            require(arms[left]['params']==arms[right]['params'] and a['forward_calls']==b['forward_calls'],'structural mismatch')
            pairs.append(dict(loop=left,control=right,forward_calls_matched=True,params_matched=True,observed_wall_ratio=a['wall_seconds']/b['wall_seconds'],peak_reserved_mib=[a['peak_reserved_mib'],b['peak_reserved_mib']]))
    complete=total==10 and all(evidence.get(k,{}).get('completed')==2 for k in ARMS)
    report=dict(status='ACTUAL_PREFLIGHT_LEDGER_COMPLETE_CONTROLLER_GATE_PENDING' if complete else 'PARTIAL_PREFLIGHT_LEDGER_NO_CONTINUATION',plan_sha256=PLAN,completed_updates=total,planned_updates=110,remaining_updates=110-total,complete_arms=sum(x['completed']==2 for x in evidence.values()),arms=evidence,pairs=pairs,first_loss_exact_for_available_arms=True,continuation_authority_created=False,quality='NOT_RUN',generation_requests=0,limits='Wall timings from separate leases; no equal-time or equal-kernel-cost qualification; checkpoint hashes from current source readback. No continuation until complete actual batch terminal/lease reconciliation, cost and evaluator feasibility accepted. No evaluation data or raw source content.')
    if complete:
        report['remaining_training_update_wall_seconds_projection']=sum(evidence[k]['wall_seconds']/2*(arms[k]['updates']-2) for k in ARMS)
        report['remaining_update_wall_projection_basis']='Observed first2 update durations only, excludes model reload, lease setup, checkpoint overhead variability, other tasks, and evaluation; not measured remaining time.'
    return report
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--plan',type=Path,required=True);a.add_argument('--receipts',type=Path,required=True);a.add_argument('--checkpoint-pins',type=Path,required=True)
    args=a.parse_args();print(json.dumps(aggregate(args.plan,args.receipts,read(args.checkpoint_pins)),indent=2,sort_keys=True,allow_nan=False))
