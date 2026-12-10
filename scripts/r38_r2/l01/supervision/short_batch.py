"""Pure controller planning helper. No dispatch, writes, lease, or model access."""
import argparse,json
from pathlib import Path
ARMS=('L15_18_LOOP','L15_18_PAR','L3_LOOP','L3_PAR','L3_RESIDUAL')
TOTAL=110
ARM_CAP=22
MAX_SEGMENTS=6
OUTER_EFFECTIVE_SECONDS=3600
SEGMENT_LEASE_SECONDS=1500
RECONCILE_MARGIN_SECONDS=150
def require(ok,message):
    if not ok:raise ValueError(message)
def plan(snapshot,segments=MAX_SEGMENTS):
    require(type(segments)==int and 1<=segments<=MAX_SEGMENTS,'segment budget')
    require(snapshot['status']=='IDLE_OR_OTHER_WORK' and not snapshot['active_lease'] and not snapshot['other_lease'],'resource or execution state not idle')
    require(snapshot.get('gpu_used_mib')==0 and not snapshot['pending'] and not snapshot['errors'],'source or resource gate')
    require(snapshot['evaluation']=='HOLD' and snapshot['kv']=='REJECTED_CONSUMED','scope drift')
    require(snapshot['planned_updates']==TOTAL and set(snapshot['arms'])==set(ARMS),'plan drift')
    counts={}
    for k in ARMS:
        a=snapshot['arms'][k]
        n=a['verified']
        require(type(n)==int and 2<=n<=ARM_CAP and n%2==0 and a['attempted']==n,'nonterminal segment: '+k)
        require(isinstance(a['latest_checkpoint_sha256'],str) and len(a['latest_checkpoint_sha256'])==64,'checkpoint pin missing')
        counts[k]=n
    require(sum(counts.values())==snapshot['verified_updates']==snapshot['release_verified_updates']==snapshot['attempted_updates'],'unsealed counts')
    work=[]
    for _ in range(segments):
        eligible=[k for k in ARMS if counts[k]<ARM_CAP]
        if not eligible:break
        # Catch up lower-step controls; ties follow fixed original arm ordering.
        k=min(eligible,key=lambda x:counts[x])
        start=counts[k]
        work.append(dict(arm=k,start=start+1,end=start+2,updates=2))
        counts[k]+=2
    return dict(status='PROPOSED_NOT_AUTHORIZED_NOT_DISPATCHED',source_utc=snapshot.get('utc'),starting_updates=snapshot['release_verified_updates'],max_new_updates=2*len(work),segments=work,projected_counts=counts,outer_effective_seconds=OUTER_EFFECTIVE_SECONDS,segment_lease_seconds=SEGMENT_LEASE_SECONDS,stop_starting_after_seconds=OUTER_EFFECTIVE_SECONDS-SEGMENT_LEASE_SECONDS-RECONCILE_MARGIN_SECONDS,limits='Fresh source snapshot, exact controller admission and per-segment terminal reconciliation required. Stop on resource refusal, failed or incomplete attempt, deadline; never replay. No eval.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('snapshot',type=Path);args=p.parse_args()
    print(json.dumps(plan(json.loads(args.snapshot.read_text())),sort_keys=True,indent=2))
