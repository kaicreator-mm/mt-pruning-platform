"""Pre-output deterministic fit-only scope, no runtime admission."""
import json,hashlib
from pathlib import Path
ARM_IDS=('FUSION_OFF','L3_LOOP','L3_PAR','L15_18_LOOP','L15_18_PAR','L3_RESIDUAL')
PLAN_SHA='ae76b29ca2d19a73ce0716790d6ca1f79689720fd51db20bcb0b43f6b3889802'
ROLE_SHA='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build(plan,role):
    arms={x['id']:x for x in plan['arms']}
    assert set(arms)==set(ARM_IDS)
    by={x['group']:x for x in role['rows'] if x['role']=='fit'}
    assert len(by)==110
    chosen=[]
    for d in ('my-zh','zh-my'):
        # Deterministic shortest eligible scheduled fit group, not selected by losses/output.
        pool=[x for x in plan['fit_schedule'][0]['groups'] if x['direction']==d and x['response_tokens']>=4]
        x=min(pool,key=lambda x:(x['tokens'],x['group']))
        row=by[x['group']]
        assert row['train_allowed'] and not row['protected'] and row['direction']==d
        assert x['token_record_sha256']==row['token_record_sha256']
        n=x['tokens']-x['response_tokens']
        assert 2<=n and n+3<=2048
        chosen.append(dict(group=x['group'],direction=d,prompt_length=n,token_record_sha256=x['token_record_sha256'],forced_response_tokens=3))
    cases=len(ARM_IDS)*len(chosen)
    return dict(status='PROPOSED_NOT_AUTHORIZED_NOT_RUN',plan_sha256=PLAN_SHA,role_sha256=ROLE_SHA,arms=list(ARM_IDS),fit=chosen,
        checkpoint='preflight update2 for all trainable arms, exact checkpoint and result pins from completed batch required',
        case_count=cases,full_forward_calls_per_case=4,cached_append_calls_per_case=7,logit_comparisons_per_case=6,
        max_full_forwards=cases*4,max_cached_appends=cases*7,max_comparisons=cases*6,
        max_new_generation_requests=0,max_optimizer_updates=0,max_new_training_arms=0,
        abs_logit_max=0.002,require_same_argmax=True,require_finite=True,
        max_reserved_mib=15000,max_context=2048,
        stop_on_first_failed_comparison=True,
        evaluation_role_access='NONE',raw_export=False,
        limits='Fixed actual fit-only teacher-forced prefixes, 4 paired main decisions, 1 rewind and 1 split-reset comparison. No generated token or quality metric. Separate later exact final checkpoint qualification and actual evaluator activation required. Existing six arms, unchanged plan and thresholds; no execution authority from this file.')
if __name__=='__main__':
    root=Path.cwd();p=root/'.agent/execution/R38-R2-L01/bounded-plan.json';r=root/'docs/research/r38-r1/a01/final-research-contract.json'
    assert digest(p)==PLAN_SHA and digest(r)==ROLE_SHA
    print(json.dumps(build(json.loads(p.read_text()),json.loads(r.read_text())),indent=2,sort_keys=True))
