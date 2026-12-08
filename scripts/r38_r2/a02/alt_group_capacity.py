"""Reconstruct public ALT group capacity from exact prior metadata only."""
import json, hashlib, pathlib as P, sys
def run(root, train_index):
    paths=['r37/n01/history-role-audit.json','r37/n01/proposed-source-role-commitment.json','r37/d02/common-role-proposal.json','r38-r1/a01/public-candidate-pool.json','r38-r1/a01/final-research-contract.json']
    raw={n:(root/n).read_bytes() for n in paths}
    audit,prior,common,pub,fit=(json.loads(raw[n]) for n in paths)
    sha=lambda b:hashlib.sha256(b).hexdigest()
    tr=train_index.read_bytes()
    assert sha(tr)==audit['official_train_index_sha256']
    train=[x.split('\t',1)[0].removeprefix('URL.') for x in tr.decode().splitlines() if x.startswith('URL.')]
    assert len(train)==len(set(train))==1698 and all(x.isdecimal() for x in train)
    ids=[i for v in prior['article_roles'].values() for i in v]
    assert len(ids)==len(set(ids))==286 and set(ids)<=set(train)
    assert sha(('\n'.join(sorted(ids))+'\n').encode())==audit['remaining_article_id_commitment_sha256']
    n01={i for k,v in prior['article_roles'].items() if k!='unassigned_reserve' for i in v}
    remaining=set(prior['article_roles']['unassigned_reserve'])
    ev={i for v in common['eval_article_roles'].values() for i in v}
    reserve=set(common['unassigned_shared_reserve'])
    assert ev.isdisjoint(reserve) and ev|reserve==remaining
    unused=set(pub['historical_exposure']['actual_unused_joint_reserve'])
    assert unused<=reserve and len(unused)==18
    fit_ids={x['group'].split(':')[-1] for x in fit['rows'] if x['role']=='fit'}
    assert len(fit_ids)==110 and fit_ids.isdisjoint(ids) and fit_ids<=set(train)
    parts={'PRIOR_N01_ROLE_QUARANTINE':n01,'PRIOR_COMMON_EVAL_QUARANTINE':ev,'PRIOR_RESERVE_NOT_CONFIRMED_UNUSED':reserve-unused,'PRIOR_UNUSED_JOINT_RESERVE_NOT_TRAINING':unused}
    assert sum(len(v) for v in parts.values())==286
    assert set.union(*parts.values())==set(ids)
    return {'status':'ACTUAL_METADATA_GROUP_CAPACITY_NO_NEW_ADMISSION','official_train_index_sha256':sha(tr),'official_train_groups':1698,'official_train_sentences_publisher':18088,'prior_partial_remaining_bound':286,'prior_remaining_commitment_sha256':audit['remaining_article_id_commitment_sha256'],'partition_counts':{k:len(v) for k,v in parts.items()},'partition_commitments':{k:sha(('\n'.join(sorted(v))+'\n').encode()) for k,v in parts.items()},'fit_groups_in_official_train':len(fit_ids),'new_eligible_fit_groups':0,'new_eligible_final_groups':0,'source_hashes':{k:sha(v) for k,v in raw.items()},'limits':'All286 metadata-bound prior groups have prior roles or reservation. 18 confirmed unused by historical receipt are not fit or fresh eligibility and remain reserved. Official 18088 sentences are not 18088 independent groups. No inspection of raw source/target, official held texts, protected #13, or model outputs. No all-history near/variant/private proof.'}
if __name__=='__main__':P.Path(sys.argv[3]).write_text(json.dumps(run(P.Path(sys.argv[1]),P.Path(sys.argv[2])),indent=2)+'\n')
