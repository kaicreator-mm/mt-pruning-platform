#!/usr/bin/env python3
"""R4 CPU preparation: causal hierarchical address coverage on prior fit-only panels.
No weight updates, protected data, GPU, new data roles or candidate promotion.
"""
import collections as C
import hashlib
import json
import struct
from pathlib import Path

VOCAB=120832
EOS=120025
SIZES=(8192,8192,32768,32768)
OFFSETS=(0,8192,16384,49152)
PERSON=b"MT-NG02-HASH-v2"

def keys(ids, segments, history=((),None), orders=(1,1,2,3)):
    if len(ids)!=len(segments): raise ValueError("geometry")
    last,prev=history
    out=[]
    for token,seg in zip(ids,segments):
        if type(token) is not int or not 0<=token<VOCAB:raise ValueError("token")
        if type(seg) is not int or seg<0:raise ValueError("segment")
        if prev!=seg:last=()
        suffix=(VOCAB,VOCAB)+last+(token,)
        out.append(tuple(tuple(suffix[-n:]) for n in orders))
        last=() if token==EOS else (last+(token,))[-2:]
        prev=seg
    return out,(last,prev)

def tag(key,head,seed):
    return int.from_bytes(hashlib.blake2b(struct.pack("<"+"I"*len(key),*key),key=struct.pack("<II",seed,head),digest_size=8,person=PERSON).digest(),"little")

def fit_index(rows,orders,seed,sizes=SIZES):
    # Full tags plus counts for collision abstention; not learned weights.
    slots=[{} for _ in orders]
    exact=[C.Counter() for _ in orders]
    for r in rows:
        seq,_=keys(r["ids"],[0]*len(r["ids"]),orders=orders)
        for ks in seq:
            for h,k in enumerate(ks):
                exact[h][k]+=1;t=tag(k,h,seed);slot=t%sizes[h]
                rec=slots[h].setdefault(slot,{})
                rec[t]=rec.get(t,0)+1
    return slots,exact

def lookup(k,h,slots,seed,sizes=SIZES,min_support=1):
    t=tag(k,h,seed);rec=slots[h].get(t%sizes[h],{})
    # Avoid treating a collided address as an exact remembered key.
    return len(rec)==1 and rec.get(t,0)>=min_support

def measure(train,probe,orders,seed):
    slots,exact=fit_index(train,orders,seed)
    stats={}
    for direction in ("my-zh","zh-my"):
        den=0;exact_hits=[0]*4;slot_hits=[0]*4;safe_hits=[0]*4;support2=[0]*4
        uni_fallback=0;all_missing=0;high_safe=0
        for r in probe:
            if r["direction"]!=direction:continue
            seq,_=keys(r["ids"],[0]*len(r["ids"]),orders=orders)
            # Position start-1 predicts the first response token; never include the future target in key.
            for ks in seq[r["start"]-1:-1]:
                den+=1;valid=[]
                for h,k in enumerate(ks):
                    t=tag(k,h,seed);rec=slots[h].get(t%SIZES[h],{})
                    exact_hits[h]+=k in exact[h];slot_hits[h]+=bool(rec)
                    ok=lookup(k,h,slots,seed,min_support=1)
                    safe_hits[h]+=ok;support2[h]+=lookup(k,h,slots,seed,min_support=2);valid.append(ok)
                u=any(v for v,n in zip(valid,orders) if n==1)
                hi=any(v for v,n in zip(valid,orders) if n>1)
                high_safe+=hi;uni_fallback+=u and not hi;all_missing+=not any(valid)
        if den<=0:raise ValueError("empty direction")
        stats[direction]={"response_prediction_positions":den,"exact_hits":exact_hits,"occupied_slot_hits":slot_hits,"collision_safe_hits":safe_hits,"support_ge2_hits":support2,"higher_order_safe_positions":high_safe,"unigram_only_fallback_positions":uni_fallback,"all_heads_missing_positions":all_missing}
    return {"orders":orders,"sizes":SIZES,"train_distinct_keys":[len(x) for x in exact],"occupied_slots":[len(x) for x in slots],"collision_slots":[sum(len(v)>1 for v in x.values()) for x in slots],"probe":stats,"parameter_table_geometry_unchanged":True}

def self_test():
    ids=[17,23,EOS,17,29,31];segs=[0,0,0,0,1,1]
    a,h=keys(ids,segs)
    for cut in range(len(ids)+1):
        b,p=keys(ids[:cut],segs[:cut]);c,q=keys(ids[cut:],segs[cut:],p)
        assert a==b+c and h==q
    assert a[3][-1]==(VOCAB,VOCAB,17) and a[4][-1]==(VOCAB,VOCAB,29)
    assert a[:2]==keys([17,23,8],[0,0,0])[0][:2]
    rows=[{"ids":[17,23]}]
    s,e=fit_index(rows,(1,1,2,3),20261211,sizes=(1,1,1,1))
    assert all(len(x[0])==2 for x in s)
    assert not lookup((17,),0,s,20261211,sizes=(1,1,1,1))
    s,e=fit_index([{"ids":[17,17]}],(1,1,2,3),20261211)
    assert lookup((17,),0,s,20261211,min_support=2)
    assert not lookup((23,),0,s,20261211)
    return {"causal_split_all_cuts":True,"eos_reset":True,"segment_reset":True,"future_independence":True,"collision_abstention":True,"minimum_support":True}

def main():
    import sys
    root=Path("/home/cc/.cache/mt-pruning")
    old=root/"r38-r3-el03-executable-v7-deadline"
    sys.path.insert(0,str(old))
    import live_entry as l
    from packed_entry import pin_file,need,digest
    from technical_worker import fit_only,validate_bundle
    ticket=l.validate_ticket(l.read_json(pin_file(root/"r38-r3-el03-v7-7654926551-once-ticket.json","912380e28513ac29629019e073e335d362511d3608cf8d8eea55bf751e808e44")))
    need(l.verify_stage(ticket),"local asset pins")
    b=ticket["bundle"];need(validate_bundle(b)==ticket["bundle_sha256"],"bundle")
    p=root/"r38-r3-ng-matched-v2-01"
    t=json.loads((p/"terminal.json").read_bytes());res=p/"worker/result.json"
    need(t["return_code"]==0 and t["release"]["tree_terminated"] and t["result_sha256"]==digest(res)=="4a9404e413ee0fd09b4729b541003cb06cfb2a6661557b2a8df3f05c1f4481d4","prior result")
    panel=p/"worker/panel.json";q=json.loads(panel.read_bytes())
    contract,fit=fit_only(b["fit_stage"],b["fit_source"])
    index={r["token_record_sha256"]:dict(group=g,**r) for g,r in fit.items()}
    train,probe=([index[x["token_record_sha256"]] for x in q[k]] for k in ("train","probe"))
    need(len(train)==24 and len(probe)==8 and len({r["group"] for r in train+probe})==32,"existing disjoint panel")
    for k,rs in [("train",train),("probe",probe)]:
        for x,r in zip(q[k],rs):need(x["direction"]==r["direction"] and x["response_tokens"]==len(r["ids"])-r["start"],"panel binding")
    report={"status":"CPU_PREPARATION_COMPLETE_NOT_R4_ACTIVATION","scope":"REPLAY_PRIOR_CORE_LIMITED_FIT_PANEL_ONLY","bundle_sha256":ticket["bundle_sha256"],"panel_sha256":digest(panel),"source_sha256":digest(Path(__file__)),"train_rows":len(train),"probe_rows":len(probe),"seed":b["plan"]["seed"],"tests":self_test(),"arms":{name:measure(train,probe,orders,b["plan"]["seed"]) for name,orders in [("UNIGRAM",(1,1,1,1)),("NGRAM",(2,2,3,3)),("HIERARCHICAL",(1,1,2,3))]},"parameters":3147776,"tag_index_proposed_overhead_bytes":81920*8+81920*4,"tag_index_note":"Proposed fixed uint64 tag + uint32 count per slot with collision sentinel; not a deployed binary. Collisions explicitly abstain; include index bytes in final inventory.","optimizer_updates":0,"generation_requests":0,"poi_rows":0,"independent_quality":False}
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__":main()

