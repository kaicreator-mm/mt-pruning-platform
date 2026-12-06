"""Posthoc L02 route overlap readback, no inference, no candidate promotion."""
import pathlib as P,json,hashlib,collections,statistics
R=P.Path.home()/'.cache/mt-pruning';O=R/'r33-evidence-v1/l02-fixed-loop-v1';OUT=R/'r33-evidence-v1/loop-literature-audit-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=O/'result.json';assert sha(p)=='b15299f0e514f7a9050026bc6e5d6f0caf31a6cdf9e969700b0276c341fcfbbd'
    r=json.loads(p.read_text());traces={};raw={}
    for a,k,n in [('k8_once',8,1),('k4_once',4,1),('k4_loop_l18',4,2)]:
        f=O/(a+'-trace.jsonl');assert sha(f)==r['dispatch'][a]['trace_sha256'];raw[f.name]=sha(f)
        x=[json.loads(l) for l in f.read_text().splitlines()];assert x[-1]=={'terminal':'finite_prefix','pos':32}
        assert all(v.get('nonfinite',0)==0 and v.get('logits_nonfinite',0)==0 for v in x)
        ids=[z for z in x if z.get('detail')=='ffn_moe_topk-18'];assert len(ids)==n
        sets=[]
        for z in ids:
            assert z['shape']==[k,32,1,1] and len(z['ids'])==32*k
            s=[set(z['ids'][i:i+k]) for i in range(0,32*k,k)];assert all(len(q)==k and all(0<=e<64 for e in q) for q in s);sets.append(s)
        traces[a]=(sets,x)
    a,b=traces['k4_loop_l18'][0];assert a==traces['k4_once'][0][0]
    top8=traces['k8_once'][0][0]
    new=[len(y-x) for x,y in zip(a,b)];u=[len(x|y) for x,y in zip(a,b)]
    # Top8 other upstream state: overlap descriptive only, not causal same-state.
    first_hit=[len(x&t) for x,t in zip(a,top8)];union_hit=[len((x|y)&t) for x,y,t in zip(a,b,top8)]
    rows=[dict(token=i,pass1=sorted(x),pass2=sorted(y),top8_other_state=sorted(t),new=n,union=m,top8_first_hit=h,top8_union_hit=j) for i,(x,y,t,n,m,h,j) in enumerate(zip(a,b,top8,new,u,first_hit,union_hit))]
    x=traces['k4_loop_l18'][1]
    def stat(name):
        z=[t for t in x if t.get('name')==name];assert len(z)==2;return [t['rms'] for t in z]
    rms={name:stat(name) for name in ('ffn_moe_out-18','ffn_shared_out-18','ffn_out-18')}
    result=dict(status='ACTUAL_EXISTING_L02_ROUTE_DIVERSITY_AUDIT',raw_hashes=raw,tokens=32,first_top4_same_as_control=True,new_expert_hist=dict(sorted(collections.Counter(new).items())),mean_unique_experts=statistics.mean(u),mean_repeated_fraction=1-statistics.mean(new)/4,mean_new_fraction=statistics.mean(new)/4,all_first_slots=128,all_second_slots=128,novel_second_slots=sum(new),mean_jaccard=statistics.mean([len(x&y)/len(x|y) for x,y in zip(a,b)]),top8_other_state_first_hit=sum(first_hit),top8_other_state_union_hit=sum(union_hit),rms=rms,rows=rows,limits='One historical zh-my witness first 32 prefill tokens at L18, actual route IDs only; top8 upstream state differs, descriptive overlap not causal; no decode/other layers/other direction generalization, no quality or speed claim.')
    OUT.mkdir(mode=0o700)
    with (OUT/'result.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True)
    print('RESULT',sha(OUT/'result.json'),json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
if __name__=='__main__':main()
