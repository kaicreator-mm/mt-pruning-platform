"""Static exact HYV3 geometry; never load tensors, model, torch or sample text."""
import ast
import json
import hashlib
from pathlib import Path

WIDTH=2048
Q_HEADS=32
KV_HEADS=4
HEAD_DIM=128
EXPERTS=64
TOPK=8
MID=768
LAYERS=48
PROJECTIONS={'q':(4096,2048),'k':(512,2048),'v':(512,2048),'o':(2048,4096)}
NORMS={'n1':2048,'n2':2048,'qn':128,'kn':128}
WINDOWS=((3,3),(15,18))

def verify_runtime(source):
    # Exact source identity checked by caller, plus independent structural assertions.
    tree=ast.parse(source)
    classes={n.name:n for n in tree.body if isinstance(n,ast.ClassDef)}
    for c in ('Store','Dense','Norm','DenseMLP','Bank','MoE','Block','Model'):
        if c not in classes:raise ValueError(c)
    def compact(c):return ''.join(ast.get_source_segment(source,classes[c]).split())
    def require(c,*tokens):
        s=compact(c)
        if not all(t in s for t in tokens):raise ValueError('source geometry drift '+c)
    require('Block','(4096,2048)','(512,2048)','(2048,4096)','128)','32,128','4,128','11158840.0','repeat_interleave(8','6912','triu(1)')
    require('MoE','(64,2048)','(64,)','(768,2048)','(2048,768)','topk(8','sigmoid()','p.gather(1,ids)','2.826','self.shared=DenseMLP(store,p,768,True,adapt)')
    require('Bank','(64,*shape)','Q4_K','Q6_K','self.packed[i]')
    require('DenseMLP','(mid,2048)','(2048,mid)')
    require('Model','range(48)','(120832,2048)','len(store.used)==766','checkpoint(layer,x,use_reentrant=False)')
    require('Norm','1e-5')
    return True

def layer_geometry(layer):
    if type(layer) is not int or not 0<=layer<LAYERS:raise ValueError('layer')
    moe=layer!=0
    ffn=3*WIDTH*(MID if moe else 6912)
    return dict(layer=layer,kind='moe' if moe else 'dense',attention={k:list(v) for k,v in PROJECTIONS.items()},
        norm=NORMS,router=[EXPERTS,WIDTH] if moe else None,selection_bias=EXPERTS if moe else 0,
        shared_ffn_elements=ffn if moe else 0,dense_ffn_elements=0 if moe else ffn,
        routed_expert_elements=3*EXPERTS*MID*WIDTH if moe else 0,routed_active=TOPK if moe else 0,
        linear_macs_per_token=sum(a*b for a,b in PROJECTIONS.values())+ffn+(EXPERTS*WIDTH+3*TOPK*MID*WIDTH if moe else 0),
        tensor_count=16 if moe else 11,causal_language_function='UNKNOWN')

def budget(window,rank=4,context=2048):
    if tuple(window) not in WINDOWS or rank<=0 or context<=0:raise ValueError('unapproved geometry')
    n=window[1]-window[0]+1;g=layer_geometry(window[0])
    attention=sum(a*b for a,b in PROJECTIONS.values())
    norm=sum(NORMS.values())
    # For a second visit: full nonexpert projection copy, with shared FFN retained;
    # literal full non-routed copy includes the shared FFN separately.
    nonexpert=2*attention+4*(norm+EXPERTS*WIDTH+EXPERTS)
    shared_ffn=2*g['shared_ffn_elements']
    routed=g['routed_expert_elements']
    att_lr=rank*sum(a+b for a,b in PROJECTIONS.values())
    router_lr=rank*(WIDTH+EXPERTS)
    compact_kv=2*KV_HEADS*HEAD_DIM*context*2
    return dict(window=list(window),layers=n,physical_blocks=48,logical_blocks=48+n,
        extra_routed_visits=TOPK*n,baseline_routed_visits=47*TOPK,
        extra_linear_macs_per_token=n*g['linear_macs_per_token'],extra_attention_macs_per_token_at_context=2*Q_HEADS*HEAD_DIM*context*n,
        fp16_compact_extra_kv_bytes=n*compact_kv,
        added_tensor_payload_bytes=dict(fully_shared=0,expert_and_shared_ffn_tied_full_nonexpert_copy=n*nonexpert,
            routed_experts_only_tied_full_nonrouted_copy=n*(nonexpert+shared_ffn),
            independent_upcycling_q4k_lower=n*(nonexpert+shared_ffn+routed*144//256),
            independent_upcycling_q6k_upper=n*(nonexpert+shared_ffn+routed*210//256),
            router_lora_fp32=n*router_lr*4,attention_lora_fp32=n*att_lr*4,
            both_lora_fp32=n*(router_lr+att_lr)*4,both_lora_plus_norm_fp32=n*(router_lr+att_lr+norm)*4),
        assumptions='Tensor payload arithmetic only; excludes metadata, allocator, bridge, optimizer, activation and native performance. Full nonrouted copy distinct from R3 shared-FFN-preserving low-rank variant.')

def make_report(runtime,aggregate):
    verify_runtime(runtime)
    layers=aggregate['layers']
    if len(layers)!=48 or aggregate['group_count']!=110 or aggregate['positions']!=8818 or aggregate['observer_comparisons']!=17636:raise ValueError('A01 coverage')
    rows=[]
    for i,l in enumerate(layers):
        if l['layer']!=i or l['causal_language_function']!='UNKNOWN' or len(l['metrics'])!=4:raise ValueError('A01 scope')
        row=layer_geometry(i)
        row['a01_diagnostic_cells']=l['metrics']
        rows.append(row)
    assert sum(x['tensor_count'] for x in rows)+3==766
    selected={tuple(x['layers']):x for x in aggregate['loop_hypotheses']}
    candidates=[]
    for a,b in WINDOWS:
        h=selected[tuple(range(a,b+1))]
        candidates.append(dict(window=[a,b],a01=h,arithmetic=budget((a,b))))
    return dict(status='STATIC_ACTUAL_SOURCE_AND_INHERITED_AGGREGATE_RESEARCH_ONLY',
        source_sha256=hashlib.sha256(runtime.encode()).hexdigest(),
        coverage=dict(layers=48,dense=1,moe=47,tensors=766,fit_groups=110,positions=8818,cells=192,observer_comparisons=17636),
        profile_drift=aggregate['profile_drift'],layers=rows,window_hypotheses=candidates,
        selection='NONE_EL03_INDEPENDENT_NEW_HYPOTHESIS_REQUIRED',scientific_l01='UNPROVEN_INCOMPLETE_105_OF_192',
        data_scope='Inherited fit-only aggregate metadata; no sample text; no model, optimizer, generation or GPU work.')

if __name__=='__main__':
    import sys
    src,fit,out=map(Path,sys.argv[1:])
    report=make_report(src.read_text(),json.loads(fit.read_text()))
    out.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
