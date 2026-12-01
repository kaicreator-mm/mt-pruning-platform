"""Expert trajectory / knowledge map from existing routing evidence (no new inference).

Sources already on the host:
  * run-d01b-r19/baseline/stats.npz  -- R19 calibration marginals of the original
    K128: mass/count [direction, layer(47), expert(128)] for prefill and decode
    (24 calibration sentences per direction);
  * run-d01b-r19/{k128,k96}/mechanism/traces/*.trace.npz -- per-position top-8
    expert ids and scaled weights (48 validation sentences, 8 per direction) of
    the original K128 and the physically pruned R19 K96 on identical inputs.
Outputs marginal mass tables, the K64 (robust64) mask view per layer/direction/
phase, cross-layer continuity and top-1 trajectories, pruned<->kept co-activation
inside K128's top-8, and the K128->K96 routing divergence (substitute mass).
All correlational; expert function and causal roles are not established here.
Usage: python -I -B knowledge-map.py <stats.npz> <k128_traces> <k96_traces> <mask-robust64.json> <out.json>
"""
import collections,hashlib,json,pathlib,sys
import numpy as np
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
def need(v,m):
    if not v:raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(d):
    out={}
    for f in sorted(pathlib.Path(d).glob("*.trace.npz")):
        z=np.load(f,allow_pickle=False);out[f.name]=(z["ids"],z["w"])
    return out
def main(statsp,t128,t96,maskp,outp):
    mraw=pathlib.Path(maskp).read_text();mjson=json.loads(mraw);mask={int(k):set(v) for k,v in (mjson.get("kept") or mjson).items()}
    need(sorted(mask)==list(range(1,48)) and all(len(v)==64 for v in mask.values()),"mask shape")
    L=47;E=128
    s=np.load(statsp,allow_pickle=False);mp=s["mass_prefill"];md=s["mass_decode"];cp=s["count_prefill"];cd=s["count_decode"]
    need(mp.shape==md.shape==cp.shape==cd.shape==(6,L,E),"stats axes")
    isk=np.zeros((L,E),dtype=bool)
    for li in range(L):isk[li,[sorted(mask[li+1])]]=True
    def share(m):   # kept share of routing mass, [direction, layer]
        return (m*isk[None]).sum(-1)/np.maximum(1e-12,m.sum(-1))
    km_pre,km_dec=share(mp),share(md);wgt=cp.sum(-1)+cd.sum(-1)
    km_all=(km_pre*cp.sum(-1)+km_dec*cd.sum(-1))/np.maximum(1,cp.sum(-1)+cd.sum(-1))
    tot=mp+md;layers={}
    for li in range(L):
        l=li+1;k=sorted(mask[l]);p=[e for e in range(E) if e not in mask[l]]
        layers[str(l)]=dict(kept_mass_all=float(km_all[:,li].mean()),kept_mass_zhmy=float((tot[0,li]+tot[1,li])[k].sum()/max(1e-12,(tot[0,li]+tot[1,li]).sum())),
            kept_mass_by_direction={DIRS[d]:float(km_all[d,li]) for d in range(6)},
            kept_mass_decode_by_direction={DIRS[d]:float(km_dec[d,li]) for d in range(6)},
            kept_mass_prefill_by_direction={DIRS[d]:float(km_pre[d,li]) for d in range(6)},
            top_pruned_by_mass=[int(e) for e in sorted(p,key=lambda e:-tot[:,li,e].sum())[:6]],
            top_pruned_by_zhmy_decode_mass=[int(e) for e in sorted(p,key=lambda e:-(md[0,li,e]+md[1,li,e]))[:6]],
            weakest_kept_by_mass=[int(e) for e in sorted(k,key=lambda e:tot[:,li,e].sum())[:4]])
    A=load(t128);B=load(t96);need(len(A)==48 and set(A)==set(B),"paired traces")
    cont=np.zeros((L-1,2));traj=collections.Counter();coact=[collections.defaultdict(lambda:collections.defaultdict(float)) for _ in range(L)]
    lost8=np.zeros((6,L,2));div=np.zeros((6,L,4));pos_dir=collections.Counter();ar=np.arange(L);paired_count=0
    for name,(ids,w) in sorted(A.items()):
        d=name.split("__")[1];di=DIRS.index(d);ids2,w2=B[name];T=ids.shape[0]
        need(ids.shape==(T,L,8) and w.shape==(T,L,8),"trace shape "+name)
        # Paired K96 divergence only where both traces cover the same teacher-forced positions.
        paired=ids2.shape==(T,L,8) and w2.shape==(T,L,8);paired_count+=paired
        sel=np.zeros((T,L,E),dtype=bool);np.put_along_axis(sel,ids,True,axis=2)
        cont[:,0]+=(sel[:,:-1]&sel[:,1:]).sum(-1).sum(0);cont[:,1]+=T
        for t,row in enumerate(ids[np.arange(T)[:,None],ar[None,:],w.argmax(-1)]):traj[(d,tuple(int(x) for x in row))]+=1
        pos_dir[d]+=T
        kk=isk[ar[:,None],ids]                      # [T,L,8] kept flag of each K128 top-8 slot
        lost8[di,:,0]+=(w*~kk).sum((0,2));lost8[di,:,1]+=w.sum((0,2))
        for li in range(L):
            for t in np.where(~kk[:,li].all(-1))[0]:
                pr=[int(e) for e,c in zip(ids[t,li],kk[t,li]) if not c];kp=[(int(e),float(x)) for e,c,x in zip(ids[t,li],kk[t,li],w[t,li]) if c]
                for p_ in pr:
                    for e,x in kp:coact[li][p_][e]+=x
        if paired:
            sel2=np.zeros((T,L,E),dtype=bool);np.put_along_axis(sel2,ids2,True,axis=2)
            in128=sel[np.arange(T)[:,None,None],ar[None,:,None],ids2]   # [T,L,8] is each K96 pick inside K128's top-8
            div[di,:,0]+=(sel&sel2).sum(-1).sum(0);div[di,:,1]+=(sel|sel2).sum(-1).sum(0);div[di,:,2]+=(w2*~in128).sum((0,2));div[di,:,3]+=(w2.sum((0,2)))
    need(paired_count>0,"no aligned pairs")
    co={}
    for li in range(L):
        rows=[]
        for p_,mm in coact[li].items():
            tt=sum(mm.values());top=sorted(mm.items(),key=lambda x:-x[1])[:4]
            rows.append(dict(pruned=int(p_),coact_mass=float(tt),kept_partners=[[int(e),round(v/max(1e-12,tt),3)] for e,v in top]))
        co[str(li+1)]=sorted(rows,key=lambda r:-r["coact_mass"])[:6]
    sub_share=[float(div[:,li,2].sum()/max(1e-12,div[:,li,3].sum())) for li in range(L)]
    result=dict(status="EXPERT_KNOWLEDGE_MAP_FROM_EXISTING_ROUTING_EVIDENCE_CORRELATIONAL",
        sources=dict(stats=str(statsp),stats_sha256=sha(pathlib.Path(statsp)),k128_traces=len(A),k96_traces=len(B),mask_sha256=hashlib.sha256(mraw.encode()).hexdigest()),
        direction_axis="stats.npz axis 0 assumed in DIRS order "+str(DIRS)+" (consistent with token counts; not re-derived here)",
        calibration=dict(sentences_per_direction=[int(x) for x in s["sentences"]],tokens_prefill=[int(x) for x in s["tokens_prefill"]],tokens_decode=[int(x) for x in s["tokens_decode"]]),
        validation_positions_by_direction=dict(pos_dir),
        k64_mask_view=dict(kept_mass_mean_all=float(km_all.mean()),kept_mass_min=float(km_all.min()),kept_mass_mean_decode=float(km_dec.mean()),kept_mass_mean_prefill=float(km_pre.mean()),
            kept_mass_by_direction_all={DIRS[d]:float(km_all[d].mean()) for d in range(6)},kept_mass_by_direction_decode={DIRS[d]:float(km_dec[d].mean()) for d in range(6)},
            worst_layers=[int(l) for l in sorted(range(1,48),key=lambda l:km_all[:,l-1].mean())[:10]],zhmy_weakest_layers=[int(l) for l in sorted(range(1,48),key=lambda l:layers[str(l)]["kept_mass_zhmy"])[:10]],
            within_top8_pruned_mass_by_direction_layer={DIRS[d]:[float(lost8[d,li,0]/max(1e-12,lost8[d,li,1])) for li in range(L)] for d in range(6)}),
        layers=layers,pruned_kept_coactivation_top=co,
        adjacent_layer_jaccard_mean=float(cont[:,0].sum()/cont[:,1].sum()),
        distinct_top1_trajectories=len(traj),top1_trajectory_top10=[{"direction":k[0],"layers47":list(k[1]),"count":v} for k,v in traj.most_common(10)],
        k128_to_k96_divergence=dict(aligned_traces=paired_count,mean_jaccard_by_layer=[float(div[:,li,0].sum()/max(1,div[:,li,1].sum())) for li in range(L)],
            substitute_mass_share_by_layer=sub_share,substitute_mass_by_direction_layer={DIRS[d]:[float(div[d,li,2]) for li in range(L)] for d in range(6)}),
        limitations="Marginal routing statistics (calibration) and per-position traces (validation) of existing runs; co-activation and divergence are not expert-function labels or causal proof; phase split exists only for the calibration marginals; any mask or compensation change must be measured by real translation.")
    with pathlib.Path(outp).open("x") as f:json.dump(result,f,ensure_ascii=False,indent=1)
    print(json.dumps(dict(k64_kept_mass_mean=result["k64_mask_view"]["kept_mass_mean_all"],k64_kept_mass_by_direction=result["k64_mask_view"]["kept_mass_by_direction_all"],k64_kept_mass_decode=result["k64_mask_view"]["kept_mass_by_direction_decode"],worst_layers=result["k64_mask_view"]["worst_layers"],jaccard_adjacent=result["adjacent_layer_jaccard_mean"],trajectories=len(traj),k96_mean_jaccard=float(np.mean(result["k128_to_k96_divergence"]["mean_jaccard_by_layer"])))))
if __name__=="__main__":main(*sys.argv[1:6])
