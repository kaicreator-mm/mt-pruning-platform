"""R33 B02/B03/D01/N02: source-balanced observation, historical intervention boundaries,
and train-frozen phrase qualification. No new weights, no heldout-driven ranking."""
import collections as C, itertools as I, json, math, pathlib as P, sqlite3, statistics as S
import r33_evidence_import as base
R=base.R;D=base.D;O=base.O;T=O/'wave02'
PINS={'b01':'ffdc9f8d6f82d6256877d1d1b6ce11c91b0f62aab551222c3c664d99489e0e8f','n01':'d68bfdc38358d3897807bca4fdf6ea5eb229b96ebfb0429df72c63bdf6d46ed2','e01':'16528f3daff5b2797c23da9a97a2f3a64a188ad844a06d0e21b1f251a693a1d0',
'i13':'e036a135fd827d7a7b3115b9e9f1b99a4024e2f9e36781de0908e2cb5dc7f147','i14':'c4b92a9e94f3b4eea1126898f78b5bd5f7cb8bb473aec665d296d85ad6acd70c','i41':'8cd3e2dddcdf9eb54db65d8fb34030ed056a48b2a4b65569c9a9bba72f45006b','i42':'74a9d50fb8308accfa2e46ed0bc96141cf24e6302959750c8be08edf45bc948b','i47':'4cddc6867dd6717a66c36277c3e90ef19a19b49d06680e8ca5f04ab5a618f540','i48':'8f475e13badbf21cda966f6ed33f824131ce4c65ea0811ad5c302946f6cecbf4','i65':'4a7ce17e9928acd9d756ff8730b50aba9ea396818201b3cb31f55e5b5b215eed','i56':'6e1436fcf5c52f26a041e30a11ecff06a2a80cf05c4984c828fbf5ed04415792','primary':'0a819154c0306d3208220f05d8334d706cf99797964e014706a37c179207aefc','prior_phrase':'0cde56ddd38cc845e9d8d14380270b458a5c0e5965622d169cfcbd2fffe39c61'}
def read_db(name):
 p=O/(name+'.sqlite');assert base.sha(p)==PINS[name];return sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True)
def mean(xs):return S.mean(xs) if xs else None
def groups(xs,key):
 d=C.defaultdict(list)
 for x in xs:d[key(x)].append(x)
 return d
def b02(db):
 mask=base.js(R/'r28-mask-design/out/mask-robust64.json',base.PINS['mask']);mask=mask.get('kept') or mask
 p=base.js(R/'r31-k64-small-v1/mask-primary-K64-v2.json',PINS['primary']);p=p.get('kept') or p
 assert all(len(mask[str(l)])==len(p[str(l)])==64 for l in range(1,48))
 # Actual normalized source-level mean routed weight; absent experts have zero.
 src={}
 for s,sp,d,ph,l,steps,total in db.execute("SELECT source,split,direction,phase,layer,count(DISTINCT step),sum(weight) FROM route WHERE evidence LIKE 'capture/%' GROUP BY source,split,direction,phase,layer"):
  assert steps>0 and total>0;src[s,ph,l]=(sp,d,steps,total)
 by=C.defaultdict(dict)
 for s,ph,l,e,w in db.execute("SELECT source,phase,layer,expert,sum(weight) FROM route WHERE evidence LIKE 'capture/%' GROUP BY source,phase,layer,expert"):
  sp,d,n,total=src[s,ph,l];assert e in mask[str(l)];by[sp,d,ph,l,e][s]=w/total
 ns=C.Counter((sp,d,ph,l) for (s,ph,l),(sp,d,n,total) in src.items())
 out=[]
 for l in range(1,48):
  for e in sorted(mask[str(l)]):
   row={'layer':l,'expert':e,'in_primary':e in p[str(l)],'stats':{}}
   for sp,d,ph,ll in ns:
    if ll!=l:continue
    a=by[sp,d,ph,l,e];n=ns[sp,d,ph,l];row['stats']['/'.join((sp,d,ph))]={'source_count':len(a),'total_sources':n,'mean_mass':sum(a.values())/n}
   out.append(row)
 assert len(out)==3008
 summary={}
 for sp,d,ph,l in ns:
  key='/'.join((sp,d,ph));a=summary.setdefault(key,[])
  vals=[r['stats'][key]['mean_mass'] for r in out if r['layer']==l and not r['in_primary']]
  total=sum(r['stats'][key]['mean_mass'] for r in out if r['layer']==l);assert abs(total-1)<1e-6
  a.append({'layer':l,'removed_mass':sum(vals),'removed_slots':len(vals)})
 # I40 per-expert contributions: collapse repeated paraphrases/source variants by exact source ID.
 rec=[dict(zip(('source','variant','layer','direction','expert','weight','norm','alignment','remaining'),x)) for x in db.execute('SELECT source,variant,layer,direction,expert,weight,norm,alignment,oracle_remaining FROM deleted_contribution')]
 items=[]
 for (l,e),z in groups(rec,lambda x:(x['layer'],x['expert'])).items():
  g=groups(z,lambda x:x['source']);a=[dict(source=s,direction=v[0]['direction'],variants=len(v),mean_norm=mean([x['norm'] for x in v]),mean_alignment=mean([x['alignment'] for x in v]),mean_remaining=mean([x['remaining'] for x in v])) for s,v in sorted(g.items())]
  items.append(dict(layer=l,expert=e,in_primary=e in p[str(l)],source_count=len(a),mean_oracle_gain=mean([1-x['mean_remaining'] for x in a]),sources=a))
 items.sort(key=lambda x:(-x['source_count'],-x['mean_oracle_gain'],x['layer'],x['expert']))
 return dict(status='ACTUAL_B02_DIRECTIONAL_SOURCE_BALANCED_PROFILE',route_experts=out,primary_replaced_slots=sum(len(set(mask[str(l)])-set(p[str(l)])) for l in range(1,48)),lost_mass=summary,component_candidates=items,component_directions=dict(C.Counter(x['direction'] for x in rec)),component_sources=len({x['source'] for x in rec}),limits='Route mass on actual Fusion state, source-balanced and phase-separated, not counterfactual Primary state or quality. I40 repeated variants collapsed by exact source ID; only historical observed sources, no new functional proof.')
def b03(db):
 # Adjacent early-layer co-activation, source-level occurrence; one observation per source per pair.
 # Fit ranks by support and lift; held data only evaluates exact fixed candidates.
 supports=C.defaultdict(C.Counter);marg=C.defaultdict(C.Counter);den=C.Counter()
 sql="SELECT source,split,direction,phase,step,layer,expert FROM route WHERE evidence LIKE 'capture/%' AND layer<=15 ORDER BY source,phase,step,layer,rank"
 for (s,sp,d,ph),it in I.groupby(db.execute(sql),lambda x:x[:4]):
  key=(sp,d,ph);den[key]+=1;per_layer=C.defaultdict(set);pairs=set()
  for step,block in I.groupby(it,lambda x:x[4]):
   z=C.defaultdict(list)
   for x in block:z[x[5]].append(x[6]);per_layer[x[5]].add(x[6])
   assert all(len(z[l])==8 for l in range(1,16))
   for l in range(1,15):
    pairs.update((l,e,f) for e in z[l] for f in z[l+1])
  supports[key].update(pairs)
  for l,es in per_layer.items():marg[key].update((l,e) for e in es)
 rows=[]
 for d in ('zh-my','my-zh'):
  for ph in ('prefill_last','forced_decode'):
   k=('train',d,ph);h=('dev',d,ph);n=den[k];hn=den[h]
   assert n==64 and hn==16
   ranked=[]
   for (l,e,f),c in supports[k].items():
    if c<8:continue
    exp=marg[k][l,e]*marg[k][l+1,f]/n
    lift=c/exp
    # Fixed minimum common support and lift; no threshold sweep.
    if lift<1.5:continue
    ranked.append((c,lift,l,e,f))
   ranked.sort(key=lambda x:(-x[0],-x[1],x[2:]))
   for c,li,l,e,f in ranked[:20]:
    hc=supports[h][l,e,f];ex=marg[h][l,e]*marg[h][l+1,f]/hn
    rows.append(dict(direction=d,phase=ph,layer=l,expert=e,next_expert=f,train_sources=c,train_total=n,train_lift=li,dev_sources=hc,dev_total=hn,dev_lift=hc/ex if ex else None))
 # Preserve actual intervention receipts, not just correlations.
 names={'i13':'i13-cross-layer-v1','i14':'i14-cross-layer-new-source-v1','i41':'i41-l30-e5-swap-v1','i42':'i42-l30-joint-oracle-v1','i47':'i47-l41-transfer-v2','i48':'i48-selective-direction-v1'}
 interven={}
 for k,n in names.items():
  x=base.js(D/n/'result.json',PINS[k]);interven[k]={'status':x['status'],'gates':{a:v for a,v in x.items() if a.endswith('gate') or a.endswith('gates')},'limits':x['limits']}
 assert interven['i13']['gates']['interaction_gate'] and not interven['i14']['gates']['replication_gate']
 return dict(status='ACTUAL_B03_ADJACENT_SOURCE_ASSOCIATIONS_AND_INTERVENTION_BOUNDARIES',rows=rows,fit_candidates=len(rows),holdout_positive_lift=sum(r['dev_lift'] is not None and r['dev_lift']>1 for r in rows),holdout_min3_positive_lift=sum(r['dev_sources']>=3 and r['dev_lift'] is not None and r['dev_lift']>1 for r in rows),interventions=interven,limits='Coactivation means at least one same-state pair per source; marginal presence lift is descriptive, not causal or exact conditional independence. Top20 per direction/phase frozen from fit only. Earlier I13 selected pair failed I14 new-source replication; no validated cross-layer replacement from these records.')
def contiguous(u,k):return any(u[i:i+len(k)]==k for i in range(len(u)-len(k)+1))
def choose(entries,u):
 # One best unambiguous phrase per source; no target text used. Refuse ambiguous
 # exact keys, and reject candidate spans with overlapping distinct translations.
 hits=[]
 for e in entries:
  x=tuple(e['source']);y=tuple(e['target'])
  pos=[i for i in range(len(u)-len(x)+1) if u[i:i+len(x)]==x]
  if len(pos)==1:hits.append((e,pos[0],pos[0]+len(x),y))
 clean=[]
 for e,a,b,y in hits:
  if not any(e is not z and max(a,c)<min(b,d) and yy!=y for z,c,d,yy in hits):clean.append((e,a,b,y))
 if not clean:return None,len(hits)
 clean.sort(key=lambda z:(-z[0]['support'],-z[0]['dominance'],-len(z[0]['source']),tuple(z[0]['source']),z[3]))
 return clean[0][0],len(hits)
def n02(rows):
 lex=base.js(D/'ngram-aligned-phrase-v1/lexicon.json',base.PINS['lexicon']);prior=base.js(D/'ngram-aligned-phrase-v1/result.json',PINS['prior_phrase'])
 assert prior['lexicon_sha256']==base.PINS['lexicon']
 e=lex['entries'];g=groups(e,lambda x:(x['direction'],tuple(x['source'])))
 ambiguous={k for k,v in g.items() if len({tuple(x['target']) for x in v})>1}
 # fixed precision-oriented screen: support>=5, dominance>=.9, reverse>=.4,
 # multiunit source/target, and no observed competing aligned target.
 eligible=[x for x in e if (x['direction'],tuple(x['source'])) not in ambiguous and x['support']>=5 and x['dominance']>=.9 and x['reverse_dominance']>=.4 and len(x['source'])>=2 and len(x['target'])>=2]
 results=[];stats={}
 for d in ('zh-my','my-zh'):
  es=[x for x in eligible if x['direction']==d]
  for sp in ('train','dev'):
   z=sorted((x for x in rows.values() if x['direction']==d and x['split']==sp),key=lambda x:x['id'])
   chosen=[choose(es,base.units(x['source'])) for x in z];selected=[(i,e,h) for i,(e,h) in enumerate(chosen) if e is not None]
   # Fixed rotated unrelated source target, same direction and split, no matching target tuning.
   scored=[]
   for i,a,h in selected:
    q=z[i];wrong=z[(i+1)%len(z)];assert q['article']!=wrong['article']
    y=tuple(a['target']);correct=contiguous(base.units(q['target']),y);control=contiguous(base.units(wrong['target']),y)
    scored.append(dict(id=q['id'],direction=d,split=sp,source=a['source'],target=a['target'],support=a['support'],dominance=a['dominance'],reverse_dominance=a['reverse_dominance'],occurs=correct,unrelated_occurs=control,matched_candidates=h))
   results.extend(scored)
   stats[sp+'/'+d]=dict(sources=len(z),eligible_entries=len(es),selected=len(scored),with_candidate=sum(h>0 for e,h in chosen),abstained_conflict=sum(h>0 and e is None for e,h in chosen),reference_occurs=sum(x['occurs'] for x in scored),unrelated_occurs=sum(x['unrelated_occurs'] for x in scored),coverage=len(scored)/len(z))
 # This is a screen for selecting a prospective semantic review cohort, not automatic translation.
 # Predeclared useful floor: at least 10 new-source dev matches each direction, >=80% target occurrence,
 # <=10% unrelated occurrence. Never tune based on dev in this wave.
 gates={}
 for d in ('zh-my','my-zh'):
  x=stats['dev/'+d];n=x['selected'];gates[d]=n>=10 and x['reference_occurs']/n>=.8 and x['unrelated_occurs']/n<=.1
 return dict(status='ACTUAL_N02_FROZEN_PRECISION_SCREEN',total_entries=len(e),ambiguous_keys=len(ambiguous),eligible_entries=len(eligible),stats=stats,screen_gate=gates,rows=results,prior=prior['summary'],limits='Historical TRAIN-fitted grapheme phrase table, fixed source-only precision heuristic, existing dev references only target-occurrence readback; not semantic correctness or new independent data. Wrong-reference rotation measures incidental occurrence, not a full wrong-source inference test. No automatic memory insertion.')
def d01(b,e):
 u=base.js(D/'i65-matched-update-diagnostics-v1/result.json',PINS['i65'])
 # Retained expert targeting needs direct contribution and deployable selective-expert signal.
 # Current I40 individually decomposed contributions are deleted on Fusion and one direction.
 primary= [x for x in b['component_candidates'] if x['in_primary'] and x['source_count']>=2]
 return dict(status='COMPLETE_SCOPED_D01_HYPOTHESIS_NO_GPU_ADMISSION',prior_geometry=u['by_layer_band'],train_target_tokens={d:e['groups']['train/'+d]['target_tokens'] for d in ('zh-my','my-zh')},primary_retained_observed_candidates=primary,selected_mechanism='Candidate-specific selective routed expert LoRA with same-state aggregate teacher-output signal plus source-grounded response CE and balanced replay; compare to frozen exact candidate and matched CE-only expert arm. Use per-source/direction normalized terms, not raw token balancing.',admission=False,reason='I40 deleted-expert evidence covers zh-my only; primary-retained candidate presence is not proof of retained expert causal replacement. Need my-zh functional evidence and a specific retained route with positive actual source-grounded rationale. Prior I16 ridge holdout and I59/I64 direct CE negatives remain closed.',next='B02/C01 fit-only functional expansion on existing teacher/student states, then identify minimal retained expert(s) with measurable held-source local contribution and actual export support before D02 or D03. E02 only source-grounded missing concept evidence, not blind token equalization.',limits='Mechanism proposal based on actual prior diagnostics, not a trained model or positive admission.')
def main():
 T.mkdir(mode=0o700)
 rows,m=base.dataset();e=base.js(O/'e01-result.json',PINS['e01'])
 db=read_db('b01');b=b02(db);c=b03(db);db.close()
 ndb=read_db('n01');assert ndb.execute('SELECT count(*) FROM phrase').fetchone()[0]==856;ndb.close()
 n=n02(rows);d=d01(b,e)
 for name,x in [('b02',b),('b03',c),('n02',n),('d01',d)]:
  h=base.dump(T/(name+'.json'),x)
  print('RESULT',name,h,json.dumps({k:v for k,v in x.items() if k not in ('route_experts','rows','component_candidates','lost_mass','prior','primary_retained_observed_candidates')},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
