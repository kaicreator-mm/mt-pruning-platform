"""D02 metadata-only capacity and matched role proposal, not a frozen data contract."""
import pathlib as P,json,hashlib as H,sys,collections as C
def sha(p):return H.sha256(p.read_bytes()).hexdigest()
def key(tag,s):return H.sha256((tag+':'+s).encode()).hexdigest()
def build(meta,history,n01):
 meta,history,n01=map(P.Path,(meta,history,n01))
 m=json.loads(meta.read_text());h=json.loads(history.read_text());n=json.loads(n01.read_text())
 assert m['source_sha256']=='5ac4ccd317f84f38e0f5442485847fc87a1288f202d0b5590a12edd6e1693ba1'
 assert sha(history)=='bc9594b4ef1999c19a189276ff197dc811ca9a709f6feb2e2a884256013e13ff'
 assert sha(n01)=='3ac57727d95379f02ed6c2fe47a540307dc0ee8d585d355b9925cd4eae77ee33'
 assert len(m['rows'])==320
 reserved=set(x for v in n['article_roles'].values() for x in v);assert len(reserved)==286
 # Historical eligible-for-consideration fit only. Exclude known dev article identities;
 # exposure from historical training/teacher runs is explicitly allowed ONLY in proposed fit.
 official=set(h['official_train_article_ids'])
 dev=set().union(*(set(v['articles']) for k,v in h['historical_files'].items() if '/dev' in k))
 pool=[x for x in m['rows'] if x['article'] in official-dev-reserved and x['tokens']<=256 and x['response_tokens']<=384]
 chosen=[];seen=set()
 for dr in ('zh-my','my-zh'):
  group=sorted([x for x in pool if x['direction']==dr],key=lambda x:key('R37-D02-fit-v1',x['id']))
  out=[]
  for x in group:
   if x['article'] not in seen:
    out.append(x);seen.add(x['article'])
   if len(out)==32:break
  assert len(out)==32;chosen+=out
 reserve=sorted(n['article_roles']['unassigned_reserve'],key=lambda x:key('R37-D02-selection-v1',x))
 assert len(reserve)==190
 roles={};off=0
 for role,qty in [('fresh_zh-my',32),('fresh_my-zh',32),('retention_zh-my',16),('retention_my-zh',16)]:
  roles[role]=reserve[off:off+qty];off+=qty
 all_eval=set(x for a in roles.values() for x in a);assert len(all_eval)==96 and not all_eval&seen
 assert not all_eval&set(x for k,v in n['article_roles'].items() if k!='unassigned_reserve' for x in v)
 # Pair balanced source groups; one source consumed once per arm, pure final 2 of 8 updates.
 groups={dr:[x for x in chosen if x['direction']==dr] for dr in ('zh-my','my-zh')}
 schedule=[]
 for i in range(8):
  v=groups['zh-my'][4*i:4*i+4]+groups['my-zh'][4*i:4*i+4]
  order=[x for pair in zip(v[:4],v[4:]) for x in pair]
  schedule.append({'update':i,'ids':[x['id'] for x in order],'direct_alpha':0,'donor_alpha':.5*(6-i)/6 if i<6 else 0.,'source_weight':.125,'tokens':sum(x['tokens'] for x in order),'response_tokens':sum(x['response_tokens'] for x in order)})
 assert len({x for s in schedule for x in s['ids']})==64
 total=sum(s['tokens'] for s in schedule);active=sum(s['tokens'] for s in schedule if s['donor_alpha']>0)
 upper_calls=8*active;upper_macs=upper_calls*4718592;chunks=sum((x['tokens']+15)//16 for x in chosen if any(x['id'] in s['ids'] and s['donor_alpha']>0 for s in schedule))
 return {'status':'PROPOSED_COMMON_ROLES_AND_SCHEDULE_NOT_FROZEN','source_metadata_sha256':sha(meta),'history_index_sha256':sha(history),'n01_role_sha256':sha(n01),'historical_fit_token_file_sha256':m['source_sha256'],'pool_counts':dict(C.Counter(x['direction'] for x in pool)),'fit_candidates':chosen,'fit_candidate_counts':dict(C.Counter(x['direction'] for x in chosen)),'eval_article_roles':roles,'unassigned_shared_reserve':reserve[off:],'eval_article_count':96,'schedule':schedule,'proposed_budget':{'updates_per_arm':8,'microbatch':1,'accumulation':8,'sequences_per_arm':64,'tokens_per_arm':total,'donor_active_tokens':active,'pure_updates':2,'donor_extra_calls_forward_upper':upper_calls,'donor_extra_macs_forward_upper':upper_macs,'donor_extra_dequant_loads_forward_upper':chunks*64,'one_replay_doubles_counted_extra_work':True},'holds':['R29 historical scale token rows are candidate-only, not training-admitted; verify exact licensed raw/target provenance, full tokenization without truncation, semantic factual eligibility of all chosen fit groups. No external teacher data used.','Known metadata overlap only; independent all-history, normalized/near/reverse/variant and #13 custodian commitments missing. Eval article IDs proposed before source inspection; not exact frozen sentence sources or labels; no actual fresh/retention admission.','96 evaluation articles provisionally reserved from N01 reserve, not N01 ordinary or challenge pools; do not reuse them in N01 replacement. Remaining 94 common reserve needs joint role ledger.','Proposal schedule is illustrative feasible-sized starting contract, not training authorization. Trainable parameter set/optimizer/seed/target factual verification/resource timings and exact extra teacher donor authority must freeze later. D03 actual real preflight required.']}
if __name__=='__main__':
 out=build(*sys.argv[1:4]);P.Path(sys.argv[4]).write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
 print(json.dumps({k:out[k] for k in ('status','pool_counts','fit_candidate_counts','eval_article_count','proposed_budget')},ensure_ascii=False))
