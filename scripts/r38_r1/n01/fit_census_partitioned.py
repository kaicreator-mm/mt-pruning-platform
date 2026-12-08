"""Actual fit-only token census; no raw texts/tokens/lookup keys exported."""
import collections,hashlib,json,pathlib,sys,subprocess,time
from engram_index import decimal_alias,keys,collision_summary,causal_indices,ORDERS,HEADS,partitioned_summary
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def run(stage):
 t=time.monotonic();root=pathlib.Path.home()/'.cache/mt-pruning'
 c=json.loads((stage/'final-research-contract.json').read_text())
 assert c['counts']['fit']==110 and c['scope']['tier']=='LIMITED_INTERNAL_RESEARCH_ONLY'
 f=json.loads((stage/'conditional-fit-binding.json').read_text())['conditional_selected']
 admitted={r['source_id'].removeprefix('ALT:'):r for r in c['rows'] if r['role']=='fit'}
 assert len(admitted)==110 and set(admitted)=={r['id'] for r in f}
 assert sha(stage/'conditional-fit-binding.json')==json.loads((stage/'common-research-contract.json').read_text())['artifacts']['fit_binding']['sha256']
 res=json.loads(subprocess.check_output([sys.executable,str(stage/'check_fit_reconstruction.py'),str(stage),str(root)],text=True))
 assert res['fit_verified']==110
 import transformers,tokenizers,numpy
 versions={m.__name__:m.__version__ for m in (transformers,tokenizers,numpy)}
 assert versions==c['baseline']['runtime']['evaluation']['required_tokenizer_versions']
 pin=c['baseline']['models']['tokenizer'];td=pathlib.Path(pin['host_path'])
 assert sha(td/'tokenizer.json')==pin['tokenizer_json_sha256'] and sha(td/'tokenizer_config.json')==pin['tokenizer_config_sha256']
 tok=transformers.AutoTokenizer.from_pretrained(str(td),local_files_only=True,trust_remote_code=False)
 wanted=set(admitted);data={}
 for path in ('r29-alt-scale-v1/train.tokens.jsonl','r30-distill-v3/data/train.jsonl'):
  for l in (root/path).open():
   r=json.loads(l)
   if r['id'] in wanted:
    # prior reconstruction already validates effective selected record.
    data[r['id']]=r
 assert len(data)==110
 allids={i for r in data.values() for i in r['input_ids']}
 aliases={}
 for i in allids:
  a=decimal_alias(tok.decode([i],skip_special_tokens=False,clean_up_tokenization_spaces=False))
  if a is not None:aliases[i]=a
 support={n:collections.defaultdict(set) for n in ORDERS}
 occ={n:collections.Counter() for n in ORDERS}
 per={d:{n:[] for n in ORDERS} for d in ('zh-my','my-zh')}
 # Target prediction position p uses prefix ending p-1; no token being predicted.
 # All fitted response targets may be history only after they have occurred.
 counts=collections.Counter();checks=0
 for expected in f:
  r=data[expected['id']];ar=admitted[expected['id']];ids=r['input_ids'];start=r['response_start']
  assert hashlib.sha256(canonical(ids)).hexdigest()==ar['token_record_sha256']==expected['token_record_sha256']
  assert ar['group']=='ALT_ARTICLE:'+r['article'] and r['direction']==ar['direction']
  counts[(r['direction'],'groups')]+=1;counts[(r['direction'],'tokens')]+=len(ids);counts[(r['direction'],'response_tokens')]+=len(ids)-start
  for pos in range(1,len(ids)):
   ks=keys(ids[max(0,pos-3):pos],aliases)
   assert ks==keys(ids[:pos],aliases)
   checks+=1
   for n,k in ks.items():
    support[n][k].add(ar['group']);occ[n][k]+=1
    if pos>=start:per[r['direction']][n].append((k,ar['group']))
 stats={}
 for d,ns in per.items():
  stats[d]={'counts':{k[1]:v for k,v in counts.items() if k[0]==d},'response_position_support':{}}
  for n,v in ns.items():
   total=len(v);supported=sum(len(support[n][k]-{g})>0 for k,g in v)
   own=set(k for k,g in v)
   stats[d]['response_position_support'][str(n)]={'positions':total,'supported_by_other_fit_group':supported,'fraction':supported/max(1,total),'distinct_keys':len(own),'singleton_group_keys':sum(len(support[n][k])==1 for k in own)}
 sizes=[1024,2048,4096,8192,16384]
 # One asymmetric bounded follow-up, derived from actual failed uniform
 # screen: bigram already passes at8192, trigram just misses at16384.
 # Double only trigram partition, do not conduct another size sweep.
 layout_rows={2:8192,3:32768}
 candidates=partitioned_summary(support,layout_rows)
 feasible=all(h['recurring_collision_fraction']<=.10 for n in candidates.values() for h in n['heads'])
 layout=None
 if feasible:
  rows=sum(layout_rows.values())*HEADS;dim=32
  layout={'layer':15,'orders':[2,3],'heads_per_order':2,'rows_per_partition_by_order':layout_rows,'partitions':4,'total_rows':rows,'embedding_dim_per_row':dim,'concatenated_width':128,'dtype':'FP16','table_parameters':rows*dim,'table_weight_bytes':rows*dim*2,'conservative_table_train_bytes':rows*dim*18,'limits':'Table only; gate, projections, activations, KV, base model and allocator excluded; actual runtime preflight mandatory. Not savings.'}
 # Break down direction support, not just globally supported keys.
 group_direction={ar['group']:ar['direction'] for ar in admitted.values()}
 for d,ns in per.items():
  for n,v in ns.items():
   a=stats[d]['response_position_support'][str(n)]
   a['supported_by_other_same_direction_fit_group']=sum(any(group_direction[x]==d for x in support[n][k]-{g}) for k,g in v)
   a['supported_by_other_direction_fit_group']=sum(any(group_direction[x]!=d for x in support[n][k]-{g}) for k,g in v)
 return {'status':'ACTUAL_FIT_ONLY_ENGRAM_CENSUS_LAYOUT_CANDIDATE' if feasible else 'ACTUAL_FIT_CENSUS_NO_LAYOUT_WITHIN_BOUND','source_fit_groups':110,'fit_record_reconstruction':res,'versions':versions,'tokenizer_sha256':pin['tokenizer_json_sha256'],'distinct_observed_token_ids':len(allids),'decimal_alias_ids':len(aliases),'decimal_alias_classes':len(set(aliases.values())),'direction_stats':stats,'prefix_causality_checks':checks,'overall':{str(n):{'distinct_keys':len(support[n]),'keys_with_2plus_groups':sum(len(v)>=2 for v in support[n].values()),'singleton_group_keys':sum(len(v)==1 for v in support[n].values()),'occurrences':sum(occ[n].values())} for n in ORDERS},'partitioned_collision':candidates,'selection_rule':'One asymmetric follow-up after preserved uniform negative: 8192 rows for each 2gram head and32768 for each 3gram head; unchanged per-head recurring-to-recurring <=10% criterion; count singleton contamination and joint collisions separately. 25% more rows than uniform16384, no further sweep. No quality/generalization proof.','chosen_layout':layout,'source_evaluation_rows_consumed':0,'new_model_requests':0,'model_execution':'NOT_RUN','gpu_minutes':0,'wall_seconds':round(time.monotonic()-t,3)}
if __name__=='__main__':print(json.dumps(run(pathlib.Path(sys.argv[1])),ensure_ascii=False,sort_keys=True,indent=2))
