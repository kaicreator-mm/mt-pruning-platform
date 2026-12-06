"""I38: equivalent in-context lexical source paraphrase, diagnostic only."""
import pathlib as P,json,hashlib,sys,importlib.util
from tokenizers import Tokenizer
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=D/'i38-lexical-paraphrase-v1';U=R/'r32-i38-lexical-paraphrase-v1'
MODELS={'fusion':'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170','teacher':'5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619'}
# Exposed anchors from I37, four fresh sources, fixed before output.
CASES={
'000029':('七天无理由退货','七天内无需说明理由即可退回商品的权利','return goods without giving a reason within seven days',True),
'000238':('电子发票','电子形式的发票','electronic invoice, not loan certificate',True),
'000128':('申请无理由退货','申请退回商品，无需说明理由','return goods without giving a reason',False),
'000141':('退货率','商品退回的比例','rate of goods returned, not resale',False),
'000035':('增值税专用发票','专用于增值税的发票','special VAT invoice',False),
'000329':('商业发票','商业交易所用的发票','commercial invoice',False)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_bytes())
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
def prepare():
 p=F/'train-lineage.jsonl';assert sha(p)=='81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018'
 by={r['id']:r for r in map(json.loads,p.read_text().splitlines())};assert len(by)==2000
 tp=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json';assert sha(tp)=='ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7';t=Tokenizer.from_file(str(tp))
 prior=set();pins={}
 for j in sorted(R.glob('r32-*/**/runs.jsonl')):
  assert not j.is_relative_to(U);pins[str(j.relative_to(R))]=sha(j)
  for l in j.read_text().splitlines():
   i=json.loads(l).get('id','').split(':')[0]
   if i in by:prior.add(i)
 ph={by[i]['source_sha256'] for i in prior};rows=[];cases=[];used=set()
 for suffix,(term,rewrite,fact,anchor) in CASES.items():
  i='gemini-scale01-zh-my-'+suffix;r=by[i];old=r['source'];h=r['source_sha256'];assert r['direction']=='zh-my' and (i in prior and h in ph if anchor else i not in prior and h not in ph) and h not in used and old.count(term)==1 and hashlib.sha256(old.encode()).hexdigest()==h
  used.add(h);prompt=r['input_ids'][:r['response_start']];full=t.decode(prompt,skip_special_tokens=False);assert full.count(old)==1 and t.encode(full,add_special_tokens=False).ids==prompt
  # Replace just the target phrase, preserve all other source content and prompt template.
  new_source=old.replace(term,rewrite);changed=full.replace(old,new_source);new=t.encode(changed,add_special_tokens=False).ids;assert t.decode(new,skip_special_tokens=False)==changed and new!=prompt and max(len(new),len(prompt))<=512
  for k,src,ids in [('context',old,prompt),('paraphrase',new_source,new)]:
   rows.append(dict(id=i+':'+k,direction='zh-my',source=src,prompt_ids=ids,reference='',source_id=i,variant=k))
  cases.append(dict(id=i,source=old,term=term,rewrite=rewrite,paraphrased_source=new_source,exposed_anchor=anchor,local_fact=fact,source_sha256=h,context_reference=r['target']))
 O.mkdir(mode=0o700);dump(O/'panel.json',dict(status='I38_FROZEN_LEXICAL_PARAPHRASE_DIAGNOSTIC',rows=rows))
 dump(O/'contract.json',dict(rows=cases,prior_train_ids=len(prior),prior_journal_pins=pins,panel_sha256=sha(O/'panel.json'),limits='Two exposed I37 anchors and four source-only selected TRAIN sources disjoint by base ID and exact source hash from previous R32 journals. Semantically equivalent local source expansion intended; manually review equivalence, term and all collateral facts. No new gold or global policy. Teacher not gold; placement differs. No automatic correction, training or promotion.'))
 old=read(D/'i33-speech-act-transfer-v1/eval-plan.json','4addd3bdfa05320f0761be0bfe8681b39f29d243d5b9353997becb27e16298c5')
 assert {m['name']:m['sha256'] for m in old['models']}==MODELS and [m['n_cpu_moe'] for m in old['models']]==[0,14]
 old.update(run_root=str(U),panel=str(O/'panel.json'),panel_sha256=sha(O/'panel.json'),rows=len(rows),max_requests=2*(len(rows)+1),note='I38 in-context equivalent source paraphrase, diagnostic only')
 dump(O/'eval-plan.json',old);print('I38_PREPARED',sha(O/'panel.json'),sha(O/'contract.json'),sha(O/'eval-plan.json'),len(prior),flush=True)
def analyze():
 path=D/'i36_paired_analysis.py';assert sha(path)=='4542748abfbf7d91bfc7f631dbb43dada24b700a7896840bf87cd6650b6ea888'
 spec=importlib.util.spec_from_file_location('paired',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 c=read(O/'contract.json');rows=read(O/'panel.json',c['panel_sha256'])['rows'];assert len(rows)==12
 files={};arms={a:m.load_arm(U,a,rows,h,files) for a,h in MODELS.items()};assert len(files)==78
 out=[]
 for r in c['rows']:
  i=r['id'];v={};reqs={}
  for a in MODELS:
   v[a]={};reqs[a]={}
   for k in ('context','paraphrase'):
    rec,req=arms[a][i+':'+k];v[a][k]=dict(text=rec['text'],finish=rec['finish'],response_sha256=rec['response_sha256']);reqs[a][k]=req
   assert {k:x for k,x in reqs[a]['context'].items() if k!='prompt'}=={k:x for k,x in reqs[a]['paraphrase'].items() if k!='prompt'}
  assert reqs['fusion']==reqs['teacher']
  out.append(dict(**r,arms=v))
 done=read(U/'complete.json');assert done['requests']==26
 dump(O/'result.json',dict(status='ACTUAL_I38_LEXICAL_PARAPHRASE_DIAGNOSTIC_NOT_QUALITY',rows=out,files=files,contract_sha256=sha(O/'contract.json'),eval_result_sha256=done['result_sha256'],limits=c['limits']))
 print('I38_RESULT',sha(O/'result.json'),flush=True)
 for r in out:print(json.dumps(r,ensure_ascii=False),flush=True)
if __name__=='__main__':{'prepare':prepare,'analyze':analyze}[sys.argv[1]]()
