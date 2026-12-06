"""R33 E02: training-only source cue coverage and prospective failure cohort.
Target cue checks are not semantic labels. No training, generated targets or output repair."""
import collections as C, hashlib,json,pathlib as P,re,sys,unicodedata as U
import r33_evidence_import as base
R=base.R;D=base.D;O=R/'r33-evidence-v1'/'e02-common-gap-v1'
# Complete concept strings (not arbitrary grapheme ngrams). Cues may be polysemous.
TERMS={
 'commerce':('电商|电子商务','အီးကောမာ့စ်|အီလက်ထရွန်းနစ်ကုန်သွယ်ရေး|အွန်လိုင်းကုန်သွယ်ရေး'),
 'installment':('分期付款|分期支付','အရစ်ကျ'),
 'quarter':('季度|每季','သုံးလတစ်ကြိမ်|သုံးလတစ်ခါ|သုံးလပတ်'),
 'order':('订单','အော်ဒါ|မှာယူမှု'),
 'contract':('合同|合约','စာချုပ်'),
 'customs_clearance':('清关|通关','အကောက်ခွန်ရှင်းလင်း'),
 'boarding_gate':('登机口','လေယာဉ်တက်ဂိတ်|လေယာဉ်တက်ပေါက်|ခရီးဆက်ဂိတ်'),
 'water_heater':('热水器','ရေပူစက်'),
 'radius':('半径','အချင်းဝက်'),
 'air_conditioner':('空调','လေအေးပေးစက်|အဲကွန်း'),
 'adapter':('适配器','အဒက်တာ|အဒပ်တာ|အဒက်ပတာ'),
 'race_condition':('竞态条件|竞争条件','ပြိုင်ဆိုင်မှုအခြေအနေ|ယှဉ်ပြိုင်အခြေအနေ'),
 'invoice':('发票','ပြေစာ|ငွေတောင်းခံလွှာ'),
}
REL={
 'condition':('只要|只有|除非','မှသာ|ရုံဖြင့်|မဟုတ်လျှင်'),
 'before':('之前|以前|前完成|前提交','မတိုင်မီ|မတိုင်ခင်'),
 'after':('之后|以后','ပြီးနောက်|ပြီးတဲ့နောက်'),
 'otherwise':('否则|不然','မဟုတ်ရင်|မဟုတ်ပါက'),
 'no_need':('无需|不必|不用','မလိုဘဲ|မလိုအပ်|စရာမလို'),
 'obligation':('必须|务必','ရမယ်|ရမည်'),
 'comparative_difference':('比.{1,25}(?:多|少|长|短|贵|便宜)','ထက်.{0,60}(?:ပို|လျော့|နည်း)'),
}
NUM=r'(?:[0-9၀-၉]+(?:[,，][0-9၀-၉]{3})*(?:\.[0-9၀-၉]+)?|[零〇一二两三四五六七八九十百千万亿]+)'
NUM_ZH=re.compile(NUM+r'\s*(?:小时|分钟|天|周|个月|年|元|米|公里|度|公斤|吨|%|％|块|点)|百分之'+NUM)
NUM_MY=re.compile(r'(?:[0-9၀-၉]+(?:[,，][0-9၀-၉]{3})*(?:\.[0-9၀-၉]+)?\s*(?:နာရီ|မိနစ်|ရက်|လ|နှစ်|ရာခိုင်နှုန်း|ကျပ်|ယွမ်|ဒီဂရီ|မီတာ|ကီလိုမီတာ|ကီလိုဂရမ်|တန်ချိန်|%)|(?:ကျပ်|ယွမ်|နာရီ|မိနစ်)\s*[0-9၀-၉]+(?:[,，][0-9၀-၉]{3})*(?:\.[0-9၀-၉]+)?)')
def digits(s):
 s=''.join(str(U.decimal(c)) if U.category(c)=='Nd' else c for c in s)
 from decimal import Decimal
 return C.Counter(str(Decimal(x.replace(',','').replace('，','')).normalize()) for x in re.findall(r'\d+(?:[,，]\d{3})*(?:\.\d+)?',s))
def cues(s,lang,table):
 i=0 if lang=='zh' else 1
 return [k for k,v in table.items() if re.search(v[i],s)]
def features(x):
 sl,tl=x['direction'].split('-');s=x['source'];t=x['target']
 num=bool((NUM_ZH if sl=='zh' else NUM_MY).search(s))
 terms=cues(s,sl,TERMS);rel=cues(s,sl,REL)
 sv=digits(s);tv=digits(t)
 # Numeric literal retention only; written-out target numbers, dates and ID segmentation may differ.
 lit='NO_EXPLICIT_DIGITS' if not sv else 'ALL_SOURCE_LITERAL_VALUES_PRESENT' if not (sv-tv) else 'SOURCE_LITERAL_VALUES_NOT_ALL_PRESENT_REVIEW'
 return dict(numeric=num,terms=terms,relations=rel,target_term_cues=cues(t,tl,TERMS),target_relation_cues=cues(t,tl,REL),literal_status=lit,source_literals=dict(sv),target_literals=dict(tv))
def category(f):
 return 'numeric' if f['numeric'] else 'term' if f['terms'] else 'relation' if f['relations'] else 'ordinary'
def prepare():
 rows,_=base.dataset();train={k:v for k,v in rows.items() if v['split']=='train'};assert len(train)==2000
 p=R/'r31-scale-training-v1/scale-input.jsonl';assert base.sha(p)==base.PINS['scale'];external={x['id']:x for x in base.jl(p)}
 # Known prior experimental cohorts including exposed train fit and held samples.
 # Preserve source identity, article and exact normalized source exclusion. This is not global near-duplicate proof.
 paths=[D/'i58-primary-cohort-v1/cohort.json',D/'i56-primary-transfer-v1/panel.json',D/'i57-primary-retention-v1/panel.json',D/'ngram-fusion-structure-v1/plan.json',R/'r33-evidence-v1/c01-complement-v1/physical/dev-panel.json']
 prior={};ex_ids=set();ex_groups=set();ex_src=set()
 for p in paths:
  a=base.js(p);prior[str(p.relative_to(R))]=base.sha(p)
  for z in a['rows']:
   ex_ids.add(z['id'])
   if z['id'] in rows:
    x=rows[z['id']];ex_groups.add(x['article']);ex_src.add(base.canon(x['source']))
 stat={};details=[];by={}
 for id,x in train.items():
  a=external[id];assert a['source']==x['source'] and a['direction']==x['direction']
  f=features(x);f['category']=category(f)
  alts={}
  for name,y in a['candidates'].items():
   z=features(dict(x,target=y['target']))
   alts[name]=dict(target_sha256=base.textsha(y['target']),target_term_cues=z['target_term_cues'],target_relation_cues=z['target_relation_cues'],literal_status=z['literal_status'],literal_exact_values=z['target_literals'],prior_checks=y['checks'])
  eligible=id not in ex_ids and x['article'] not in ex_groups and base.canon(x['source']) not in ex_src and len(x['input_ids'])<=512
  row=dict(id=id,direction=x['direction'],group=x['article'],source_sha256=x['source_sha256'],target_sha256=x['target_sha256'],teacher=x['teacher'],eligible=eligible,**f,alternate=alts)
  details.append(row);by[id]=row
 for d in ('zh-my','my-zh'):
  z=[x for x in details if x['direction']==d]
  out={'rows':len(z),'eligible':sum(x['eligible'] for x in z),'exclusive_categories':dict(C.Counter(x['category'] for x in z)),'eligible_categories':dict(C.Counter(x['category'] for x in z if x['eligible'])),'literal_status':dict(C.Counter(x['literal_status'] for x in z if x['numeric'])),'term':{},'relation':{}}
  for typ,table,src,tgt in [('term',TERMS,'terms','target_term_cues'),('relation',REL,'relations','target_relation_cues')]:
   for k in table:
    a=[x for x in z if k in x[src]]
    out[typ][k]=dict(source=len(a),selected_target_cue=sum(k in x[tgt] for x in a),eligible=sum(x['eligible'] for x in a),at_least_one_external_target_cue=sum(any(k in y[tgt] for y in x['alternate'].values()) for x in a))
  stat[d]=out
 chosen=[];used_groups=set()
 for d in ('zh-my','my-zh'):
  for cat in ('numeric','term','relation','ordinary'):
   pool=sorted([z for z in details if z['direction']==d and z['category']==cat and z['eligible']],key=lambda x:hashlib.sha256(('r33-e02-common-v1:'+x['id']).encode()).hexdigest())
   selected=[]
   for z in pool:
    if z['group'] in used_groups:continue
    selected.append(z);used_groups.add(z['group'])
    if len(selected)==4:break
   assert len(selected)==4,(d,cat,len(selected))
   for z in selected:
    x=train[z['id']]
    chosen.append(dict(id=x['id'],direction=d,source=x['source'],reference=x['target'],prompt_ids=x['input_ids'][:x['response_start']],group=x['article'],category=cat,source_sha256=x['source_sha256'],target_sha256=x['target_sha256'],teacher=x['teacher'],features={k:v for k,v in z.items() if k not in ('alternate','id','group','direction','source_sha256','target_sha256','teacher','eligible')},alternate_targets={k:v['target'] for k,v in external[x['id']]['candidates'].items()}))
 assert len(chosen)==32 and len(used_groups)==32 and all(x['id'] not in ex_ids for x in chosen)
 O.mkdir(mode=0o700);lim='Training-only existing sources; source cue coverage, not semantic equivalence or certified target quality. Numeric literal review flag not error (written forms/format). Selection source-only, fixed hash order, four per direction/category; exclude explicitly listed prior cohorts, not all historical exposure or near-duplicates. No dev/held targets for training. No new data or optimizer.'
 ph=base.dump(O/'panel.json',dict(status='E02_FROZEN_TRAIN_ONLY_SOURCE_COHORT',rows=chosen,limits=lim))
 result=dict(status='ACTUAL_E02_TRAIN_ONLY_CUE_COVERAGE',stats=stat,prior_pins=prior,excluded_ids=len(ex_ids),panel_sha256=ph,rows=details,limits=lim)
 print('COVERAGE',base.dump(O/'coverage.json',result),json.dumps(stat,ensure_ascii=False),flush=True);print('PANEL',ph,flush=True)
def analyze():
 p=base.js(O/'eval-plan.json');panel=base.js(O/'panel.json',p['panel_sha256']);run=P.Path(p['run_root']);c=base.js(run/'complete.json');a=base.js(run/'result.json',c['result_sha256']);assert c['requests']==68 and a['rows']==32
 assert {m['name']:m['sha256'] for m in p['models']}=={'fusion':base.PINS['fusion'],'primary_fusion':'14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'}
 out={};files={};by={x['id']:x for x in panel['rows']}
 for m in p['models']:
  name=m['name'];root=run/name;j=root/'runs.jsonl';assert base.sha(j)==a['metrics'][name]['journal_sha256'];z={}
  for x in base.jl(j):
   assert x['id'] in by and x['model_sha256']==m['sha256'];q=root/x['request_directory']
   for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
    f=q/n;assert base.sha(f)==x[k];files[str(f.relative_to(R))]=x[k]
   req=base.js(q/'request.json');resp=base.js(q/'response.json');assert req['prompt']==by[x['id']]['prompt_ids'] and req['temperature']==0 and req['top_k']==1 and resp['tokens']==x['raw_tokens'] and resp['content'].strip()==x['text'].strip()
   if x['repeat']:assert z[x['id']]['raw_tokens']==x['raw_tokens'];continue
   assert x['id'] not in z;z[x['id']]=x
  assert set(z)==set(by);out[name]=z
 result=[]
 for x in panel['rows']:
  a=out['fusion'][x['id']];b=out['primary_fusion'][x['id']]
  result.append(dict(x,fusion=a['text'],primary_fusion=b['text'],finishes={'fusion':a['finish'],'primary_fusion':b['finish']}))
 h=base.dump(O/'paired-result.json',dict(status='ACTUAL_E02_BASELINE_OUTPUTS_PENDING_TARGET_AND_FACT_REVIEW',rows=result,files=files,limits='Actual native greedy baseline for source-only selected TRAIN diagnostic, not held evaluation. No candidate training until target and actual errors reviewed.'))
 print('PAIRED',h,len(result),len(files),flush=True)
if __name__=='__main__':{'prepare':prepare,'analyze':analyze}[sys.argv[1]]()
