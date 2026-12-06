"""I53: source-grounded common concept grouping; retrieval is not semantic admission."""
import pathlib as P,json,hashlib,re,unicodedata as U,collections
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=D/'i53-concept-groups-v1'
# Common operational concepts with multi-context support, based on I52 lexical/role gaps.
# Explicit Burmese phrases rather than isolated ambiguous substrings; still retrieval only.
PAT={
 'payment':(r'支付|付款|缴费|付清|付费|货款',r'ပေးချေ|ငွေပေး|ငွေသွင်း|ငွေချေ|ကျသင့်ငွေ'),
 'delivery':(r'交货|发货|送货|配送|运输|运费|交付',r'ပို့ဆောင်|ပေးပို့|တင်ပို့|ပို့ပေး|သယ်ယူပို့ဆောင်'),
 'contract':(r'合同|协议|条款',r'စာချုပ်|သဘောတူညီချက်|သဘောတူစာချုပ်|စည်းကမ်းချက်'),
 'repair':(r'维修|检修|修理|维护|保养',r'ပြုပြင်|ပြင်ဆင်|စစ်ဆေးပြုပြင်|ထိန်းသိမ်း'),
 'appliance':(r'洗衣机|抽油烟机|冰箱|空调',r'အဝတ်လျှော်စက်|မီးခိုးစုပ်စက်|ရေခဲသေတ္တာ|လေအေးပေးစက်'),
 'refund':(r'退款|退货|退还|退费',r'ငွေပြန်အမ်း|ပြန်အမ်း|ပြန်အပ်|ပြန်ပေး'),
}
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return json.loads(b)
def lines(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return list(map(json.loads,b.splitlines()))
def grams(s):
 s=''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
 return {s[i:i+3] for i in range(len(s)-2)} or {s}
def near(g,gs):return max((len(g&q)/len(g|q) for q in gs),default=0)
def matches(row):
 a,b=(row['source'],row['target']) if row['direction']=='zh-my' else (row['target'],row['source'])
 return [k for k,(z,m) in PAT.items() if re.search(z,a) and re.search(m,b)]
def main():
 tr=lines(F/'train-lineage.jsonl','81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018');by={r['id']:r for r in tr};assert len(by)==2000
 dev=lines(F/'dev-lineage.jsonl','d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0')
 nat=read(R/'r31-k64-small-v1/flores-zhmy200.json','2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')['rows']
 sel=read(D/'i52-neural-gap-v1/selection.json','deecc46d5682bd5ec2b95419787fa9c85868b9bf91fa107e8a6bed95166f39dc')
 pair=read(D/'i52-neural-gap-v1/result.json','1c35728430a85d15d99ede14a6f7ed78df1fb72c39452e42185e37e129279de2')
 prot=dev+nat+pair['rows'];seen=set();pins={}
 for n,h in sel['prior_pins'].items():
  p=R/n;b=p.read_bytes();assert sha(b)==h,p;pins[n]=h
  if p.suffix=='.jsonl':
   rs=list(map(json.loads,b.splitlines()))
   if p.name=='runs.jsonl':seen.update(r['id'].split(':')[0] for r in rs)
   else:prot.extend(rs)
  else:
   x=json.loads(b);prot.extend(x.get('rows',[]) if isinstance(x,dict) else [])
 seen.update(r['id'] for r in pair['rows'])
 for p in sorted(R.glob('r32-*/**/runs.jsonl')):
  b=p.read_bytes();pins[str(p.relative_to(R))]=sha(b);seen.update(r['id'].split(':')[0] for r in map(json.loads,b.splitlines()))
 prot.extend(by[i] for i in seen if i in by)
 blocked={r[k] for r in prot if isinstance(r,dict) for k in ('id','article','group','source_id') if isinstance(r.get(k),str)}|seen
 gs=[grams(r['source']) for r in prot if isinstance(r,dict) and r.get('source')]
 eligible=[];counts=collections.Counter()
 for r in tr:
  ms=matches(r)
  for k in ms:counts[(k,r['direction'],'concordant')]+=1
  if len(ms)!=1 or r['id'] in blocked or r['article'] in blocked or not 0<r['response_start']<=350:continue
  # Only inherited reviewed, non-diagnostic targets; no claim of human gold.
  if r['review_evidence']['kind'] not in ('PRIOR_STRICT_SEMANTIC_SCREEN_CORROBORATED','STRONG_MULTI_TEACHER_LOW_RISK','STRONG_MULTI_TEACHER_LOGIC_GUARDED'):continue
  g=grams(r['source']);j=near(g,gs)
  if j>=.8:continue
  assert sha(r['source'].encode())==r['source_sha256'] and sha(r['target'].encode())==r['target_sha256']
  eligible.append(dict(id=r['id'],article=r['article'],direction=r['direction'],domain=r['domain'],family=ms[0],source=r['source'],target=r['target'],source_sha256=r['source_sha256'],target_sha256=r['target_sha256'],response_start=r['response_start'],tokens=len(r['input_ids'])-r['response_start'],review_kind=r['review_evidence']['kind'],target_origin=r['teacher'],max_prior_trigram=j))
  counts[(ms[0],r['direction'],'eligible')]+=1
 # Plan fixed before manual review: select 3 prospective fit + 2 held per direction/family
 # from all qualifying families; disjoint articles and trigram guard across families/splits.
 selected=[];used=set();selected_g=[];report={}
 for fam in PAT:
  group=[];reason=''
  for d in ('zh-my','my-zh'):
   cand=sorted((r for r in eligible if r['family']==fam and r['direction']==d),key=lambda r:sha(('I53-fixed:'+r['source_sha256']).encode()))
   keep=[]
   for r in cand:
    g=grams(r['source'])
    if r['article'] in used or any(x['article']==r['article'] for x in group+keep) or near(g,selected_g+[grams(x['source']) for x in group+keep])>=.8:continue
    keep.append(dict(r,proposed_role='fit' if len(keep)<3 else 'held'))
    if len(keep)==5:break
   if len(keep)<5:reason=f'{d} only {len(keep)}/5';break
   group+=keep
  if reason:report[fam]={'status':'insufficient','reason':reason};continue
  report[fam]={'status':'pending_semantic_review','rows':len(group)}
  selected+=group;used.update(r['article'] for r in group);selected_g.extend(grams(r['source']) for r in group)
 O.mkdir(mode=0o700)
 obj=dict(status='RETRIEVAL_AND_PROPOSED_ROLES_NOT_TRAINING_ADMISSION',counts={k:{d:{s:counts[(k,d,s)] for s in ('concordant','eligible')} for d in ('zh-my','my-zh')} for k in PAT},families=report,rows=selected,prior_pins=pins,limits='Historical TRAIN previously exposed to training; exact bilingual lexical concordance is not semantic proof. Proposed held only for new experiment, not independent. No roles admitted without source-grounded review. No dev/native use as labels.')
 p=O/'result.json'
 with p.open('x') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True)
 print('RESULT',sha(p.read_bytes()),json.dumps(obj['counts']),json.dumps(report),len(selected))
if __name__=='__main__':main()
