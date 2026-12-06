"""I52 follow-up: scoped source-only concept coverage, no new training labels."""
import pathlib as P,json,hashlib,re,unicodedata as U,collections
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=D/'i52-neural-gap-v1'
# Exact lexical anchors from actual I52 student gaps. Opposite concepts are controls,
# not claims of semantic equivalence or automatically generated negative labels.
CONCEPTS={
 'cat':('猫','ကြောင်'), 'wheat':('麦田|小麦','ဂျုံ'), 'rice':('稻田|水稻|大米','စပါး|ဆန်'),
 'laundry':('洗涤|洗衣','လျှော်ဖွပ်|အဝတ်လျှော်'), 'fingerprint':('指纹','လက်ဗွေ'),
 'megabyte':('兆字节|兆以内|[0-9]+\s*MB','မီဂါဘိုက်|[0-9]+\s*MB'),
 'range_hood':('抽油烟机','မီးခိုးစုပ်စက်'), 'vacuum':('吸尘器','ဖုန်စုပ်စက်'),
 'smoking':('吸烟|抽烟','ဆေးလိပ်သောက်'), 'alcohol':('饮酒|喝酒','အရက်သောက်')
}
def sha(b):return hashlib.sha256(b).hexdigest()
def lines(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return [json.loads(s) for s in b.splitlines()]
def read(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return json.loads(b)
def grams(s):
 s=''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
 return {s[i:i+3] for i in range(len(s)-2)} or {s}
def main():
 tr=lines(F/'train-lineage.jsonl','81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018')
 dev=lines(F/'dev-lineage.jsonl','d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0')
 nat=read(R/'r31-k64-small-v1/flores-zhmy200.json','2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')['rows']
 by={r['id']:r for r in tr};assert len(by)==2000
 pair=read(O/'result.json','1c35728430a85d15d99ede14a6f7ed78df1fb72c39452e42185e37e129279de2')
 selected=read(O/'selection.json','deecc46d5682bd5ec2b95419787fa9c85868b9bf91fa107e8a6bed95166f39dc')
 prot=dev+nat+pair['rows'];seen=set();pins={}
 for n,h in selected['prior_pins'].items():
  p=R/n;b=p.read_bytes();assert sha(b)==h,p;pins[n]=h
  if p.suffix=='.jsonl':
   rs=list(map(json.loads,b.splitlines()))
   if p.name=='runs.jsonl':seen.update(r['id'].split(':')[0] for r in rs)
   else:prot.extend(rs)
  else:
   x=json.loads(b);prot.extend(x.get('rows',[]) if isinstance(x,dict) else [])
 seen.update(r['id'] for r in pair['rows']);prot.extend(by[i] for i in seen if i in by)
 blocked={r[k] for r in prot if isinstance(r,dict) for k in ('id','article','group','source_id') if isinstance(r.get(k),str)}|seen
 gs=[grams(r['source']) for r in prot if isinstance(r,dict) and r.get('source')]
 records={};summary={}
 for name,patterns in CONCEPTS.items():
  records[name]={};summary[name]={}
  for d,pat in zip(('zh-my','my-zh'),patterns):
   # Source-only occurrence census; no automatic negative or label assignment.
   pool=[r for r in tr if r['direction']==d and re.search(pat,r['source'],re.I)]
   keep=[];groups=set()
   for r in sorted(pool,key=lambda r:sha(('I52-coverage:'+r['source_sha256']).encode())):
    if r['id'] in blocked or r['article'] in blocked or r['article'] in groups:continue
    g=grams(r['source']);near=max(len(g&q)/len(g|q) for q in gs)
    if near>=.8:continue
    assert sha(r['source'].encode())==r['source_sha256']
    keep.append(dict(id=r['id'],article=r['article'],domain=r['domain'],source=r['source'],max_prior_trigram=near))
    groups.add(r['article'])
   records[name][d]=keep;summary[name][d]={'all':len(pool),'eligible':len(keep),'domains':dict(collections.Counter(r['domain'] for r in keep))}
 p=O/'concept-coverage.json'
 with p.open('x') as f:json.dump(dict(status='SOURCE_ONLY_COVERAGE_NOT_LABEL_ADMISSION',summary=summary,rows=records,pins=pins,limits='Literal source term occurrences only, not semantic frequency or proof of source-correct targets. Exclude I52 and prior pinned exposures, protected groups/near-source overlap. Candidate rows may overlap across concept families. No fit/hold or GPU training admitted.'),f,ensure_ascii=False,sort_keys=True)
 print('COVERAGE',sha(p.read_bytes()),json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
