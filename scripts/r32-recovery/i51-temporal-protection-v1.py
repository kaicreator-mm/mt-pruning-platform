"""I51: source-only coverage extension, bounded fresh zh-my paired trial."""
import pathlib as P,json,hashlib,unicodedata as U,sys,collections
from tokenizers import Tokenizer
from i51_temporal_protection import protect
from i50_literal_protection import protect as old_protect,restore
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=D/'i51-temporal-protection-v1';RUN=R/'r32-i51-temporal-protection-v1'
MODEL='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
def sha(b):return hashlib.sha256(b).hexdigest()
def rd(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return json.loads(b)
def lines(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return [json.loads(x) for x in b.splitlines()]
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def grams(s):
 s=''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
 return {s[i:i+3] for i in range(len(s)-2)} or {s}
def prepare():
 tr=lines(F/'train-lineage.jsonl','81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018');by={r['id']:r for r in tr};assert len(by)==2000
 dev=lines(F/'dev-lineage.jsonl','d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0')
 nat=rd(R/'r31-k64-small-v1/flores-zhmy200.json','2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')['rows']
 old=rd(D/'i50-literal-protection-v1/result.json','c32118d6d762c736cbb2ebdaa636cedf7dd6c20a088effe2d0ccc156c41cd5f8')
 oldrows={r['id']:r for r in old['rows']}
 tp=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json'
 assert sha(tp.read_bytes())=='ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7';tok=Tokenizer.from_file(str(tp))
 seen=set();pins={}
 for p in sorted(R.glob('r32-*/**/runs.jsonl')):
  b=p.read_bytes();pins[str(p.relative_to(R))]=sha(b);seen.update(r['id'].split(':')[0] for r in map(json.loads,b.splitlines()))
 prot=dev+nat+[by[i] for i in seen if i in by]+old['rows']
 gs=[grams(r['source']) for r in prot if r.get('source')];blocked={r[k] for r in prot for k in ('id','article','group','source_id') if isinstance(r.get(k),str)}
 anchor=['gemini-scale01-zh-my-'+i for i in ('000459','001655','000460')]
 picks=[(by[i],'exposed_anchor',None) for i in anchor];assert all(i in oldrows for i in anchor)
 census=collections.Counter()
 pool=sorted((r for r in tr if r['direction']=='zh-my'),key=lambda r:sha(('I51-source-v1:'+r['source_sha256']).encode()))
 domain=collections.Counter()
 for r in pool:
  s=r['source'];q,v,n=protect(s,'zh-my');prior,_=old_protect(s)
  if q==prior or not 1<=len(v)<=8:continue
  census['changed']+=1
  if r['id'] in seen or r['id'] in blocked or r['article'] in blocked or not 0<r['response_start']<=350:continue
  g=grams(s);j=max(len(g&x)/len(g|x) for x in gs)
  if j>=.8:continue
  census['eligible_before_domain_cap']+=1
  if len(picks)>=9 or domain[r['domain']]>=2:continue
  picks.append((r,'additional_source_only',j));gs.append(g);blocked.update((r['id'],r['article']));domain[r['domain']]+=1
 assert len(picks)==9,(len(picks),dict(census),dict(domain))
 rows=[];pairs=[]
 for r,scope,near in picks:
  s=r['source'];assert sha(s.encode())==r['source_sha256'] and sha(r['target'].encode())==r['target_sha256']
  q,v,n=protect(s,'zh-my');assert q!=old_protect(s)[0]
  p=r['input_ids'][:r['response_start']];full=tok.decode(p,skip_special_tokens=False)
  assert full.count(s)==1 and tok.encode(full,add_special_tokens=False).ids==p
  text=full.replace(s,q);ids=tok.encode(text,add_special_tokens=False).ids
  assert tok.decode(ids,skip_special_tokens=False)==text and len(ids)<=512 and ids!=p
  pairs.append(dict(id=r['id'],direction='zh-my',source=s,normalized=n,changed_source=q,values=v,reference=r['target'],scope=scope,max_prior_trigram=near,previous=oldrows.get(r['id'])))
  for arm,src,t in [('raw',s,p),('marked',q,ids)]:rows.append(dict(id=r['id']+':'+arm,direction='zh-my',source=src,reference=r['target'],prompt_ids=t))
 O.mkdir(mode=0o700);dump(O/'panel.json',dict(rows=rows,status='I51_EXPLORATORY_CHINESE_SOURCE_ONLY'));dump(O/'pairs.json',dict(rows=pairs,panel_sha256=sha((O/'panel.json').read_bytes()),prior_journal_pins=pins,census=dict(census),limits='3 exposed anchors, 6 additional TRAIN source-only cases with prior free-run ID and near-source exclusions. Not independent, no new Myanmar-source rule. No target used in input transform. No variant sweep.'))
 print('PREPARED',sha((O/'panel.json').read_bytes()),sha((O/'pairs.json').read_bytes()),dict(census))
def analyze():
 p=rd(O/'panel.json');pair=rd(O/'pairs.json');assert pair['panel_sha256']==sha((O/'panel.json').read_bytes())
 c=rd(RUN/'complete.json');result=rd(RUN/'result.json',c['result_sha256']);assert c['requests']==19 and result['rows']==18
 root=RUN/'fusion';j=root/'runs.jsonl';assert sha(j.read_bytes())==result['metrics']['fusion']['journal_sha256']
 by={r['id']:r for r in p['rows']};out={};files={}
 for r in lines(j):
  assert r['model_sha256']==MODEL;f=root/r['request_directory']
  for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
   a=f/n;assert sha(a.read_bytes())==r[k];files[str(a.relative_to(R))]=r[k]
  req=rd(f/'request.json');resp=rd(f/'response.json');assert req['prompt']==by[r['id']]['prompt_ids'] and resp['tokens']==r['raw_tokens'] and resp['content'].strip()==r['text'].strip()
  if r['repeat']:
   assert out[r['id']]['raw_tokens']==r['raw_tokens'] and out[r['id']]['text']==r['text'];continue
  assert r['id'] not in out;out[r['id']]=r
 assert len(files)==57 and set(out)==set(by)
 for r in pair['rows']:
  a,b=out[r['id']+':raw'],out[r['id']+':marked'];z=restore(b['text'],r['values'],'zh-my') if b['finish']=='eos' else None
  if r['previous']:assert a['text']==r['previous']['raw'] and a['finish']==r['previous']['raw_finish']
  r.update(raw=a['text'],marked=b['text'],raw_finish=a['finish'],marked_finish=b['finish'],guard_pass=z is not None,restored=z,selected=a['text'] if z is None else z)
 dump(O/'result.json',dict(rows=pair['rows'],files=files,eval_result_sha256=c['result_sha256'],status='I51_ACTUAL_EXPLORATORY_NOT_PROMOTED'))
 print('RESULT',sha((O/'result.json').read_bytes()),sum(r['guard_pass'] for r in pair['rows']),len(files))
if __name__=='__main__':{'prepare':prepare,'analyze':analyze}[sys.argv[1]]()
