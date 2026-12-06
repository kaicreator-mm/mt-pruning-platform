"""I50 actual paired free translation: literal-marker protection vs raw input."""
import pathlib as P,json,hashlib,unicodedata as U,sys
from tokenizers import Tokenizer
from i50_literal_protection import protect,restore
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=D/'i50-literal-protection-v1';RUN=R/'r32-i50-literal-protection-v1'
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
 old=rd(D/'i49-ordinary-screen-v2/panel.json','ff394aa4640a65b79a090f26f894ee2da6a494549668d007d0db60307217f0e0')['rows']
 tp=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json'
 assert sha(tp.read_bytes())=='ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7';tok=Tokenizer.from_file(str(tp))
 protected=dev+nat+old
 gs=[grams(r['source']) for r in protected]; blocked={r[k] for r in protected for k in ('id','article','group','source_id') if isinstance(r.get(k),str)}
 seen=set()
 for p in sorted(R.glob('r32-*/**/runs.jsonl')):
  seen.update(r['id'].split(':')[0] for r in lines(p))
 picked=[(by[r['id']],'I49_exposed_anchor',None) for r in old if r['stratum']=='number']
 assert len(picked)==4
 for d in ('zh-my','my-zh'):
  pool=sorted((r for r in tr if r['direction']==d),key=lambda r:(r['id'] in seen,sha(('I50-fixed:'+r['source_sha256']).encode())))
  n=0
  for r in pool:
   if r['id'] in blocked or r['article'] in blocked or not 0<r['response_start']<=350:continue
   _,v=protect(r['source'])
   if not 1<=len(v)<=6:continue
   g=grams(r['source']);j=max(len(g&q)/len(g|q) for q in gs)
   if j>=.8:continue
   picked.append((r,'additional_source_only',j));blocked.update((r['id'],r['article']));gs.append(g);n+=1
   if n==4:break
  assert n==4,(d,n)
 rows=[];pairs=[]
 for r,scope,near in picked:
  s=r['source'];assert sha(s.encode())==r['source_sha256'] and sha(r['target'].encode())==r['target_sha256']
  changed,values=protect(s);assert values and changed!=s
  p=r['input_ids'][:r['response_start']];full=tok.decode(p,skip_special_tokens=False)
  assert full.count(s)==1 and tok.encode(full,add_special_tokens=False).ids==p
  text=full.replace(s,changed);q=tok.encode(text,add_special_tokens=False).ids
  assert tok.decode(q,skip_special_tokens=False)==text and len(q)<=512 and q!=p
  pairs.append(dict(id=r['id'],direction=r['direction'],source=s,changed_source=changed,values=values,reference=r['target'],scope=scope,prior_R32_run=r['id'] in seen,max_protected_trigram=near))
  for arm,src,ids in [('raw',s,p),('marked',changed,q)]:
   rows.append(dict(id=r['id']+':'+arm,direction=r['direction'],source=src,reference=r['target'],prompt_ids=ids))
 assert len(rows)==24
 O.mkdir(mode=0o700);dump(O/'panel.json',dict(rows=rows,status='EXPLORATORY_NOT_FORMAL'))
 dump(O/'pairs.json',dict(rows=pairs,panel_sha256=sha((O/'panel.json').read_bytes()),limits='Four exposed I49 anchors; eight source-only additional TRAIN rows, prefer no prior R32 run, not independent training/test split. No outputs used in additional selection. Policy requires every exact marker once in source order and EOS; otherwise raw fallback. Whole-sentence semantic review mandatory.'))
 print('PREPARED',sha((O/'panel.json').read_bytes()),sha((O/'pairs.json').read_bytes()))
def analyze():
 p=rd(O/'panel.json');pairs=rd(O/'pairs.json');assert pairs['panel_sha256']==sha((O/'panel.json').read_bytes())
 c=rd(RUN/'complete.json');result=rd(RUN/'result.json',c['result_sha256']);assert c['requests']==26 and result['rows']==24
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
 assert len(files)==78 and set(out)==set(by)
 for r in pairs['rows']:
  a,b=out[r['id']+':raw'],out[r['id']+':marked'];z=restore(b['text'],r['values'],r['direction']) if b['finish']=='eos' else None
  r.update(raw=a['text'],marked=b['text'],raw_finish=a['finish'],marked_finish=b['finish'],marker_guard_pass=z is not None,restored=z,selected=a['text'] if z is None else z)
 dump(O/'result.json',dict(rows=pairs['rows'],files=files,eval_result_sha256=c['result_sha256'],status='ACTUAL_MARKER_POLICY_DIAGNOSTIC_NOT_PROMOTED'))
 print('RESULT',sha((O/'result.json').read_bytes()),sum(r['marker_guard_pass'] for r in pairs['rows']),len(files))
 for r in pairs['rows']: print(json.dumps(r,ensure_ascii=False))
if __name__=='__main__':{'prepare':prepare,'analyze':analyze}[sys.argv[1]]()
