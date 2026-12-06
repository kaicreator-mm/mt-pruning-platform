"""R33 N06 native prompt n-gram speculative decoding, exact output & resource gate.
One fixed practical setting, no weight change or parameter sweep.
"""
import hashlib,json,pathlib as P,re,sys,statistics as S
import r33_evidence_import as base
R=base.R;O=R/'r33-evidence-v1'/'n06-native-ngram-v1';RUN=R/'r33-n06-native-ngram-v1'
F='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
FLAGS=['--spec-type','ngram-simple','--spec-ngram-simple-size-n','3','--spec-ngram-simple-size-m','8','--spec-ngram-simple-min-hits','1']
def analyze():
 p=base.js(O/'eval-plan.json');assert p['rows']==32 and p['max_requests']==68 and p['run_root']==str(RUN)
 assert p['panel_sha256']=='8e88bb781a86d8d23b2d6f2271cf6999b39071b34cca408af02005aabad7f017'
 assert base.sha(P.Path(p['panel']))==p['panel_sha256']
 m={a['name']:a for a in p['models']};assert set(m)=={'plain','ngram'} and all(a['sha256']==F and a['bytes']==11294002976 for a in m.values())
 assert m['plain']['extra_args']==['--spec-type','none'] and m['ngram']['extra_args']==FLAGS
 for k in m['plain']:
  if k not in ('name','extra_args'):assert m['plain'][k]==m['ngram'][k],k
 c=base.js(RUN/'complete.json');assert c['requests']==68
 z=base.js(RUN/'result.json',c['result_sha256']);assert z['rows']==32
 panel=base.js(P.Path(p['panel']));by={a['id']:a for a in panel['rows']}
 data={};files={};draft={}
 for name in ('plain','ngram'):
  root=RUN/name;j=root/'runs.jsonl';assert base.sha(j)==z['metrics'][name]['journal_sha256']
  rows=list(map(json.loads,j.open()));assert len(rows)==34
  data[name]=rows;ds=[]
  for x in rows:
   assert x['model_sha256']==F and x['id'] in by
   q=root/x['request_directory']
   for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
    f=q/n;assert base.sha(f)==x[k];files[str(f.relative_to(R))]=x[k]
   req=base.js(q/'request.json');resp=base.js(q/'response.json')
   assert req['prompt']==by[x['id']]['prompt_ids'] and req['temperature']==0 and req['top_k']==1
   assert resp['tokens']==x['raw_tokens'] and resp['content'].strip()==x['text'].strip()
   # Server per-request snapshots may be cumulative; use final full server log
   # for exact acceptance totals. Preserve raw timing keys for inspection.
  log=root/'server.log';log_text=log.read_text(errors='replace')
  matches=re.findall(r'draft acceptance = [0-9.]+ \(\s*(\d+) accepted /\s*(\d+) generated\)',log_text)
  # The native implementation prints per completed slot. A zero count is not a
  # success claim; absence may mean no drafts or no log emission.
  draft[name]=dict(log_sha256=base.sha(log),printed_requests=len(matches),accepted=sum(int(a) for a,b in matches),generated=sum(int(b) for a,b in matches),timing_keys=sorted({k for x in rows for k in x['timings']}))
 a,b=data['plain'],data['ngram'];assert [(x['id'],x['repeat']) for x in a]==[(x['id'],x['repeat']) for x in b]
 pairs=[];exact=True
 for x,y in zip(a,b):
  f=RUN/'plain'/x['request_directory']/'request.json';g=RUN/'ngram'/y['request_directory']/'request.json';assert base.js(f)==base.js(g)
  same=x['raw_tokens']==y['raw_tokens'] and x['text']==y['text'] and x['finish']==y['finish']
  exact=exact and same
  pairs.append(dict(id=x['id'],direction=x['direction'],repeat=x['repeat'],exact=same,finish_plain=x['finish'],finish_ngram=y['finish'],wall_plain=x['wall_seconds'],wall_ngram=y['wall_seconds'],plain_tokens=len(x['raw_tokens']),ngram_tokens=len(y['raw_tokens'])))
 metrics=z['metrics'];speed=metrics['ngram']['decode_tok_s']/metrics['plain']['decode_tok_s']-1
 wall=1-metrics['ngram']['wall_seconds']/metrics['plain']['wall_seconds']
 unique=[x for x in pairs if not x['repeat']]
 # A single practical improvement threshold prevents declaring tiny timing noise a win.
 per_direction={}
 for d in ('zh-my','my-zh'):
  rows=[x for x in unique if x['direction']==d];assert len(rows)==16
  per_direction[d]=dict(exact=sum(x['exact'] for x in rows),rows=16,wall_reduction=1-sum(x['wall_ngram'] for x in rows)/sum(x['wall_plain'] for x in rows))
 admitted=exact and all(x['finish_plain']==x['finish_ngram']=='eos' for x in pairs) and wall>=.05 and speed>=.05 and all(x['wall_reduction']>=-.03 for x in per_direction.values()) and draft['ngram']['generated']>0
 result=dict(status='ACTUAL_N06_NATIVE_NGRAM_SPECULATIVE_SCREEN',admitted=admitted,exact_requests=sum(x['exact'] for x in pairs),requests=34,unique=32,decode_gain=speed,wall_reduction=wall,per_direction=per_direction,draft=draft,metrics=metrics,pairs=pairs,files=files,limits='One fixed N=3 M=8 min-hits=1 setting on frozen Fusion, historical dev32, same requests and greedy protocol. No quality improvement or global speed claim. Acceptance totals from final native server logs; measured request wall includes normal local request overhead, not network serving. Thresholds fixed before run.')
 print('RESULT',base.dump(O/'result.json',result),json.dumps({k:v for k,v in result.items() if k not in ('files','pairs')},ensure_ascii=False),flush=True)
if __name__=='__main__':analyze()
