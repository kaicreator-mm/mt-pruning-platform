"""Materialize the reviewed fit-only prospective technical positions before output."""
import hashlib,json,pathlib as P,sys
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def run(stage,out):
 c=json.loads((stage/'final-research-contract.json').read_text());d=json.loads((stage/'runtime-delta.json').read_text())
 rows=d['technical_panel']['rows'];assert len(rows)==4 and len({r['group'] for r in rows})==4
 want={r['source_id'].removeprefix('ALT:'):r for r in rows}
 R=P.Path.home()/'.cache/mt-pruning';data={}
 for file in ('r29-alt-scale-v1/train.tokens.jsonl','r30-distill-v3/data/train.jsonl'):
  for line in (R/file).open():
   x=json.loads(line)
   if x['id'] in want:data[x['id']]=x
 assert set(data)==set(want)
 out.mkdir(mode=0o700);summary=[];lines=['4']
 for i,r in enumerate(rows):
  x=data[r['source_id'].removeprefix('ALT:')];ids=x['input_ids'];n=len(ids);st=x['response_start']
  assert 0<st<n and n==r['tokens'] and hashlib.sha256(canon(ids)).hexdigest()==r['token_record_sha256']
  assert x['direction']==r['direction'] and 'ALT_ARTICLE:'+x['article']==r['group']
  assert any(z['role']=='fit' and all(z[k]==v for k,v in r.items() if k!='kind') for z in c['rows'])
  positions=sorted(set(range(((n-1)//32)*32,n))|{st-1,st-1+(n-st-1)//2,n-1}|set(range(n-4,n)))
  summary.append(dict(r,response_start=st,positions=positions,rewind_positions=list(range(n-4,n)),chunk_sizes=[min(32,n-j) for j in range(0,n,32)],token_batches=n))
  lines.append(' '.join(map(str,[i,n,len(positions),*positions,*ids])))
 (out/'inputs.txt').write_text('\n'.join(lines)+'\n')
 plan={'status':'FROZEN_PROSPECTIVE_PANEL_NO_OUTPUT','delta_sha256':sha(stage/'runtime-delta.json'),'a01_sha256':sha(stage/'final-research-contract.json'),'input_sha256':sha(out/'inputs.txt'),'rows':summary,'schedule':{'context':2048,'batch':32,'ubatch':32,'topk':8,'chunk':32,'token':1,'greedy_argmax':'first maximum in vocabulary order','denominator':'FP64 max norm, near-zero nonidentity HOLD'},'new_model_requests':0}
 (out/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
 print('FROZEN',len(rows),sum(len(r['positions']) for r in summary),sha(out/'plan.json'))
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
