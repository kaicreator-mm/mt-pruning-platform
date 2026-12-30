from plan import *
import time,statistics
from collections import Counter
from tokenizers import Tokenizer
p=C/'r468-v1'
b=C/'r465-v1/G08'
tok=Tokenizer.from_file(str(b/'tokenizer.json'))
fit=lines(b/'fit_tokens.jsonl')
while not (p/'blind.jsonl').exists():time.sleep(45)
scores={n:{x['id']:x['comet'] for x in lines(p/n/'scores/scores.jsonl')} for n in ('G08','N06','D00','G01')}
report={}
for d,k,side in [('my-zh','prompt_ids','source'),('zh-my','response_ids','reference')]:
 freq=Counter(i for r in fit if r['direction']==d for i in set(r[k]) if i>=120818)
 rows=[]
 for x in lines(p/'D00/inputs.jsonl'):
  if x['direction']!=d:continue
  z=[freq[i] for i in tok.encode(x[side],add_special_tokens=False).ids if i>=120818]
  rows.append((x['id'],min(z,default=10**9),x['domain'],len(x[side])))
 assert len(rows)==450
 for limit in [10,20,50,100]:
  for rare in [True,False]:
   a=[x for x in rows if (x[1]<limit)==rare]
   if not a:continue
   data=dict(n=len(a),mean_chars=statistics.mean(x[3] for x in a),domains=dict(Counter(x[2] for x in a)))
   for n in ['G08','N06']:
    for ref in ['D00','G01']:
     delta=[scores[n][x[0]]-scores[ref][x[0]] for x in a]
     data[n+'-'+ref]=dict(mean=statistics.mean(delta),loss_gt_005=sum(v<-.05 for v in delta))
   report[f'{d}-{limit}-{rare}']=data
save(ROOT/'C07.json',report)
