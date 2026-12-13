import pathlib,json,hashlib,statistics,collections,sacrebleu
from sacrebleu.metrics import CHRF
p=pathlib.Path('/home/cc/.cache/mt-pruning/r38r4-long-context-20261213-v1')
metric=CHRF(word_order=2)
rows=[]
for b in sorted(p.glob('b[0-9][0-9]')):
 for f in sorted(b.glob('*.result.json')):
  x=json.loads(f.read_text());r=dict(batch=b.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),**{k:x[k] for k in ('direction','arm','generated_tokens','eos','capped','seconds')})
  r['chrFpp']=metric.sentence_score(x['hypothesis'],[x['reference']]).score
  r['reference_eligible']=b.name!='b02' and x['eos'] and not x['capped']
  r['tokens_per_second']=x['generated_tokens']/x['seconds']
  rows.append(r)
groups=collections.defaultdict(list)
for r in rows:groups[r['batch'],r['direction']].append(r)
pairs=[]
for (b,d),rr in sorted(groups.items()):
 base=next((x for x in rr if x['arm']=='BASE'),None)
 if not base:continue
 for x in rr:
  if x is base:continue
  pairs.append(dict(batch=b,direction=d,arm=x['arm'],delta_chrFpp=x['chrFpp']-base['chrFpp'],eligible=base['reference_eligible'] and x['reference_eligible'],token_delta=x['generated_tokens']-base['generated_tokens'],seconds_delta=x['seconds']-base['seconds']))
print(json.dumps(dict(scope='EXISTING_DEVELOPMENT_OUTPUTS_CPU_METRIC_AUDIT',rows=rows,pairs=pairs,count=len(rows),eos=sum(r['eos'] for r in rows),capped=sum(r['capped'] for r in rows),eligible=sum(r['reference_eligible'] for r in rows),median_speed=statistics.median(r['tokens_per_second'] for r in rows),metric='sacrebleu CHRF(word_order=2) sentence scores',version=sacrebleu.__version__),ensure_ascii=False))
