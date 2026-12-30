from plan import *
from collections import Counter
import os
from transformers import AutoTokenizer
from tokenizers import Tokenizer
sys.path.insert(0,str(SRC.parents[1]))
from mtpruning.corpus import build_prompt
B=C/'r465-v1'
A=C/'r45-data-v1'
pool=A/'inbound/pools/train_zhmy_1p8b'
verify(A/'inbound/manifest.json','6125adc7d5b0f561d2422349e9ab44a5e8fc187abd3fe7bdb4700505495360a6')
verify(pool/'fit.jsonl','11cae73333b65d97550dc0998282347d49ca7f57aa6b18de5c3816814e6c4cd7')
verify(pool/'review.md','85d35bca864a655144293addbcfaeb48f6b283fe3818f87fd216d70878d74855')
verify(A/'mobile-dev.jsonl','c4de63043bf7d0a1e69139cc3e01bd9ea71faa6cd89de04b1e9066517988247f')
verify(PRE/'panel.jsonl','c3557b4f7fdbc7e90b77604ccabce573e4416b9a49f972d8cf0eeb0462100531')
verify(M/'tokenizer.json',read(PRE/'summary.json')['tokenizer_sha256'])
verify(B/'G08/tokenizer.json','9f42e30c2d8c2a9c4f01f38efa37eb4e8cc6fc58aad8354c3ff7585dcbf8f2cc')
verify(B/'eval46.py','7493adff591130ce093b3ddd4a0cf3c5260bd809d5b39901d77e1796b36c6b59')
for k in ['checkpoint.py','extra.py','eval46.py','compare.py']:shutil.copy(B/k,ROOT/k)
for k,ref in [('control.py','G01'),('adapt.py','G08')]:
 verify(B/k,read(B/ref/'pilot/plan.json')['trainer_sha256'])
 s=(B/k).read_text()
 a=s.index('                target=a.output');b=s.index('            should_pause',a)
 seg=s[a:b].replace('target','snapshot_dir').replace('model.save_pretrained(tmp,safe_serialization=True)',"""model.save_pretrained(tmp,safe_serialization=True,save_embedding_layers=False)
                save_file({'rows':new.detach().cpu()},str(tmp/'rows.safetensors'))""").replace('{"step":step+1','{"rows":digest(tmp/"rows.safetensors"),"step":step+1')
 (ROOT/k).write_text(s[:a]+seg+s[b:])
save(ROOT/'manifest.json',dict(test=False,inputs=read(C/'r467-v1/manifest.json')['inputs']))
raw=admitted(pool)
assert len(raw)==58050
tok=AutoTokenizer.from_pretrained(M,local_files_only=True)
ext=Tokenizer.from_file(str(B/'G08/tokenizer.json'))
blocked=set();families=set()
for x in lines(PRE/'panel.jsonl')+lines(A/'mobile-dev.jsonl'):
 families.add(x['semantic_family']);blocked.update([norm(x['source']),norm(x['reference'])])
seen=set();ids={d:[] for d in DIRS};hits={};skip=Counter();mono=set()
with open('original.jsonl','w') as f,open('expanded.jsonl','w') as g:
 for x in raw:
  d=x['direction'];i=x['id'];s=x['source'];t=x['reference']
  assert x['split']=='fit' and x['training_admitted'] is True and d in DIRS and x['family'] and i not in hits
  pair=(d,norm(s),norm(t))
  if x['family'] in families or blocked.intersection(pair[1:]) or not all(pair):skip['isolation']+=1;continue
  if pair in seen:skip['duplicate']+=1;continue
  a=tok.apply_chat_template([dict(role='user',content=build_prompt(*d.split('-'),s)[0])],tokenize=True,add_generation_prompt=True)
  if not isinstance(a,list):a=a['input_ids']
  b=tok.encode(t,add_special_tokens=False)
  assert 0<len(b)<512 and len(a)+len(b)<1024 and tok.eos_token_id not in b
  r=dict(id=i,direction=d,group=x['family'],split='fit',bucket=x['source_dataset'],prompt_ids=a,response_ids=b+[tok.eos_token_id])
  z=r.copy()
  for field in ['prompt_ids','response_ids']:
   u=r[field];txt=tok.decode(u,skip_special_tokens=False,clean_up_tokenization_spaces=False)
   v=ext.encode(txt,add_special_tokens=False).ids
   assert ext.decode(v,skip_special_tokens=False)==txt and [e for e in v if 120000<=e<120818]==[e for e in u if e>=120000]
   z[field]=v
  if len(z['response_ids'])>512 or len(z['response_ids'])+len(z['prompt_ids'])>1024:skip['length']+=1;continue
  print(json.dumps(r),file=f);print(json.dumps(z),file=g)
  seen.add(pair);ids[d].append(i);hits[i]=set(e for e in z['prompt_ids']+z['response_ids'] if e>=120818)
  mono.add(norm(s if d=='my-zh' else t))
  if len(hits)%10000==0:print('encoded',len(hits),flush=True)
for d in DIRS:
 random.Random('469'+d).shuffle(ids[d]);assert len(ids[d])>=16000
save(ROOT/'pool.json',dict(directions={d:len(ids[d]) for d in DIRS},excluded=dict(skip),distinct_normalized_my=len(mono),source=digest(pool/'fit.jsonl')))
print(read(ROOT/'pool.json'))
def schedule(size,boost):
 streams=[]
 for d in DIRS:
  pop=ids[d][:size];rng=random.Random('order'+d)
  n=16000 if size else (max(map(len,ids.values()))+7)//8*8
  st=[]
  freq=Counter(e for i in pop for e in hits[i])
  for epoch in range(2):
   if boost and epoch:
    weights=[1+min(3,sum(1 for e in hits[i] if freq[e]<50)) for i in pop]
    batch=rng.choices(pop,weights=weights,k=n)
   else:
    batch=pop+pop[:n-len(pop)];rng.shuffle(batch)
   st+=batch
  streams.append(st)
 return [streams[0][i:i+8]+streams[1][i:i+8] for i in range(0,len(st),8)]
for name in ['Q01','Q02','Q03','Q07','Q04','Q05']:
 ctrl=name in ['Q02','Q07'];ref=B/('G01' if ctrl else 'G08');j=ROOT/name;p=j/'pilot';p.mkdir(parents=True,exist_ok=True)
 trainer=ROOT/('control.py' if ctrl else 'adapt.py')
 t=read(ref/'pilot/plan.json')
 for k in ['config.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja','tokenizer.json','init.safetensors']:shutil.copy(ref/k,j/k)
 verify(j/'init.safetensors',t['init'])
 if name=='Q01':
  f=ref/'pilot'/(ARM+'.json');verify(f,t['arms'][ARM]['schedule_sha256']);batches=read(f)*3
  data=ref/'fit_tokens.jsonl';verify(data,t['tokens_sha256'])
 else:
  batches=schedule(16000 if name in ['Q02','Q03'] else None,name=='Q05')
  data=ROOT/('original.jsonl' if ctrl else 'expanded.jsonl')
 shutil.copy(data,j/'fit_tokens.jsonl')
 n=len(batches);counts=Counter(i for batch in batches for i in batch)
 save(j/'summary.json',dict(expanded=digest(j/'tokenizer.json'),tokenizer_sha256=digest(M/'tokenizer.json'),rows=len(counts),draws=n*16,distribution=dict(Counter(counts.values())),pool=digest(ROOT/'pool.json')))
 f=p/(ARM+'.json');save(f,batches)
 t['arms'][ARM].update(schedule_sha256=digest(f),pool_rows=len(counts),used_draws=n*16,scheduled_draws=n*16)
 t['settings'].update(steps=n,clip=4);t['experiment']['name']=name
 t.update(steps=n,joint_steps=n,snapshots=list(range(800,n,800)),trainer_sha256=digest(trainer),schedule_builder_sha256=digest(Path(__file__)),tokens_sha256=digest(j/'fit_tokens.jsonl'),prepared_summary_sha256=digest(j/'summary.json'))
 save(p/'plan.json',t)
 subprocess.run([sys.executable,trainer,'--prepared',j,'--plan',p,'--model',M,'--arm',ARM,'--output',p/'out'],check=True)
 subprocess.run([sys.executable,ROOT/'eval46.py',j,'check'],check=True)
 (j/'ready').write_text(digest(p/'plan.json'))
 print(name,n,len(counts),flush=True)
for a,b in [('Q02','Q03'),('Q07','Q04')]:
 assert digest(ROOT/a/'pilot'/(ARM+'.json'))==digest(ROOT/b/'pilot'/(ARM+'.json'))
(ROOT/'build.done').touch()
