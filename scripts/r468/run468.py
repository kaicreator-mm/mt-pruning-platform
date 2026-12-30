"""R46.8. Run prepare first. run starts local evaluation only."""
from pathlib import Path
import sys,os,json,subprocess,fcntl,time,uuid,collections,secrets
C=Path.home()/'.cache/mt-pruning'
R=C/'r468-v1'
P=C/'r467-v1'
sys.path.insert(0,str(P))
from plan import verify,digest,lines,read,save,check,M,L,COM,CP,SRC,PRE
D=C/'r45-w25-quick-v1'
tasks={
 'D00':('r45-data-v1/jobs/D00/output','b0dd122da13a376d0c31c71250e366fd3e17f83e3493478ba81c158ba7f3ba5d',''),
 'G08':('r465-v1/G08/pilot/out','31e285ac0cc0c8182965802888395cb694dfd5bed2ea1a44cc67c21b9a1fbcd8','068b8af15113ab24f8a5d55d02d4306d586b08f6c94df0c69d597f7d25b3b2a0'),
 'N06':('r467-v1/N06/pilot/out','7cb3665649a6abff06bb4b1e8c41fe0f4596b392818fa41699d1bca91f78a7a5','23b932225373eb64babe16a8b0222981d64da831e22b9441bfd7f80ed2499e83'),
 'G01':('r465-v1/G01/pilot/out','a7533e1df0981d12bacb0c83d31d7fb07264d7a8b5b15ce9bb42740764ecb8a6','')}
os.umask(0o077)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(COM/'hf'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
mode=sys.argv[1]
w=R/'dev900.jsonl'
def write(p,rows):
 t=p.with_suffix('.part')
 t.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows));t.replace(p)
def validate():
 for p,h in [(D/'mobile-dev.jsonl','c4de63043bf7d0a1e69139cc3e01bd9ea71faa6cd89de04b1e9066517988247f'),(D/'quick.jsonl','807a6f3ca72d6efa081cf2fb3d21a495f21692630032ef1846b49497dffae23c'),(P/'eval46.py','7493adff591130ce093b3ddd4a0cf3c5260bd809d5b39901d77e1796b36c6b59'),(P/'worker.py','d3e5f9a1de3787dff07467f214be91cd4d95da5670c965fc0f569f079d26d93e'),(P/'compare.py','9446e80aced248c8bb7481adf4eee820bd614b1ffc3d74636395be37ad5e9686'),(L,'ed1b6bca890364f505855c3a6a63b516a1889e6c3483ce6fef720e133a2fc0a9'),(COM/'evaluate.py','9080bce58663e5c3e3ee29c71c8234060986ccbe040e26809ba572bc2022591b'),(M/'tokenizer.json',read(PRE/'summary.json')['tokenizer_sha256'])]:verify(p,h)
 for name,(path,a,b) in tasks.items():
  o=C/path
  verify(o/'adapter/adapter_model.safetensors',a)
  if b:
   verify(o/'rows.safetensors',b)
   verify(o.parents[1]/'tokenizer.json',read(o.parents[1]/'summary.json')['expanded'])
def decode(name,dry):
 from transformers import AutoTokenizer,AutoModelForCausalLM
 from peft import PeftModel
 from safetensors.torch import load_file
 import torch
 sys.path.insert(0,str(SRC))
 from fresh_dev_eval import hf
 path,a,b=tasks[name];o=C/path;folder=R/name;folder.mkdir(exist_ok=True)
 r=dict(adapter_sha256=a,rows_sha256=b)
 base=AutoTokenizer.from_pretrained(M,local_files_only=True)
 tok=AutoTokenizer.from_pretrained(o.parents[1],local_files_only=True) if b else base
 rows=lines(w)
 # Reuse verified generation and checkpoint logic, replacing the Dev100 budget digest.
 template=(P/'eval46.py').read_text()
 setup=template[template.index('ps,budget,'):template.index('if len(sys.argv)>2:')]
 setup=setup.replace("if j.name!='A06':","if expanded:").replace("assert budget=="+setup.split("assert budget==")[1].splitlines()[0],"")
 ctx={**globals(),**locals(),'expanded':bool(b)}
 exec(setup,ctx)
 budgets=[p['budget'] for p in ctx['ps']]
 if dry:
  if name=='D00':save(R/'budgets.json',budgets)
  check(read(R/'budgets.json')==budgets,'budget drift')
  return
 check(read(R/'budgets.json')==budgets,'budget changed')
 code=template[template.index('net=AutoModel'):]
 if not b:code=code[:code.index('net.resize_token_embeddings')]+code[code.index('net=PeftModel'):]
 exec(code,ctx)
def score(name):
 d=R/name;inp=d/'inputs.jsonl';rows=lines(inp)
 check(len(rows)==900 and all(x['translation'].strip() and x['id']==y['token_record_sha256'] for x,y in zip(rows,lines(w),strict=True)),'invalid outputs')
 if not (d/'scores').exists():
  tmp=d/('score-'+uuid.uuid4().hex[:8])
  subprocess.run([CP,COM/'evaluate.py','--input',inp,'--output',tmp,'--device','cpu','--batch-size','4'],check=True)
  tmp.rename(d/'scores')
 check(len(lines(d/'scores/scores.jsonl'))==900,'missing scores')
 save(d/'scored.json',dict(inputs=digest(inp),scores=digest(d/'scores/scores.jsonl')))
def review():
 for a,b in [('G08','D00'),('N06','D00'),('N06','G08'),('G01','D00'),('G08','G01')]:
  subprocess.run([CP,P/'compare.py',R/a,R/b],check=True)
 data={n:lines(R/n/'inputs.jsonl') for n in tasks}
 reports={};blind=[];key=[]
 for n,rows in data.items():
  reports[n]={}
  for direction in ['my-zh','zh-my']:
   xs=[x for x in rows if x['direction']==direction]
   reports[n][direction]={k:sum(x[k] for x in xs) for k in ('seconds','generated','new_ids','capped')}
 for i,x in enumerate(data['D00']):
  order=list(tasks);secrets.SystemRandom().shuffle(order)
  blind.append(dict(index=i,source=x['source'],direction=x['direction'],reference=x['reference'],outputs=[data[n][i]['translation'] for n in order]))
  key.append(dict(index=i,id=x['id'],order=order))
 save(R/'timing.json',reports)
 if not (R/'blind.jsonl').exists():
  save(R/'private-key.json',key);write(R/'blind.jsonl',blind)
 save(R/'status.json',dict(phase='awaiting_blind_review',test=False))
if mode=='prepare':
 validate()
 check(not (R/'manifest.json').exists(),'already prepared')
 R.mkdir(exist_ok=True)
 q=lines(D/'quick.jsonl');f={x['semantic_family'] for x in q}
 rows=[x for x in lines(D/'mobile-dev.jsonl') if x['semantic_family'] not in f]
 check(collections.Counter(x['direction'] for x in rows)=={'my-zh':450,'zh-my':450},'split')
 for k in ['semantic_family','id','token_record_sha256']:check(len({x[k] for x in rows+q})==1000,k)
 write(w,rows)
 for n in tasks:decode(n,True)
 files=[w,R/'budgets.json',Path(__file__).resolve(),P/'plan.py',SRC/'fresh_dev_eval.py']+[C/v[0]/'adapter/adapter_config.json' for v in tasks.values()]
 save(R/'manifest.json',dict(tasks=tasks,inputs={str(p):digest(p) for p in files},test=False,auto_train=False,domains=dict(collections.Counter(x['domain'] for x in rows))))
 save(R/'status.json',dict(phase='prepared',gpu=list(tasks),rows=len(rows)))
 print(read(R/'status.json'),digest(w))
elif mode in ['run','gpu','cpu']:
 validate()
 for p,h in read(R/'manifest.json')['inputs'].items():verify(Path(p),h)
 if mode=='gpu':decode(sys.argv[2],False)
 elif mode=='cpu':score(sys.argv[2])
 else:
  lock=open(R/'run.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  src=(P/'worker.py').read_text()
  exec(src[src.index('def lease'):src.index('def train')])
  proc=None
  for n in tasks:
   d=R/n
   save(R/'status.json',dict(phase='evaluation',task=n,time=time.time()))
   if not (d/'inputs.jsonl').exists():lease('R468-'+n,[sys.executable,'-Bu',Path(__file__).resolve(),'gpu',n])
   if proc:check(proc.wait()==0,'scoring failed')
   proc=subprocess.Popen([sys.executable,'-Bu',Path(__file__).resolve(),'cpu',n])
  check(proc.wait()==0,'scoring failed')
  review()
else:raise SystemExit('prepare | run')
