from plan import *
import os,fcntl,uuid,time,traceback
mode=sys.argv[1]
lock=open(ROOT/(mode+'.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ.update(HF_HOME=str(COM/'hf'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
parent=C/'r468-v1'
verify(L,'ed1b6bca890364f505855c3a6a63b516a1889e6c3483ce6fef720e133a2fc0a9')
verify(COM/'evaluate.py','9080bce58663e5c3e3ee29c71c8234060986ccbe040e26809ba572bc2022591b')
verify(ROOT/'eval46.py','7493adff591130ce093b3ddd4a0cf3c5260bd809d5b39901d77e1796b36c6b59')
verify(ROOT/'compare.py','9446e80aced248c8bb7481adf4eee820bd614b1ffc3d74636395be37ad5e9686')
def state(phase,**kw):save(ROOT/(mode+'-status.json'),dict(phase=phase,time=time.time(),**kw))
def lease(label,args):
 while True:
  cmd=[L,'run','--holder','mt45','--project','mt-pruning-platform','--batch','R469-'+label,'--kind','gpu','--max-minutes','175','--unit','mtstudio-job-'+uuid.uuid4().hex[:12],'--','/usr/bin/env','HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','TOKENIZERS_PARALLELISM=false','OMP_NUM_THREADS=2',sys.executable,'-Bu',*args]
  r=subprocess.run(cmd)
  if r.returncode==75:time.sleep(30);continue
  r.check_returncode();return
def train(j,t):
 d=j/'pilot';o=d/'out'
 args=[ROOT/('control.py' if not t['multiplier'] else 'adapt.py'),'--prepared',j,'--plan',d,'--model',M,'--arm',ARM,'--output',o,'--execute']
 while not (o/'receipt.json').exists():
  if shutil.disk_usage(ROOT).free<12*1024**3:raise RuntimeError('disk space')
  if o.exists() and not (o/'checkpoint.pt').exists():
   if (o/'steps.jsonl').exists() and len((o/'steps.jsonl').read_text().splitlines())>=100:raise RuntimeError('missing checkpoint')
   o.rename(d/('interrupted-'+uuid.uuid4().hex))
  (o/'paused').unlink(missing_ok=True)
  state('training',task=j.name,steps=t['steps'])
  lease(j.name,args+(['--resume'] if o.exists() else []))
  check((o/'receipt.json').exists() or (o/'paused').exists(),'training incomplete')
 r=read(o/'receipt.json')
 for key,path in [('rows',o/'rows.safetensors'),('adapter',o/'adapter/adapter_model.safetensors'),('config',o/'adapter/adapter_config.json'),('steps',o/'steps.jsonl'),('plan',d/'plan.json')]:verify(path,r[key+'_sha256'])
 check(r['steps']==len(lines(o/'steps.jsonl'))==t['steps'] and r['old_embedding_unchanged'],'receipt')
def checkpoint(j,k,t):
 if k==t['steps']:return j
 s=j/'pilot/out'/('step-'+str(k));meta=read(s/'binding.json')
 check(meta['step']==k and meta['plan']==digest(j/'pilot/plan.json'),'snapshot identity')
 q=j/('dev-'+str(k));o=q/'pilot/out';o.mkdir(parents=True,exist_ok=True)
 for f in ['tokenizer.json','summary.json','tokenizer_config.json','config.json','special_tokens_map.json','chat_template.jinja']:
  if not (q/f).exists():(q/f).symlink_to(j/f)
 for f,g in [('adapter',s),('rows.safetensors',s/'rows.safetensors')]:
  if not (o/f).exists():(o/f).symlink_to(g)
 verify(s/'adapter_config.json',meta['config'])
 save(o/'receipt.json',dict(rows_sha256=meta['rows'],adapter_sha256=meta['weights']))
 return q
def score(j,q,k):
 d=q/'quick';inp=d/'inputs.jsonl'
 check(len(lines(inp))==100 and all(r['translation'].strip() for r in lines(inp)),'invalid outputs')
 if not (d/'scores').exists():
  tmp=d/('score-'+uuid.uuid4().hex)
  subprocess.run([CP,COM/'evaluate.py','--input',inp,'--output',tmp,'--device','cpu','--batch-size','4'],check=True)
  tmp.rename(d/'scores')
 report={}
 for name in ['D00','G08']+{'Q03':['Q02'],'Q04':['Q07'],'Q05':['Q04']}.get(j.name,[]):
  b=ROOT/'refs'/name
  if name.startswith('Q'):
   b=ROOT/name/('dev-'+str(k))/'quick' if q!=j else ROOT/name/'quick'
   if not (b/'scores/scores.jsonl').exists():continue
  subprocess.run([CP,ROOT/'compare.py',d,b],check=True)
  report[name]=read(d/('vs-'+b.name+'.json'))['metrics']
 save(q/'scored.json',dict(step=k,inputs=digest(inp),scores=digest(d/'scores/scores.jsonl'),metrics=report))
def execute():
 state('waiting_for_dev900')
 while not all((parent/n/'inputs.jsonl').exists() for n in ['D00','G08','N06','G01']):time.sleep(30)
 failures=[]
 for name in read(ROOT/'queue.json')['automatic']:
  j=ROOT/name
  if (j/(mode+'.done')).exists():continue
  try:
   verify(j/'pilot/plan.json',(j/'ready').read_text().strip())
   t=read(j/'pilot/plan.json')
   if mode=='gpu':train(j,t)
   for k in t['snapshots']+[t['steps']]:
    if mode=='gpu':
     q=checkpoint(j,k,t)
     if not (q/'quick/inputs.jsonl').exists():
      state('decoding',task=name,step=k)
      lease(name+'-'+str(k),[ROOT/'eval46.py',q])
     check(len(lines(q/'quick/inputs.jsonl'))==100,'incomplete generation')
    else:
     q=j if k==t['steps'] else j/('dev-'+str(k))
     state('waiting_for_output',task=name,step=k)
     while not (q/'quick/inputs.jsonl').exists():
      if (j/'gpu.error').exists():raise RuntimeError('GPU failed')
      time.sleep(20)
     state('scoring',task=name,step=k)
     if not (q/'scored.json').exists():score(j,q,k)
   (j/(mode+'.done')).touch()
  except Exception:
   msg=traceback.format_exc();print(msg,flush=True);(j/(mode+'.error')).write_text(msg);failures.append(name)
 state('partial' if failures else 'automatic_complete',failed=failures)
if mode=='audit':
 if not (ROOT/'C07.json').exists():subprocess.run([sys.executable,ROOT/'audit.py'],check=True)
else:execute()
