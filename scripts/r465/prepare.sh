set -eu
cd "$HOME/.cache/mt-pruning"
mkdir r465-v1
cd r465-v1
(cd ../r464-v1 && sha256sum -c SHA256SUMS --quiet)
cat > SHA256SUMS <<'SOURCE'
58d1e5be30e3846eca19fd65cd9dc5a744074ac081527686e892c3cf17d304e3  adapt.py
8dbc1f37e7978669bf328cfa39ae58f1e769db2f3bf9d8559c64eb7c4960159f  checkpoint.py
745439fb7b4ed238caa7fcf27da3175242ce17ffd1896f90a8f3bd72165abb66  common.py
9446e80aced248c8bb7481adf4eee820bd614b1ffc3d74636395be37ad5e9686  compare.py
6cf17b653fa4d8ad7591e55f48e55740fc50bfc22c0fa7fa016f4a006b330848  control.py
7493adff591130ce093b3ddd4a0cf3c5260bd809d5b39901d77e1796b36c6b59  eval46.py
df1e5159ac95dbe2dbadc7011718caf320d8a90f9915de3e3745b286ff2b13e3  extra.py
e959d52e3bd68e68133940a01bd8d782bd0ca0ada102193c23acf675e40e5938  plan.py
64d34f4a890f9dc49e4def536eae39f39b86d27be3bce0326f3ca560509f7438  recover.py
2e02cc5e0fff90902efe2b2b8fb3445ea2442a8eca02c5ffd519c1ea19ec93d7  scoring.py
775b0289f4ced43a0ebf3d0ad337ded8ecd9a205f1bc45a8c6d6cb68b75983f4  train.py
55e053d5d46c7dcea895674f9ccc0b890e03ac2fa16315f24d113267c348ceb3  worker.py
449f9eb37d25389dfc175a57c7d1893c8fc3e19080cc6cd8b14f17812cc7da1d  cpu.sh
c906e1f57b44c7c2058cc0c05b234ef07d2b02614e2a0d85cfe27c48a0c0fb7c  start.sh
83f570614951f90dc12545549c852b91e6b4ff86fc4d61271b58da145987d0c0  manifest.json
e009c4ead40648ca7ce7890540c286ff131d50cb6e796b1dd67447345cb3f449  build465
f414e07aa38d74fe6af52a7b27a1dd4b9292947e9119573d2f1808cbb1fd51e4  construct
SOURCE
cp ../r464-v1/adapt.py adapt.py
cat > build465 <<'SOURCE'
from common import *
from safetensors import safe_open
from collections import defaultdict
import re
verify(M/'model.safetensors',MODEL_SHA)
with safe_open(str(M/'model.safetensors'),framework='pt',device='cpu') as h:emb=h.get_tensor('model.embed_tokens.weight')
obj=read(M/'tokenizer.json');v=obj['model']['vocab'];merges=obj['model']['merges']
for item in obj['added_tokens']:v[item['content']]=item['id']
assert len(v)==120818
freq=Counter()
for row in rows:
 key='response_ids' if row['direction']=='zh-my' else 'prompt_ids'
 for s in re.findall('[\u1000-\u109f]+',base.decode(row[key])):
  freq[s]+=1
seq={s:tuple(base.encode(s,add_special_tokens=False).ids) for s in freq}
idx=defaultdict(set);cnt=Counter()
def change(s,sign):
 a=seq[s]
 for p in zip(a,a[1:]):
  cnt[p]+=sign*freq[s]
  if sign==1:idx[p].add(s)
  else:idx[p].discard(s)
for s in seq:change(s,1)
names={i:k for k,i in v.items()}
parts={};trace=[]
for i in range(120818,120818+2048):
 while True:
  a,b=max(cnt,key=cnt.get);w=names[a]+names[b]
  assert cnt[a,b]>0
  if w not in v:break
  cnt[a,b]=-10**12
 trace.append([a,b,cnt[a,b]])
 v[w]=i;names[i]=w;merges.append([names[a],names[b]])
 parts[i]=parts.get(a,[a])+parts.get(b,[b])
 for s in list(idx[a,b]):
  change(s,-1);q=seq[s];u=[];k=0
  while k<len(q):
   if q[k:k+2]==(a,b):u.append(i);k+=2
   else:u.append(q[k]);k+=1
  seq[s]=tuple(u);change(s,1)
 n=len(trace)
 if n in (512,1024,2048):
  tok=Tokenizer.from_str(json.dumps(obj))
  save(ROOT/f'merges-{n}.json',trace)
  for name,(size,mode) in tasks.items():
   if size!=n or (ROOT/name/'ready').exists():continue
   added=mode=='added-mean'
   alt=Tokenizer.from_file(str(src/'tokenizer.json')) if added else tok
   vs=[]
   for x in range(120818,i+1):
    ids0=base.encode(alt.id_to_token(x),add_special_tokens=False).ids if added else parts[x]
    e=emb[ids0].float();m=e.mean(0)
    vs.append(torch.nn.functional.normalize(m,dim=0)*e.norm(dim=1).mean() if mode=='norm' else m)
   emit(name,alt,torch.stack(vs))
(ROOT/'build.done').touch()
SOURCE
cp ../r464-v1/checkpoint.py checkpoint.py
cat > common.py <<'SOURCE'
from plan import *
from tokenizers import Tokenizer
from collections import Counter
import torch
from safetensors.torch import save_file
src=C/'r464-tail-v1/D09'
prev=read(src.parent/'manifest.json')
verify(src/'pilot/plan.json',prev['plans']['D09'])
t=read(src/'pilot/plan.json')
sched=src/'pilot'/(ARM+'.json')
verify(sched,t['arms'][ARM]['schedule_sha256'])
ids=Counter(i for b in read(sched) for i in b)
f=C/'r45-data-v1/prepared/fit_tokens.jsonl'
verify(f,read(C/'r45-data-v1/jobs/D00/plan.json')['tokens_sha256'])
rows=[r for r in lines(f) if r['id'] in ids]
assert len(rows)==len(ids)==12800 and all(r['split']=='fit' for r in rows)
base=Tokenizer.from_file(str(M/'tokenizer.json'))
tasks={'G01':[0,'base'],'G03':[512,'mean'],'G04':[1024,'mean'],'G05':[1024,'norm'],'G08':[1024,'added-mean'],'G09':[2048,'mean']}
def emit(name,tok,vectors):
 j=ROOT/name;p=j/'pilot';p.mkdir(parents=True,exist_ok=True)
 for k in ['config.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja']:shutil.copy(M/k,j/k)
 tok.save(str(j/'tokenizer.json'))
 n,mode=tasks[name]
 assert tok.get_vocab_size()==120818+n and all(tok.token_to_id(k)==i for k,i in base.get_vocab().items())
 save_file({'rows':vectors},str(j/'init.safetensors'))
 shutil.copy(sched,p/sched.name)
 counts=Counter();total=0;old=0
 with (j/'fit_tokens.jsonl').open('w') as out:
  for row in rows:
   r=row.copy()
   for k in ['prompt_ids','response_ids']:
    a=r[k];s=base.decode(a,skip_special_tokens=False)
    b=tok.encode(s,add_special_tokens=False).ids if n else a
    assert tok.decode(b,skip_special_tokens=False)==s and [x for x in b if 120000<=x<120818]==[x for x in a if x>=120000]
    r[k]=b
   counts.update(i for i in r['response_ids'] if i>=120818)
   total+=len(r['response_ids']);old+=len(row['response_ids'])
   print(json.dumps(r),file=out)
 save(j/'summary.json',dict(tokenizer_sha256=digest(M/'tokenizer.json'),expanded=digest(j/'tokenizer.json'),response=total,original=old,unseen=n-len(counts),positive=sum(counts.values())))
 z=t.copy();z.update(source=mode,experiment=dict(name=name,extra=n,clip=4,inherit=False,multiplier=10 if n else 0,separate=False),multiplier=10 if n else 0,row_lr=.0005 if n else 0,init=digest(j/'init.safetensors'),tokens_sha256=digest(j/'fit_tokens.jsonl'),prepared_summary_sha256=digest(j/'summary.json'),trainer_sha256=digest(ROOT/'adapt.py'))
 save(p/'plan.json',z)
 subprocess.run([sys.executable,'-B','adapt.py','--prepared',j,'--plan',p,'--model',M,'--arm',ARM,'--output',p/'out'],check=True)
 subprocess.run([sys.executable,'-B','eval46.py',j,'check'],check=True)
 (j/'ready.tmp').write_text(digest(p/'plan.json'));(j/'ready.tmp').replace(j/'ready')
 print(name,read(j/'summary.json'),flush=True)
if __name__=='__main__':
 save(ROOT/'manifest.json',dict(tasks=tasks,inputs=prev['inputs'],test=False))
 emit('G01',base,torch.empty(0,2048))
SOURCE
cp ../r464-v1/compare.py compare.py
cat > construct <<'SOURCE'
set -eu
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=
exec "$HOME/venvs/mt-r39-dense-r1/bin/python" -Bu build465
SOURCE
cp ../r464-v1/adapt.py control.py
patch control.py <<'DELTA'
--- before
+++ after
@@ -176,7 +176,7 @@
     original=base.get_input_embeddings().weight
     before=original.detach().cpu().clone()
     init=load_file(str(a.prepared/'init.safetensors'))['rows']
-    new=attach(base,init)
+    assert init.shape==(0,2048);new=torch.nn.Parameter(init.to(original.device),requires_grad=False)
     lora=list(params)
     active=plan['multiplier']>0
     new.requires_grad_(active)
DELTA
cp ../r464-v1/cpu.sh cpu.sh
patch cpu.sh <<'DELTA'
--- before
+++ after
@@ -1,3 +1,3 @@
 set -eu
 name=$1;shift
-systemd-run --user --collect --unit=mtstudio-r464-$name --working-directory="$PWD" -p CPUQuota=180% -p MemoryMax=9G -p Nice=12 -p UMask=0077 -p StandardOutput="append:$PWD/$name.log" -p StandardError=inherit /usr/bin/env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false "$@"
+systemd-run --user --collect --unit=mtstudio-r465-$name --working-directory="$PWD" -p CPUQuota=180% -p MemoryMax=9G -p Nice=12 -p UMask=0077 -p StandardOutput="append:$PWD/$name.log" -p StandardError=inherit /usr/bin/env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false "$@"
DELTA
cp ../r464-v1/eval46.py eval46.py
cp ../r464-v1/extra.py extra.py
cat > manifest.json <<'SOURCE'
{
  "tasks": {
    "G01": [
      0,
      "base"
    ],
    "G03": [
      512,
      "mean"
    ],
    "G04": [
      1024,
      "mean"
    ],
    "G05": [
      1024,
      "norm"
    ],
    "G08": [
      1024,
      "added-mean"
    ],
    "G09": [
      2048,
      "mean"
    ]
  },
  "inputs": {
    "/home/cc/.cache/mt-pruning/r45-w25-quick-v1/quick.jsonl": "807a6f3ca72d6efa081cf2fb3d21a495f21692630032ef1846b49497dffae23c"
  },
  "test": false
}
SOURCE
cp ../r464-v1/plan.py plan.py
cat > recover.py <<'SOURCE'
from pathlib import Path
import subprocess as sp,sys,time,os
root=Path(__file__).resolve().parent
os.chdir(root)
def active(unit):
 return sp.check_output(['systemctl','--user','show',unit+'.service','-p','ActiveState','--value'],text=True).strip() in ('active','activating','deactivating')
def run(*args):sp.run(args,check=True)
if not (root/'G01/ready').exists():run(sys.executable,'-Bu','common.py')
run('sha256sum','--quiet','-c','SHA256SUMS')
if not (root/'build.done').exists() and not active('mt465-build'):
 run('systemd-run','--user','--collect','--unit=mt465-build','--working-directory='+str(root),'-p','CPUQuota=180%','-p','StandardOutput=append:'+str(root/'build.log'),'-p','StandardError=inherit','bash','construct')
import json
tasks=json.loads(Path('manifest.json').read_text())['tasks']
if not active('mtstudio-r465-gpu') and any(not Path(n,'done.json').exists() for n in tasks):
 run(sys.executable,'-c','import torch;torch.cuda.init()')
 for n in tasks:
  o=Path(n,'pilot/out')
  if o.is_dir() and not (o/'checkpoint.pt').exists() and not (o/'receipt.json').exists() and not Path(n,'done.json').exists():
   o.rename(o.with_name('before-first-save-'+str(time.time_ns())))
 run('bash','start.sh')
if not active('mtstudio-r465-scoring') and not Path('paired.json').exists():
 run('bash','cpu.sh','scoring',sys.executable,'-Bu','scoring.py')
SOURCE
cp ../r464-v1/scoring.py scoring.py
patch scoring.py <<'DELTA'
--- before
+++ after
@@ -44,7 +44,7 @@
    v=[r[k] for r in logs];stats[k]=dict(median=statistics.median(v),above2=sum(x>2 for x in v)/len(v))
   stats['mode']='separate' if t['separate'] else 'global'
   save(d/'gradients.json',stats)
-  controls=[] if name=='D01' else ['D01']
+  controls=[] if name=='G01' else ['G01']
   if name=='D06':controls+=['D02','D04']
   for control in controls:
    baseline=ROOT/control/'quick'
@@ -59,6 +59,6 @@
   traceback.print_exc()
   results[name]=dict(error=str(e))
  save(ROOT/'screen.json',results)
-pairs={p.parent.parent.name+'-'+p.stem[3:]:read(p)['metrics'] for p in ROOT.glob('D*/quick/vs-D0[1-6].json')}
+pairs={p.parent.parent.name+'-'+p.stem[3:]:read(p)['metrics'] for p in ROOT.glob('G*/quick/vs-G01.json')}
 save(ROOT/'paired.json',pairs)
-save(ROOT/'cpu-status.json',dict(phase='review' if len(pairs)==7 and all("error" not in v for v in results.values()) else 'partial',scope='Dev100',finished=time.time()))
+save(ROOT/'cpu-status.json',dict(phase='review' if len(pairs)==len(results)-1 and all("error" not in v for v in results.values()) else 'partial',scope='Dev100',finished=time.time()))
DELTA
cp ../r464-v1/start.sh start.sh
patch start.sh <<'DELTA'
--- before
+++ after
@@ -1,2 +1,2 @@
 set -eu
-systemd-run --user --collect --unit=mtstudio-r464-gpu --working-directory="$PWD" -p UMask=0077 -p StandardOutput="append:$PWD/gpu.log" -p StandardError=inherit /usr/bin/env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$HOME/venvs/mt-r39-dense-r1/bin/python" -Bu worker.py
+systemd-run --user --collect --unit=mtstudio-r465-gpu --working-directory="$PWD" -p UMask=0077 -p StandardOutput="append:$PWD/gpu.log" -p StandardError=inherit /usr/bin/env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$HOME/venvs/mt-r39-dense-r1/bin/python" -Bu worker.py
DELTA
cp ../r464-v1/train.py train.py
cp ../r464-v1/worker.py worker.py
patch worker.py <<'DELTA'
--- before
+++ after
@@ -11,31 +11,34 @@
   p.check_returncode();return
 def train(j,k):
  d=j/k;o=d/'out'
- args=[sys.executable,'-Bu',ROOT/('distill.py' if j.name=='A05' else 'adapt.py'),'--prepared',j,'--plan',d,'--model',M,'--arm',ARM,'--output',o,'--execute']
+ args=[sys.executable,'-Bu',ROOT/('control.py' if j.name=='G01' else 'adapt.py'),'--prepared',j,'--plan',d,'--model',M,'--arm',ARM,'--output',o,'--execute']
  while not (o/'receipt.json').exists():
   resume=o.exists()
   if resume:check((o/'checkpoint.pt').is_file(),'no valid checkpoint')
   (o/'paused').unlink(missing_ok=True)
-  lease('R464-'+j.name+'-'+k,args+(['--resume'] if resume else []))
+  lease('R465-'+j.name+'-'+k,args+(['--resume'] if resume else []))
   check((o/'paused').exists() or (o/'receipt.json').exists(),'incomplete')
  r=read(o/'receipt.json')
  for key,path in [('rows',o/'rows.safetensors'),('adapter',o/'adapter/adapter_model.safetensors'),('config',o/'adapter/adapter_config.json'),('steps',o/'steps.jsonl'),('plan',d/'plan.json')]:verify(path,r[key+'_sha256'])
  check(r['steps']==len(lines(o/'steps.jsonl'))==read(d/'plan.json')['steps'] and r['old_embedding_unchanged'],'invalid training receipt')
  print(k,r['seconds'],r['peak_mib'],flush=True)
 verify(L,'ed1b6bca890364f505855c3a6a63b516a1889e6c3483ce6fef720e133a2fc0a9')
-parent=C/'r463-long-v1'
-save(ROOT/'status.json',dict(phase='waiting_parent',after='F08',queued=time.time()))
+parent=C/'r464-tail-v1'
+save(ROOT/'status.json',dict(phase='waiting_parent',after='D11',queued=time.time()))
 while read(parent/'status.json')['phase']!='screen_finished':time.sleep(20)
 subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],check=True)
 for name in list(read(ROOT/'manifest.json')['tasks']):
  j=ROOT/name
+ while not (j/'ready').exists():
+  if (ROOT/'build.failed').exists():raise SystemExit('build failed')
+  time.sleep(10)
  try:
-  verify(j/'pilot/plan.json',read(ROOT/'manifest.json')['plans'][name])
+  verify(j/'pilot/plan.json',(j/'ready').read_text().strip())
   check((j/'pilot/plan.json').exists(),'missing plan')
   save(ROOT/'status.json',dict(task=name,phase='train',start=time.time()))
   train(j,'pilot')
   save(ROOT/'status.json',dict(task=name,phase='decode',start=time.time()))
-  if not (j/'quick/inputs.jsonl').exists():lease('R464-'+name+'-dev',[sys.executable,'-Bu',ROOT/'eval46.py',j])
+  if not (j/'quick/inputs.jsonl').exists():lease('R465-'+name+'-dev',[sys.executable,'-Bu',ROOT/'eval46.py',j])
   assert len(lines(j/'quick/inputs.jsonl'))==100
   (j/'error.json').unlink(missing_ok=True)
   save(j/'done.json',dict(end=time.time()))
@@ -44,4 +47,4 @@
   traceback.print_exc()
   j.mkdir(exist_ok=True)
   save(j/'error.json',dict(error=str(e),time=time.time()))
-save(ROOT/'status.json',dict(phase='screen_finished',completed=[x.parent.name for x in ROOT.glob('D0[1-6]*/done.json')]))
+save(ROOT/'status.json',dict(phase='screen_finished',completed=[x.parent.name for x in ROOT.glob('G*/done.json')]))
DELTA
printf '\n' >> recover.py
printf '\n' >> build465
sha256sum -c SHA256SUMS --quiet
# Owner cancelled G09. Remove it from both construction and dispatch.
sed -i "s/,'G09':\[2048,'mean'\]//" common.py
sed -i 's/120818+2048/120818+1024/;s/(512,1024,2048)/(512,1024)/' build465
sed -i "/^for name in list(read(ROOT/a\\ if name=='G09':continue" worker.py
python3 - <<'PY'
import json,pathlib
p=pathlib.Path('manifest.json')
z=json.loads(p.read_text())
z['cancelled']={'G09':z['tasks'].pop('G09')}
p.write_text(json.dumps(z,indent=2)+'\n')
PY
sha256sum *.py *.sh manifest.json build465 construct > SHA256SUMS
cat > mt465-recover.service <<'UNIT'
[Unit]
Description=Resume Hy-MT3 R46.5 matched tokenizer trials
StartLimitIntervalSec=0
[Service]
Type=oneshot
WorkingDirectory=%h/.cache/mt-pruning/r465-v1
ExecStart=%h/venvs/mt-r39-dense-r1/bin/python -Bu recover.py
Restart=on-failure
RestartSec=60
RemainAfterExit=yes
UMask=0077
[Install]
WantedBy=default.target
UNIT
echo 'Prepared only. Read the R46.5 research document before launch.'
