"""Bounded existing R37 K64 direct/donor artifact contrast on the already executed authored panel.
No fit, new model training, protected panel, or promotion. Reuses existing K64/K128 results.
"""
import pathlib,json,hashlib,subprocess,os,datetime,time,sys
R=pathlib.Path('/home/cc/.cache/mt-pruning')
OUT=pathlib.Path(__file__).resolve().parent
RUN='r38r4-native-r37-k64-20261214-v1'
HOLDER='mt-r38r4-native-r37-k64'
UNIT='el03-r38-r4-native-k96-capacity-v1.service'
LEASE=pathlib.Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LD=pathlib.Path('/home/cc/.cache/v100-shared-lease')
EPY=pathlib.Path('/home/cc/miniconda3/envs/mt-pruning/bin/python')
V=R/'r30-k64-distill-v2'
PINS={LEASE:'94d860a07defdbc509018b231def86be58ec115deacfda0503ec7d4bf59442e3',V/'make-eval-plan.py':'565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af',V/'evaluate-models.py':'e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522',R/'r29-alt-pilot-v1/delivery/native156-plan.json':'67a5e17f30858d609ff579b28d8ad86449acdac6f466dd70cd75718d9801c792'}
PANELS=[('native-numeral','a290e648a2e50831b3e41a636faea9e580f2e0a27656e5df1781b51b8209edd2','34dcf8e67b441d6049b6a1b7c1d198089d139bba9af961b48a38d7c0668a45cc'),('native-longtext','56702767fea9c3d6d0129ba89d67d6f943b46fa881e66fefb9803849e4d6295f','dc325ded352bc33299f18c8ad272011907b4f6be709b1fbea46e066c7043261c')]
MODELS={'K64_R37_DIRECT':(R/'r37-d03-donor-migration-v1/direct/k64-r37.gguf',11294002976),'K64_R37_DONOR':(R/'r37-d03-donor-migration-v1/donor/k64-r37.gguf',11294002976)}
def need(x,m):
 if not x:raise RuntimeError(m)
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def check():
 for p,h in PINS.items():need(sha(p)==h,'asset drift '+str(p))
 for p,n in MODELS.values():need(p.stat().st_size==n,'model size')
def old_results():
 rows=[]
 for name,h,rh in PANELS:
  c=R/f'r38r4-{name}-controller-20261214-v3';r=R/f'r38r4-{name}-20261214-v3'
  need(sha(c/'panel.json')==h,'old panel drift')
  need(read(c/'terminal.json')['status']=='DEVELOPMENT_DIAGNOSTIC_TERMINAL','old terminal')
  need(sha(r/'result.json')==rh and read(r/'complete.json')['requests']==12,'old result drift')
  rows.extend(read(c/'panel.json')['rows'])
 need(len(rows)==8 and len({x['id'] for x in rows})==8,'panel identity')
 return rows
def stage():
 check();rows=old_results()
 dump(OUT/'panel.json',dict(scope='REUSED_AUTHORED_DEVELOPMENT_NATIVE_CAPACITY_NOT_FIT',rows=rows))
 args=[str(EPY),'-I','-B',str(V/'make-eval-plan.py'),str(OUT/'plan.json'),RUN,str(OUT/'panel.json'),'--note','R38-R4 existing R37 direct and donor K64 model artifacts versus previously completed K128/K64 on exact reused eight authored prompts; candidate comparison, not isolated training or expert-count causal test, no fit or promotion.']
 for k,(p,n) in MODELS.items():args+=['--model',f'{k}={p},n_cpu_moe=14']
 subprocess.run(args,check=True)
 p=read(OUT/'plan.json');need(p['rows']==8 and p['max_requests']==20 and p['panel_sha256']==sha(OUT/'panel.json'),'plan')
 need(len({m['sha256'] for m in p['models']})==2,'duplicate candidates')
 need(not ({m['sha256'] for m in p['models']}&{'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170','b0bcd20f43f76cf4a7a54cc55148413f4962c001508d2209e6d4968409ac4731','de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d'}),'already evaluated artifact')
 for m in p['models']:
  path,n=MODELS[m['name']];need(m['path']==str(path) and m['bytes']==n and m['n_cpu_moe']==14 and m['ctx']==2048,'model plan')
 dump(OUT/'preflight.json',dict(status='CPU_PREFLIGHT_PASS',panel_sha256=sha(OUT/'panel.json'),plan_sha256=sha(OUT/'plan.json'),requests=20,models=p['models'],previous_results=[x[2] for x in PANELS]))
 print((OUT/'preflight.json').read_text(),flush=True)
def worker():
 check();r=read(OUT/'preflight.json');need(sha(OUT/'plan.json')==r['plan_sha256'] and sha(OUT/'panel.json')==r['panel_sha256'],'plan drift')
 lease=read(LD/'lease.json');need(lease['holder']==HOLDER and lease['batch']==RUN and lease['unit']==RUN,'lease')
 subprocess.run([str(EPY),'-I','-B',str(V/'evaluate-models.py'),str(OUT/'plan.json'),r['plan_sha256']],check=True)
 done=read(R/RUN/'complete.json');need(done['requests']==20 and done['result_sha256']==sha(R/RUN/'result.json'),'result')
def status():return json.loads(subprocess.check_output([str(LEASE),'status'],text=True,timeout=15))
def ready(s):return s['lease'] is None and s['locks_all_free']==1 and s['gpu_used_mib']==0 and s['gpu_compute_apps']==0 and s['mt_procs']==0 and s['mt_active_units']=='' and s['free_bytes']>=12<<30 and s['load1']<6
def controller():
 check();old_results();need(not (R/RUN).exists() and RUN not in (LD/'history.ndjson').read_text(),'prior attempt')
 dump(OUT/'controller.json',dict(status='WAITING_RESOURCE',batch=RUN))
 end=time.monotonic()+36000
 while time.monotonic()<end:
  try:
   if ready(status()):break
  except (ValueError,KeyError,TypeError,subprocess.SubprocessError):pass
  time.sleep(20)
 else:
  dump(OUT/'terminal.json',dict(status='RESOURCE_DEFERRED_NO_WORKER'));return 0
 need(RUN not in (LD/'history.ndjson').read_text(),'prior batch')
 rc=subprocess.call([str(LEASE),'run','--holder',HOLDER,'--project','mt-pruning-platform','--batch',RUN,'--kind','gpu','--unit',RUN,'--max-minutes','60','--hold-akg-lock','--',str(EPY),'-B',str(pathlib.Path(__file__).resolve()),'worker'])
 ev=[json.loads(x) for x in (LD/'history.ndjson').read_text().splitlines() if RUN in x]
 a=[x for x in ev if x.get('event')=='acquire' and x.get('batch')==RUN and x.get('holder')==HOLDER];r=[x for x in ev if x.get('event')=='release' and x.get('batch')==RUN and x.get('holder')==HOLDER]
 ok=rc==0 and len(a)==len(r)==1 and r[0]['tree_terminated'] is True and r[0]['rc']==0 and (R/RUN/'complete.json').exists()
 dump(OUT/'terminal.json',dict(status='DEVELOPMENT_DIAGNOSTIC_TERMINAL' if ok else 'HOLD_NO_REPLAY',rc=rc,release=r[-1] if r else None))
 return 0 if ok else 4
if __name__=='__main__':
 os.umask(0o077)
 if sys.argv[1]=='stage':stage()
 elif sys.argv[1]=='worker':worker()
 elif sys.argv[1]=='controller':sys.exit(controller())
 else:raise SystemExit(64)
