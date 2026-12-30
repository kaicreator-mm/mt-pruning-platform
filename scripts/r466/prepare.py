"""Prepare R46.6 alongside the pinned V100 R46.5 cache. Does not launch GPU work."""
import subprocess,sys,shutil,json,hashlib,os
from pathlib import Path
src=Path.home()/'.cache/mt-pruning/r465-v1'
dst=src.parent/'r466-v1'
assert not dst.exists()
subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd=src,check=True)
dst.mkdir(mode=0o700)
os.chdir(dst)
sys.path.insert(0,str(dst))
for k in ['plan.py','train.py','checkpoint.py','compare.py','extra.py','eval46.py','worker.py','scoring.py','adapt.py','start.sh','cpu.sh','recover.py']:
 shutil.copyfile(src/k,k)
from plan import *
def patch(file,a,b):
 p=Path(file);s=p.read_text();assert a in s,a;p.write_text(s.replace(a,b))
def change(a,b):patch('adapt.py',a,b)
change("a.prepared.parent.parent/'r45-data-v1/jobs/D00/output/adapter/adapter_model.safetensors'","a.prepared.parent.parent/'r465-v1/G01/pilot/out/adapter/adapter_model.safetensors'")
change("plan['d00']","plan['teacher']")
change("    lora=list(params)",'''    lora=list(params)
    oldfile=a.prepared.parent.parent/'r465-v1/G01/fit_tokens.jsonl'
    assert digest(oldfile)==plan['old_fit'] and recipe['dropout']==0
    old={x['id']:x for x in map(json.loads,oldfile.read_text().splitlines())}
    assert rows.keys()==old.keys()
    for i,r in rows.items():
        assert old[i]['split']=='fit' and r['direction']==old[i]['direction']
        k='response_ids' if r['direction']=='my-zh' else 'prompt_ids'
        assert r[k]==old[i][k]
    # Stage experiments keep the checkpoint parameter set fixed. Frozen gradients are discarded.
    stage=plan['unlock']
    if not stage:
        for v in lora:v.requires_grad_(False)
        params=[]
        lora=[]
    attn=[v for k,v in target.items() if 'self_attn' in k]
    assert len(attn)==256
    def teach(part):
        vals=collate([old[r['id']] for r in part],tok.eos_token_id)
        t={k:torch.tensor(v,device='cuda') for k,v in vals.items()}
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            z=model(input_ids=t['input_ids'],attention_mask=t['attention_mask'],use_cache=False).logits
            mask=t['labels'][:,1:]!=-100
            return torch.softmax(z[:,:-1,:120818][mask].float(),dim=-1)
    def aligned(logits,labels,prob):
        y=labels[:,1:];mask=y!=-100
        z=logits[:,:-1,:][mask].float()
        logp=torch.log_softmax(z,dim=-1)
        assert prob.shape==logp[:,:120818].shape
        kl=torch.nn.functional.kl_div(logp[:,:120818],prob,reduction='none').sum(1)
        inv=(1.0/mask.sum(1).float()).unsqueeze(1).expand_as(mask)[mask]
        return (kl*inv).sum()/labels.shape[0]''')
change('init_scale=1024','init_scale=32,growth_interval=2000')
change('            totals =','''            # Identical first phase. In phase 2 use old segmentation on a rotating subset.
            if stage and step>=plan['only_rows'] and plan['replay']:
                share=[6,4,2,1][min(3,(step-plan['only_rows'])//200)]
                for d,group in by_direction.items():
                    by_direction[d]=[old[r['id']] if (j+step)%8<share else r for j,r in enumerate(group)]
            totals =''')
change('            loss_value = 0.0',"""            opt.param_groups[0]['lr']*=0.1 if stage and step>=plan['only_rows'] else 0.
            loss_value = 0.0
            kd_value=0.
            kd_on=plan['kd'] and step<plan['only_rows']""")
change('                    vals = collate(part',"""                    prob=teach(part) if kd_on and direction=='my-zh' else None
                    vals = collate(part""")
change('                    if not torch.isfinite(loss):',"""                    if prob is not None:
                        kl=aligned(logits,tensors['labels'],prob)*(weights[direction]*len(part)/len(group))
                        kd_value+=float(kl.detach())
                        loss=0.5*loss+0.5*kl
                        del kl,prob
                    if not torch.isfinite(loss):""")
change("            scaler.unscale_(opt)", """            elif stage:
                for k,v in target.items():
                    if 'self_attn' not in k:v.grad=None
            scaler.unscale_(opt)""")
change('if v.grad is not None]))','if v.grad is not None])) if any(v.grad is not None for v in lora) else new.new_zeros(())')
change('"step": step + 1, "rows_lr"', '"step": step + 1, "weighted_kl":kd_value,"kd_on":kd_on,"rows_lr"')
change("    assert any(not torch.equal(v.detach().cpu(),state[k]) for k,v in target.items() if 'lora_B' in k)", """    changed=[k for k,v in target.items() if not torch.equal(v.detach().cpu(),state[k])]
    assert bool(changed)==bool(stage) and all('self_attn' in k for k in changed)
    assert torch.equal(original.detach().cpu(),before)""")
change('receipt = {"rows_sha256"', 'receipt = {"changed_lora_tensors":len(changed),"rows_sha256"')
for k in ['start.sh','cpu.sh','recover.py']:
 patch(k,'r465','r466')
patch('worker.py','R465-','R466-')
patch('worker.py',"parent=C/'r464-tail-v1'","parent=C/'r465-v1'")
patch('worker.py',"after='D11'","after='G08'")
patch('worker.py',"while read(parent/'status.json')['phase']!='screen_finished':time.sleep(20)", """while not (parent/'G08/done.json').exists():
 if (parent/'G08/error.json').exists():raise SystemExit('G08 failed')
 time.sleep(10)
check(len(lines(parent/'G08/quick/inputs.jsonl'))==100,'G08 decode')
check(read(parent/'G08/pilot/out/receipt.json')['steps']==1600,'G08 training')""")
patch('worker.py'," if name=='G09':continue"," if (ROOT/name/'done.json').exists():continue")
patch('worker.py',"'G*/done.json'","'M*/done.json'")
patch('scoring.py',"controls=[] if name=='G01' else ['G01']","controls=['G01',t['source']]+({'M02':['M01'],'M04':['M03'],'M06':['M05']}.get(name,[]))")
patch('scoring.py',"baseline=ROOT/control/'quick'","baseline=(C/'r465-v1' if control.startswith('G') else ROOT)/control/'quick'")
patch('scoring.py',"G*/quick/vs-G01.json","M*/quick/vs-G01.json")
patch('scoring.py','len(pairs)==len(results)-1','len(pairs)==len(results)')
# Build is synchronous. No dormant builder or fallback to an earlier generation.
p=Path('recover.py');s=p.read_text();p.write_text(s[:s.index('if not (root/')]+"run('sha256sum','--quiet','-c','SHA256SUMS')\n"+s[s.index('import json'):])
Path('mt466-recover.service').write_text((Path.home()/'.config/systemd/user/mt465-recover.service').read_text().replace('465','466').replace('46.5','46.6'))
tasks={'M01':['G03',False,False,False],'M02':['G03',True,False,False],'M03':['G05',False,False,False],'M04':['G05',True,False,False],'M05':['G05',True,True,False],'M06':['G05',True,True,True]}
teacher='a7533e1df0981d12bacb0c83d31d7fb07264d7a8b5b15ce9bb42740764ecb8a6'
verify(src/'G01/pilot/out/adapter/adapter_model.safetensors',teacher)
oldfit=read(src/'G01/pilot/out/receipt.json')['tokens_sha256']
verify(src/'G01/fit_tokens.jsonl',oldfit)
save(ROOT/'manifest.json',dict(tasks=tasks,inputs=read(src/'manifest.json')['inputs'],teacher=teacher,test=False,after='G08 done'))
for name,(source,kd,unlock,replay) in tasks.items():
 j=ROOT/name;d=j/'pilot';d.mkdir(parents=True)
 f=src/source
 verify(f/'pilot/plan.json',read(f/'pilot/out/receipt.json')['plan_sha256'])
 t=read(f/'pilot/plan.json')
 for k in ['config.json','tokenizer_config.json','tokenizer.json','special_tokens_map.json','chat_template.jinja','init.safetensors','fit_tokens.jsonl','summary.json']:shutil.copyfile(f/k,j/k)
 verify(j/'init.safetensors',t['init'])
 sf=f/'pilot'/(ARM+'.json');verify(sf,t['arms'][ARM]['schedule_sha256'])
 steps=1600 if unlock else 800
 sched=read(sf)[:steps];save(d/sf.name,sched)
 t['arms'][ARM].update(schedule_sha256=digest(d/sf.name),used_draws=steps*16,scheduled_draws=steps*16,pool_rows=12800)
 t['settings'].update(steps=steps,clip=4)
 t.pop('d00',None)
 t.update(steps=steps,only_rows=800,joint_steps=steps-800,teacher=teacher,old_fit=oldfit,inherit=True,kd=kd,unlock=unlock,replay=replay,trainer_sha256=digest(ROOT/'adapt.py'),source=source)
 t['experiment'].update(name=name,inherit=True)
 save(d/'plan.json',t)
 subprocess.run([sys.executable,'-B','adapt.py','--prepared',j,'--plan',d,'--model',M,'--arm',ARM,'--output',d/'out'],check=True)
 subprocess.run([sys.executable,'-B','eval46.py',j,'check'],check=True)
 (j/'ready').write_text(digest(d/'plan.json'))
for f in ROOT.glob('*.py'):compile(f.read_text(),str(f),'exec')
with open('SHA256SUMS','w') as out:
 for pattern in ['*.py','*.sh','manifest.json','M*/ready','M*/pilot/*.json','mt466-recover.service']:
  for f in sorted(Path('.').glob(pattern)):print(digest(f),f,sep='  ',file=out)
print('PREPARED',flush=True)

