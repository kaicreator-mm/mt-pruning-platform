"""R46.7: matched G08 continuations, G01 teacher. Run on the existing V100 cache."""
from pathlib import Path
import sys,os,shutil,subprocess
c=Path.home()/'.cache/mt-pruning'
prev=c/'r466-v1';root=c/'r467-v1'
subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd=prev,check=True)
root.mkdir(mode=0o700);os.chdir(root);sys.path.insert(0,str(root))
for p in prev.iterdir():
 if p.suffix in ('.py','.sh','.service'):
  shutil.copyfile(p,p.name.replace('466','467'))
from plan import *
def patch(f,a,b):
 p=Path(f);s=p.read_text();assert a in s,a;p.write_text(s.replace(a,b))
for f in ['cpu.sh','start.sh','recover.py','mt467-recover.service']:
 patch(f,'r466','r467')
patch('mt467-recover.service','46.6','46.7')
patch('worker.py','R466-','R467-')
patch('worker.py',"parent=C/'r465-v1'","parent=C/'r466-tail-v1'")
p=Path('worker.py');w=p.read_text()
w=w[:w.index("save(ROOT/'status.json'")]+'''save(ROOT/'status.json',dict(phase='waiting_parent',after='M08 terminal',queued=time.time()))
while not (parent/'status.json').exists() or read(parent/'status.json')['phase']!='screen_finished':time.sleep(10)
check(all((parent/n/'done.json').exists() or (parent/n/'error.json').exists() for n in ['M07','M08']),'parent not terminal')
'''+w[w.index("subprocess.run(['sha256sum'"):]
p.write_text(w.replace("M*/done","N*/done"))
p=Path('scoring.py');s=p.read_text()
s=s[:s.index('  controls=')]+"""  controls=['G01','G08']+t['contrasts']
"""+s[s.index('  for control in controls:'):]
s=s.replace("if (baseline/'scores/scores.jsonl').exists():","if (baseline/'scores/scores.jsonl').exists():").replace("M*/quick/vs-G01","N*/quick/vs-G01")
p.write_text(s)
p=Path('adapt.py');s=p.read_text().replace("r465-v1/G01/pilot/out/adapter","r465-v1/G08/pilot/out/adapter").replace("digest(adapter)==plan['teacher']","digest(adapter)==plan['initial_adapter']").replace("D00 initial","G08 initial")
s=s[:s.index('    def teach(part):')]+'''    # Both tokenizations share the same Chinese labels. Match the states predicting those labels.
    import random
    layers=(8,16,24,32)
    if plan['align']:
        a0=a.prepared.parent.parent/'r465-v1/G01/pilot/out/adapter/adapter_model.safetensors'
        assert digest(a0)==plan['teacher']
        ref=load_file(str(a0))
        teacher={k:ref['base_model.model.model.'+k.replace('.default.weight','.weight')].to(v.device) for k,v in base.model.named_parameters() if 'lora_' in k}
        assert len(teacher)==448
        del ref
    def teach(part):
        vals=collate([old[r['id']] for r in part],tok.eos_token_id)
        t={k:torch.tensor(v,device=original.device) for k,v in vals.items()}
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            z=torch.func.functional_call(base.model,teacher,(),dict(input_ids=t['input_ids'],attention_mask=t['attention_mask'],output_hidden_states=True,use_cache=False,return_dict=True))
            mask=t['labels'][:,1:]!=-100
            return [z.hidden_states[i][:,:-1][mask].float() for i in layers]
    def aligned(states,labels,targets):
        mask=labels[:,1:]!=-100
        inv=(1./mask.sum(1).float()).unsqueeze(1).expand_as(mask)[mask]
        costs=[]
        for i,tgt in zip(layers,targets,strict=True):
            h=states[i][:,:-1][mask].float()
            assert h.shape==tgt.shape
            costs.append(((1-torch.nn.functional.cosine_similarity(h,tgt))*inv).sum()/labels.shape[0])
        return torch.stack(costs).mean()
''' +s[s.index("    active=plan['multiplier']"):]
s=s[:s.index('            # Identical first phase')]+'''            share=plan['shares'][step]
            for d,group in by_direction.items():
                chosen=random.Random(46700+step*2+directions.index(d)).sample(range(8),share)
                by_direction[d]=[old[r['id']] if j in chosen else r for j,r in enumerate(group)]
''' +s[s.index('            totals ='):]
s=s.replace("kd_on=plan['kd'] and step<plan['only_rows']","kd_on=plan['align']")
s=s.replace('logits = model(input_ids=tensors["input_ids"], attention_mask=tensors["attention_mask"], use_cache=False).logits','out = model(input_ids=tensors["input_ids"], attention_mask=tensors["attention_mask"], use_cache=False,output_hidden_states=prob is not None,return_dict=True)\n                        logits=out.logits')
s=s.replace('kl=aligned(logits,','kl=aligned(out.hidden_states,').replace('loss=0.5*loss+0.5*kl','loss=loss+plan["align_coef"]*kl').replace('del logits, loss, tensors','del logits, loss, tensors, out').replace('"weighted_kl":kd_value,"kd_on":kd_on','"old_per_direction":share,"hidden_cost":kd_value,"aligned":kd_on')
p.write_text(s)
f=c/'r465-v1/G08';o=f/'pilot/out'
verify(f/'pilot/plan.json',read(o/'receipt.json')['plan_sha256'])
ad='31e285ac0cc0c8182965802888395cb694dfd5bed2ea1a44cc67c21b9a1fbcd8'
init='068b8af15113ab24f8a5d55d02d4306d586b08f6c94df0c69d597f7d25b3b2a0'
verify(o/'adapter/adapter_model.safetensors',ad);verify(o/'rows.safetensors',init)
teacher=read(prev/'manifest.json')['teacher']
verify(c/'r465-v1/G01/pilot/out/adapter/adapter_model.safetensors',teacher)
fixed=[3,3,3,4]*200;down=[6]*200+[4]*200+[2]*200+[1]*200
assert sum(fixed)==sum(down)==2600
tasks={'N01':('none',False,[]),'N02':('fixed',False,['N01']),'N03':('down',False,['N01','N02']),'N04':('none',True,['N01']),'N05':('fixed',True,['N02','N04']),'N06':('down',True,['N03','N04','N05'])}
save(ROOT/'manifest.json',dict(tasks=tasks,inputs=read(prev/'manifest.json')['inputs'],teacher=teacher,test=False,after='M08 terminal'))
for name,(mode,align,contrasts) in tasks.items():
 j=ROOT/name;d=j/'pilot';d.mkdir(parents=True)
 t=read(f/'pilot/plan.json')
 for k in ['config.json','tokenizer_config.json','tokenizer.json','special_tokens_map.json','chat_template.jinja','fit_tokens.jsonl','summary.json']:shutil.copyfile(f/k,j/k)
 shutil.copyfile(o/'rows.safetensors',j/'init.safetensors')
 sf=f/'pilot'/(ARM+'.json');verify(sf,t['arms'][ARM]['schedule_sha256'])
 sched=read(sf)[:800];assert len(set(i for b in sched for i in b))==12800
 save(d/sf.name,sched)
 t['arms'][ARM].update(schedule_sha256=digest(d/sf.name),used_draws=12800,scheduled_draws=12800,pool_rows=12800)
 t['settings'].update(steps=800,clip=4);t.pop('d00',None)
 t.update(steps=800,only_rows=0,joint_steps=800,teacher=teacher,initial_adapter=ad,init=init,old_fit=read(prev/'M01/pilot/plan.json')['old_fit'],unlock=True,replay=mode,shares={'none':[0]*800,'fixed':fixed,'down':down}[mode],align=align,align_coef=1. if align else 0.,contrasts=contrasts,trainer_sha256=digest(ROOT/'adapt.py'),source='G08',inherit=True,multiplier=1,row_lr=5e-5)
 t['experiment'].update(name=name,inherit=True,multiplier=1)
 save(d/'plan.json',t)
 subprocess.run([sys.executable,'-B','adapt.py','--prepared',j,'--plan',d,'--model',M,'--arm',ARM,'--output',d/'out'],check=True)
 subprocess.run([sys.executable,'-B','eval46.py',j,'check'],check=True)
 (j/'ready').write_text(digest(d/'plan.json'))
for f in ROOT.glob('*.py'):compile(f.read_text(),str(f),'exec')
with open('SHA256SUMS','w') as out:
 for pattern in ['*.py','*.sh','manifest.json','N*/ready','N*/pilot/*.json','mt467-recover.service']:
  for f in sorted(Path('.').glob(pattern)):print(digest(f),f,sep='  ',file=out)
print('PREPARED')

