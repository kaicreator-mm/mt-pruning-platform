"""Descriptive native-ID router score and retention census, fit-only diagnostic."""
import collections,json,statistics as st
import numpy as np
from compare_batch import O,read,sha,R
p=json.loads((O/'plan.json').read_text())
assert sha(O/'plan.json')=='03d84c00f4c15dd8f64f61dcd1a3f23f76924460e61c34a4d6825e88d97348c1'
rows={g['id']:g for g in p['rows']}
mask=json.loads((R/'r28-mask-design/out/mask-robust64.json').read_text());mask=mask.get('kept') or mask
import hashlib
assert hashlib.sha256(json.dumps(mask,sort_keys=True,separators=(',',':')).encode()).hexdigest()=='b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3'
pins=['75c31c55e036e3ae59ea1b16c82f54cf84910d2f760197436caefe9b2907a8ab','8bf8644cdf9afe2d80783ddbc2de48adebe62bbaff1e6e01f03d44564641c1c6','1c715ef4a92b9950671c193a7217334825c65527f2d4f08791c551355a94562c','53e87e333a87bcc7616d302f17ebbe60110ea8a261df474d580a9271973b6421']
groupmeans=collections.defaultdict(list); counts=collections.Counter(); total=0
for i,pin in enumerate(pins):
 d=O/f'fusion-disabled-{i:02}';f=d/'result.json';assert sha(f)==pin
 res=json.loads(f.read_text());q=p['batches'][i];assert res['observer_failures']==0 and [g['id'] for g in res['groups']]==q['rows']
 for j,k in enumerate(q['rows']):
  row=rows[k];start=len(row['prompt_ids']); seq=row['prompt_ids']+row['prefix']+[120025]; cells=collections.defaultdict(list)
  paths=[d/m/f'{j}-1.bin' for m in ('teacher','student')]
  for f in paths:assert sha(f)==res['files'][str(f.relative_to(O))]
  n=0
  for (pos,tl,t),(ps,sl,s) in zip(read(paths[0],row,128,1),read(paths[1],row,64,1),strict=True):
   assert pos==ps;n+=1;total+=1
   ph='prefill' if pos<start else 'decode'
   # Same diagnostic profile only. Last prompt endpoint predicts first response token.
   label='non_response'
   if pos>=start-1:
    y=seq[pos+1];a=int(tl.argmax())==y;b=int(sl.argmax())==y
    label='both_match' if a and b else 'teacher_only' if a else 'student_only' if b else 'neither'
   counts[row['direction'],ph,label]+=1
   for l in range(1,48):
    a=t[f'ffn_moe_probs_biased-{l}'];b=s[f'ffn_moe_probs_biased-{l}']
    ti=t[f'ffn_moe_topk-{l}'];si=s[f'ffn_moe_topk-{l}']
    assert len(a)==128 and len(b)==64 and np.all(ti==ti.astype(int)) and np.all(si==si.astype(int))
    ti=ti.astype(int);si=si.astype(int);assert len(set(ti))==len(set(si))==8 and min(ti)>=0 and max(ti)<128 and min(si)>=0 and max(si)<64
    # Score order must match actual selected set (ties allowed).
    aa=np.sort(a)[::-1];bb=np.sort(b)[::-1]
    assert np.min(a[ti])>=aa[7]-1e-6 and np.min(b[si])>=bb[7]-1e-6
    keep=set(mask[str(l)]);assert len(keep)==64
    removed=8-len(set(ti)&keep)
    mapped={mask[str(l)][x] for x in si}
    v=[removed,len(set(ti)&mapped),float(aa[7]-aa[8]),float(bb[3]-bb[4]),float(bb[5]-bb[6]),float(bb[7]-bb[8])]
    cells[ph,'all',l].append(v)
    if label!='non_response':cells[ph,label,l].append(v)
  assert n==res['groups'][j]['positions']
  for (ph,label,l),vals in cells.items():groupmeans[row['direction'],row['target_kind'],ph,label,l].append(np.mean(vals,axis=0).tolist())
assert total==2371
names=['teacher_removed_top8','mapped_overlap','teacher_margin8_9','student_margin4_5','student_margin6_7','student_margin8_9']
out=[]
for (dr,kind,ph,label,l),gs in sorted(groupmeans.items()):
 out.append(dict(direction=dr,target_kind=kind,phase=ph,outcome=label,layer=l,groups=len(gs),**dict(zip(names,np.mean(gs,axis=0).tolist()))))
report=dict(status='ACTUAL_FIT38_ROUTER_MARGIN_DIAGNOSTIC_ONLY',positions=total,route_layer_positions=total*47,source_pins=pins,outcome_counts=[dict(direction=d,phase=h,outcome=k,positions=v) for (d,h,k),v in sorted(counts.items())],cells=out,limits='Biased router scores not calibrated confidence. TopK score gaps are descriptive only. Removed experts and routing overlap do not establish causal utility; same diagnostic profile outcome, not native-off. Group-equal conditional means; different group coverage; no Top4/6 replay or new candidate policy.')
f=O/'fit38-router-margin-diagnostic.json'
with f.open('x') as h:json.dump(report,h,sort_keys=True,allow_nan=False)
print('SHA',sha(f),'SCRIPT',sha(O/'analyze_fit38_router_margins.py'),'POSITIONS',total,'LAYER_POSITIONS',total*47)
print('OUTCOMES',report['outcome_counts'])
for dr in ('zh-my','my-zh'):
 for kind in ('ALT_HUMAN_REFERENCE','LOCAL_K128_ALT_DISTILLATION'):
  cells=[x for x in out if x['direction']==dr and x['target_kind']==kind and x['phase']=='decode' and x['outcome']=='all']
  print(dr,kind,'REMOVED_TOP5',[(x['layer'],round(x['teacher_removed_top8'],4),round(x['mapped_overlap'],4)) for x in sorted(cells,key=lambda x:-x['teacher_removed_top8'])[:5]],'MARGIN',[(k,round(st.mean(x[k] for x in cells),6)) for k in names[2:]])
