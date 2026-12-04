import pathlib as P,json,hashlib,collections as C,sys,argparse,re,unicodedata as U
from prepare_scale import sha,read,rows,index,write,save,need,digest,DIRECTIONS
from assemble_approved import atomic_files
def main(a):
 W=P.Path(a.work);A=W/'delivery-v3/candidates-v3';D=W/'focused-review-v1'
 man=read(A/'candidate-manifest.json');need(sha(A/'candidate-manifest.json')=='a70814c85f2bcbe03a9b6d9de41f046cd32b07eb2a43fba1cf66a3cdea160943','candidate manifest');atomic_files(man,A)
 fm=read(D/'review-manifest.json');need(sha(D/'review-manifest.json')=='5a7a6185322dcb436e401cda45abc77945dcc7daa89658c3d59b3d2abe525786','focused manifest');atomic_files(fm,D)
 data=index(rows(A/'train-candidates.jsonl')+rows(A/'dev-candidates.jsonl'));need(len(data)==4000,'4000')
 direct=index(rows(W/'focused-r2/combined-decisions.jsonl'));need(sha(W/'focused-r2/combined-decisions.jsonl')=='3222d6f7a53d537c952941109a5f2757df71d711aca795e93fede2a0d721fbe1','direct pin')
 keys={r['id']:r['mapping'] for n in ('prior-supported','new-zh-my','new-my-zh-reserve') for r in rows(D/(n+'-key.jsonl'))}
 prior={r['id']:r['prior_supported_labels'] for r in rows(D/'prior-supported-evidence.jsonl')}
 lp=W/'risk-lowpool.jsonl';hp=W/'risk-highpool.jsonl';tp=W/'risk-targeted80-reviewed.jsonl'
 need(sha(lp)=='06468dfce40ca17345c0cdd3287900158deda866a63673e022292a33db22ed1a' and sha(hp)=='7927bf5993587a7d8bb6daec2a8658084507ffa0920ba86264bbe474f6943665','pool pins')
 targets=index(rows(tp));need(len(targets)==80,'targeted 80');source80=index(rows(W/'risk-targeted80.jsonl'));need(sha(W/'risk-targeted80.jsonl')=='cfd8f4e9cea172cc044b7aa7c6f62c39c923f1012c6348abae60534f9eb217ac','targeted input')
 for i,x in targets.items():need(all(x[k]==source80[i][k] for k in source80[i]),'targeted exact')
 def N(s):return ''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
 def G(s):return [C.Counter(s[i:i+n] for i in range(len(s)-n+1)) for n in (1,2,3)]
 def sim(a,b):
  v=[2*(x&y).total()/(x.total()+y.total()) for x,y in zip(a,b) if x.total() and y.total()]
  return sum(v)/len(v) if v else 0.
 def recalc(r,t):
  z=r['candidates'][t];g=G(N(z['target']))
  return sorted([sim(g,G(N(c['target']))) for u,c in r['candidates'].items() if u!=t and c['input_ids'] is not None and c['total_tokens']<=512 and not c['reasons']],reverse=True)
 def risk_source(r):
  s=r['source'];risk=[]
  if r['domain'] in ('technical','entities'):risk.append('term_entity_domain')
  if re.search(r'\d|[一二两三四五六七八九十百千万亿零〇半几]+(?:元|块|角|分|点|时|日|天|月|年|周|斤|克|米|吨|度|次|人|个|家|份|件|倍|成|箱|袋|杯|瓶|公里|公斤|分钟|小时|%|％)|百分之|[A-Za-z]{2,}',s):risk.append('quantity_identifier')
  if re.search(r'不|没|无|未|别|仅|只|必须|禁止|如果|除非|否则|不得|不能|至少|至多|超过|低于|高于|မ[^\s]{1,12}(?:ဘူး|ပါ|ရ)|လျှင်|ဆိုရင်|မဟုတ်',s):risk.append('logic')
  if r['length_group'] in ('paragraph','long'):risk.append('long')
  return risk
 def logic_guard(s,t):
  sn=(bool(re.search(r'不|没|无|未|别|禁止|不得|不能',s)),bool(re.search(r'如果|除非|否则|只要|假如|若是|若|的话|前提|只有',s)),bool(re.search(r'必须|务必|一定要|不得|至少|至多|仅|只能',s)))
  tn=(bool(re.search(r'မ[^၊။,.\n]{0,40}(?:ဘူး|ပါ|ရ|မည်|နိုင်|လို|ဟုတ်|ထား|ဖြစ်|တော့|သေး)|မရှိ|မဟုတ်|မဖြစ်|မလုပ်|မသွား|မစား|မသောက်|မဝယ်|မေ့|ရှောင်|ကင်း|တားမြစ်',t)),bool(re.search(r'လျှင်|ရင်|ပါက|ခဲ့ပါက|ဆိုရင်|မဟုတ်ရင်|မှသာ|မှပဲ|မှ',t)),bool(re.search(r'ရမယ်|ရမည်|လိုအပ်|မဖြစ်မနေ|အနည်းဆုံး|အများဆုံး|သာ|ပဲ|ရပါ',t)))
  return all(not x or y for x,y in zip(sn,tn))
 out=[];counts=C.Counter();seen=set()
 for z in rows(lp)+rows(hp):
  i=z['id'];need(i not in seen,'unique pool');seen.add(i);r=data[i];t=z['teacher'];c=r['candidates'][t];need(c['input_ids'] is not None and c['total_tokens']<=512 and not c['reasons'] and not r['source_errors'],'structure')
  need(c['target_sha256']==digest(c['target']) and r['source_sha256']==digest(r['source']),'identity')
  tier=z['tier'];ev=None
  if i in direct:
   d=direct[i];need(d['verdict']=='ACCEPT' and keys[i][d['label']]['teacher']==t and d['target_sha256']==c['target_sha256'],'direct');ev={'kind':'DIRECT_DIAGNOSTIC','origin':'independent-r1 or builder-r2','decision':d}
  elif i in targets:
   d=targets[i];need(d['teacher']==t and d['target_sha256']==c['target_sha256'] and d['source_sha256']==r['source_sha256'],'targeted hash')
   if d['verdict']!='ACCEPT':continue
   ev={'kind':'DIRECT_TARGETED_RISK_DIAGNOSTIC','origin':'builder-targeted80','decision':d}
  elif tier in ('prior','consensus_lowrisk','logic_candidate'):
   ch=c['checks'];need(ch.get('direct_state') not in ('material','minor_or_uncertain') and not ch.get('self_review_note') and not [f for f in ch.get('flags',[]) if f!='numeral_notation_difference'],'candidate check')
   scores=recalc(r,t);need(len(scores)>=2,'supporting models')
   risk=risk_source(r);need(risk==z['risk'],'risk class')
   if tier=='prior':
    lab=next(k for k,v in keys[i].items() if v['teacher']==t);p=prior[i][lab];need(scores[1]>=.45-1e-10,'prior corroboration')
    if p['kind']=='HISTORICAL_LLM_SCREEN':
     v=p['assessment'];need(v['a']==4 and v['f']==2 and not v['e'] and v['uncertain'] is False,'prior strict')
    else:need(p['kind']=='DIRECT_DIAGNOSTIC','prior kind')
    ev={'kind':'PRIOR_STRICT_SEMANTIC_SCREEN_CORROBORATED','prior':p,'pair_scores':scores,'risk':risk,'limitations':'historical LLM or diagnostic evidence, not human gold'}
   else:
    need(scores[1]>=.65-1e-10 and not ch.get('flags') and not ch.get('previous_LLM_attention'),'strong corroboration')
    if tier=='consensus_lowrisk':need(not risk,'low risk')
    else:need(risk==['logic'] and r['direction']=='zh-my' and logic_guard(r['source'],c['target']),'logic guard')
    ev={'kind':'STRONG_MULTI_TEACHER_LOW_RISK' if tier=='consensus_lowrisk' else 'STRONG_MULTI_TEACHER_LOGIC_GUARDED','pair_scores':scores,'risk':risk,'limitations':'heuristic cross-support, not independent semantic gold; requires stratified direct audit'}
  if ev:
   out.append({'id':i,'source_sha256':r['source_sha256'],'teacher':t,'target_sha256':c['target_sha256'],'verdict':'ACCEPT','semantic_review':'PASS','evidence':{'policy':'OWNER_APPROVED_RISK_BASED_RESEARCH',**ev}})
   counts[(r['split'],r['direction'],ev['kind'])]+=1
 O=P.Path(a.output);O.mkdir(mode=0o700,exist_ok=False);write(O/'risk-review-decisions.jsonl',out);report={'status':'RISK_SCREEN_PROPOSED_RESEARCH_SELECTION_PENDING_STRATIFIED_AUDIT','owner_policy_receipt':'https://github.com/kaicreator-mm/mt-pruning-platform/issues/29#issuecomment-7415356960','candidate_manifest_sha256':sha(A/'candidate-manifest.json'),'focused_manifest_sha256':sha(D/'review-manifest.json'),'inputs':{p.name:sha(p) for p in (lp,hp,tp,W/'focused-r2/combined-decisions.jsonl')},'counts':[{'split':s,'direction':d,'kind':k,'rows':v} for (s,d,k),v in sorted(counts.items())],'decisions_sha256':sha(O/'risk-review-decisions.jsonl'),'limitations':'Owner-approved risk-based research, not independent per-row or native-human gold. Critical quantities, names, terms or conflicting logic require direct or prior explicit semantic evidence; logical cases without other risk markers use guarded high agreement and stratified audit. No final training admission from this script.'}
 save(O/'screen-summary.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--work',required=True);p.add_argument('--output',required=True);main(p.parse_args())
