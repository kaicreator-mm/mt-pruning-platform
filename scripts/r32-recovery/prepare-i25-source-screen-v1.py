"""I25 source-distinct recovery screening panel. No training admission."""
import pathlib as P,json,hashlib,unicodedata as U
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=D/'i25-source-screen-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def lines(p,h=None):
 if h:assert sha(p)==h,str(p)
 return list(map(json.loads,p.read_text().splitlines()))
def norm(s):return ''.join(c for c in U.normalize('NFKC',s).casefold() if not U.category(c).startswith(('P','Z','C')))
def grams(s):
 s=norm(s);return {s[i:i+3] for i in range(max(0,len(s)-2))} or {s}
groups={
 'zh-my':{'amount':['001357','000585','000359'],'time':['001051','000131','001378'],'actor':['001875','001641','001834'],'return':['000430','000756','001355']},
 'my-zh':{'amount':['000657','000753','000553'],'time':['000021','001547','000291'],'actor':['000556','001936','001634'],'return':['001738','000029','001191']}}
train=lines(F/'train-lineage.jsonl','81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018')
dev=lines(F/'dev-lineage.jsonl','d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0')
native=read(R/'r31-k64-small-v1/flores-zhmy200.json','2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')['rows']
assert len(train)==2000 and len(dev)==400 and len(native)==200
prior_files=['i01-source-target-v1/calibration.json','i01-source-target-v1/development.json','i10-retention-source-v1/panel.json','p0-risk-source-panel-v1/panel.json','ngram-fusion-structure-v1/plan.json','ngram-shadow-direction-decode-v1/plan.json','ngram-fact-numeric-holdout-v1/plan.json','ngram-student-rollout-v1/plan.json','student-prefix-v1/panel.json','boundary-fact-probe-v1/panel.json','boundary-recovery-v2/plan.json','i03-task-path-v1/plan.json','i14-cross-layer-new-source-v1/plan.json','ffn-loop-actual-v1/plan.json']
prior=[];pins={}
for n in prior_files:
 p=D/n;pins[n]=sha(p);prior+=read(p)['rows']
p=D/'i01-source-target-v1/train.jsonl';pins[str(p.relative_to(D))]=sha(p);prior+=lines(p,'255a56d11b1bee44b7fc015d682db530cd6e292f14f11a801cf706194b737472')
blocked={r.get(k) for r in prior+dev+native for k in ('id','group','article','source_id') if r.get(k)}
protected=[grams(r['source']) for r in prior+dev+native if r.get('source')]
by={r['id']:r for r in train};rows=[];checks=[]
for direction,classes in groups.items():
 for kind,ids in classes.items():
  for short in ids:
   id_='gemini-scale01-'+direction+'-'+short;r=by[id_]
   assert r['direction']==direction and r['article'] not in blocked and id_ not in blocked
   assert hashlib.sha256(r['source'].encode()).hexdigest()==r['source_sha256']
   assert hashlib.sha256(r['target'].encode()).hexdigest()==r['target_sha256']
   g=grams(r['source']);near=max(len(g&x)/max(1,len(g|x)) for x in protected);assert near<.8,(id_,near)
   protected.append(g);blocked.add(r['article']);blocked.add(id_)
   prompt=r['input_ids'][:r['response_start']];assert 0<len(prompt)<=350
   rows.append(dict(id=id_,article=r['article'],group=r['article'],direction=direction,source=r['source'],source_sha256=r['source_sha256'],reference=r['target'],target_sha256=r['target_sha256'],prompt_ids=prompt,split='train_candidate_screen',stratum=kind,domain=r['domain'],teacher_selected=r['teacher'],max_protected_trigram_jaccard=near))
assert len(rows)==24 and len({r['article'] for r in rows})==24
panel=dict(status='I25_SOURCE_DISTINCT_SCREEN_NOT_TRAINING_ADMITTED',rows=rows,prior_panel_sha256=pins,limits='Historical approved R31 TRAIN only, source/near-duplicate exclusion of protected and listed prior panels. Candidate screen is not a new independent test; no label admission until actual student failure and source-grounded correction verified. Existing dev remains protected.')
O.mkdir(mode=0o700)
p=O/'panel.json';p.write_text(json.dumps(panel,ensure_ascii=False,sort_keys=True,indent=2))
print('I25_PANEL',sha(p),len(rows),'max_near',max(r['max_protected_trigram_jaccard'] for r in rows))
