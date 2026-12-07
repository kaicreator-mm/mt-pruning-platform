"""L11 source audit of prospective builder development panel, no model output."""
import json,hashlib,pathlib as P,collections as C,difflib,unicodedata as U
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen'
O=R/'r33-evidence-v1/l11-train-plan-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(s):return ''.join(U.normalize('NFC',s).casefold().split())
def main():
 p=O/'plan.json';assert sha(p)=='d4cab018962dbc3990f0d68678fbd06bfb2bf1799ce85511e95f72259beb5b8b'
 plan=json.loads(p.read_text());panel=P.Path(__file__).with_name('la2-l13-dev02.json');rows=json.loads(panel.read_text())['rows']
 assert len(rows)==len({x['group'] for x in rows})==len({canon(x['source']) for x in rows})==16 and C.Counter(x['direction'] for x in rows)=={'zh-my':8,'my-zh':8}
 known={canon(x['source']) for x in plan['rows']};pins={}
 for p in [F/'train-lineage.jsonl',F/'dev-lineage.jsonl',R/'r31-scale-training-v1/scale-input.jsonl']:
  pins[str(p.relative_to(R))]=sha(p);known.update(canon(x['source']) for x in map(json.loads,p.open()))
 p=R/'r31-k64-small-v1/flores-zhmy200.json';pins[str(p.relative_to(R))]=sha(p);known.update(canon(x['source']) for x in json.loads(p.read_text())['rows'])
 for k,h in plan['history_pins'].items():
  p=R/k;assert sha(p)==h,k;r=json.loads(p.read_text()).get('rows',[])
  if isinstance(r,list):known.update(canon(x['source']) for x in r if isinstance(x,dict) and isinstance(x.get('source'),str))
 checks=[]
 for x in rows:
  a=canon(x['source']);assert a not in known
  others=[b for b in known if min(len(a),len(b))>=.82*max(len(a),len(b))]
  z=max((difflib.SequenceMatcher(None,a,b,autojunk=False).ratio() for b in others),default=0.)
  assert z<.9,(x['id'],z);checks.append({'id':x['id'],'max_near_ratio':z})
 q=dict(status='FROZEN_PROSPECTIVE_DEV02_SOURCE_AUDIT_PASS',panel_sha256=sha(panel),plan_sha256=sha(O/'plan.json'),rows=16,known_unique=len(known),exact_overlap=0,near_threshold=.9,max_near_ratio=max(x['max_near_ratio'] for x in checks),checks=checks,corpus_pins=pins,history_plan_count=len(plan['history_pins']),limits='Source lexical/length-filtered SequenceMatcher check, not semantic paraphrase proof; builder references not independent gold. No model outputs or fit access to panel.')
 with (O/'panel-audit.json').open('x') as f:json.dump(q,f,indent=2,sort_keys=True)
 print('PANEL_AUDIT',sha(O/'panel-audit.json'),json.dumps(q),flush=True)
if __name__=='__main__':main()
