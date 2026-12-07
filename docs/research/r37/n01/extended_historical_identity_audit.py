"""Read identities only from explicitly enumerated prior nonprivate research records.
No fresh text, reference, protected #13 material, or model execution."""
import pathlib as P,hashlib as H,json,re,sys
def sha(b):return H.sha256(b).hexdigest()
def pin(p,h):
 b=p.read_bytes();assert sha(b)==h,str(p);return b
ROOT='r32-capability-recovery-v2/'
# Exclude protected/native200 data, journals and arbitrary file discovery.
PANELS=('boundary-candidates-v2','boundary-fact-probe-v1','boundary-recovery-v2','i10-retention-source-v1','i25-source-screen-v1','i26-branch-v1','i30-source-form-v1','i31-myanmar-digit-pair-v1','i32-speech-act-v1','i33-speech-act-transfer-v1','i35-prospective-pairs-v1','i36-prospective-recovery-v1','i37-lexical-context-v1','i38-lexical-paraphrase-v1','i49-ordinary-screen-v2','i50-literal-protection-v1','i51-temporal-protection-v1','p0-risk-source-panel-v1','semantic-boundary-v1','student-prefix-v1')
def main():
 r=P.Path.home()/'.cache/mt-pruning'
 cohort=json.loads(pin(r/(ROOT+'i58-primary-cohort-v1/cohort.json'),'0228deacaa3e958aad9f7d9751a62f523053716278c550e395578cc08c1329fb'))
 pins=cohort['prior_pins'];assert len(pins)==148
 selected={ROOT+n+'/panel.json':pins[ROOT+n+'/panel.json'] for n in PANELS}
 selected|={ROOT+'i58-primary-cohort-v1/cohort.json':'0228deacaa3e958aad9f7d9751a62f523053716278c550e395578cc08c1329fb',ROOT+'i58-primary-cohort-v1/training-plan.json':'592708ab97a06cad5b3eb6381396a880653fe62ae55509f2ef7db812a4ef890a',ROOT+'i56-primary-transfer-v1/panel.json':'7ed4597dda3ca3599334fee93e6b9fa418ee96798e411c2ad285ded1f53c5b6a',ROOT+'i52-neural-gap-v1/panel.json':'990a62a594dcf3a861ff40196192fbf01cf89989df5640e17a0a631244e2c298',ROOT+'ngram-fusion-structure-v1/plan.json':'f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87','r35-wave01-functional-v1/result.json':'ea03ac0a46628ecb32a5003c6868aed08a58d095c7c643f6be91640a103a64fd'}
 result={}
 for name,h in selected.items():
  x=json.loads(pin(r/name,h));rows=x.get('source_roles',x.get('rows'))
  assert isinstance(rows,list) and all(isinstance(q,dict) for q in rows),name
  ids=set();arts=set();alt=set();unknown=0
  for row in rows:
   local=set()
   for k in ('id','source_id','alt_id','original_id','article','group','group_id'):
    v=row.get(k)
    if isinstance(v,(str,int)):
     v=str(v);local.add(v)
     for m in re.finditer(r'SNT\.(\d+)\.\d+(?:-\d+)?',v):
      alt.add(m.group());arts.add(m.group(1))
     if k in ('article','group','group_id') and v.isdecimal():arts.add(v)
   ids|=local
   if not local:unknown+=1
  result[name]={'sha256':h,'rows':len(rows),'identities':sorted(ids),'alt_ids':sorted(alt),'article_ids':sorted(arts),'rows_without_recognized_fields':unknown}
 print(json.dumps({'status':'EXACT_BOUNDED_HISTORICAL_IDENTITY_READBACK','files':result},sort_keys=True))
if __name__=='__main__':main()
