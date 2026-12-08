import pathlib as P,json,sys
from repair_arm_runtime import log_controls
from repair_direct_gates import audit,expected
from complete_repair_controller import sha,write
def run(R,S,O):
 assert not O.exists();O.mkdir(mode=0o700)
 plan=json.loads((S/'bound-plan.json').read_text())
 panel=json.loads((R/plan['configs'][0]['panel']['path']).read_text())
 B=R/'r38-r1-l01-native-v1/prospective-native-v1/original'
 rows=[]
 for c in plan['configs']:
  if c['observer']!='none':continue
  a=c['arm'];root=R/('r38-r1-n02-v1' if a.startswith('engram') else 'r38-r1-l01-native-v1')/'prospective-native-v1'
  d=root/c['mode'];assert {f.name:sha(f) for f in d.glob('*.f32')}==c['historical_outputs']
  g=audit(panel,d,B,c['mode'] in ('original','off','zero','reject'))
  controls=log_controls(root/(c['mode']+'.log'),dict(c,observer='historical'))
  write(O/(a+'.json'),g)
  rows.append({'arm':a,'outputs':len(c['historical_outputs']),'numeric_pass':g['pass'],'cache_exact':g['cache_exact'],'zero_failed_positions':g['zero_failed_positions'],'absolute_baseline_failures':g['original_absolute_gt_0_02'],'controls':controls,'numeric_sha256':sha(O/(a+'.json'))})
 assert len(rows)==8 and all(r['cache_exact'] for r in rows)
 assert [r['arm'] for r in rows if not r['numeric_pass']]==['loop_zero','engram_zero','engram_reject']
 write(O/'result.json',{'status':'ACTUAL_EIGHT_ARM_HISTORICAL_GATE_REPLAY','rows':rows,'model_configurations':0,'repaired_model_qualification':False})
if __name__=='__main__':run(*map(P.Path,sys.argv[1:4]))
