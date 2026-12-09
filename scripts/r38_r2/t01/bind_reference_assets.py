"""Verify actual evaluator references and historical complete access coverage, no inference."""
import json,pathlib as P,hashlib,sys
from execution_authority import sha
from observation_coverage import coverage,lookup_coverage
def run(R,inp,out):
 pins={r['path']:r for r in json.loads(inp.read_text())}
 for mod,root,trained in [('loop','r38-r1-l01-native-v1','r38-r1-l01-packed-v1/trained-v2'),('engram','r38-r1-n02-v1','r38-r1-n02-v1/trained-v2-final')]:
  q=R/root/'trained-bridge-v1/plan.json';assert sha(q)==pins[str(q.relative_to(R))]['sha256']
  p=json.loads(q.read_text());m=R/trained/'manifest.json';pins[str(m.relative_to(R))]={'path':str(m.relative_to(R)),'sha256':p['trained_manifest_sha256']}
  for n,a in json.loads(m.read_text())['assets'].items():
   k=trained+'/'+n;assert pins[k]['sha256']==a['sha256']
 for k,r in pins.items():
  p=R/k;assert sha(p)==r['sha256']
  n=p.stat().st_size
  if 'bytes' in r:assert n==r['bytes']
  r['bytes']=n
 panel=json.loads((R/'r38-r1-n02-v1/prospective-panel/plan.json').read_text());rows=[]
 for mode in ('zero','reject','trained'):
  p=R/'r38-r1-n02-v1/trained-bridge-v1'/(mode+'.log')
  with p.open() as f:x=coverage(f,panel,mode=='trained')
  with p.open() as f:l=lookup_coverage(f,panel,mode=='trained',False,mode=='reject')
  direct=R/'r38-r1-n02-v1/prospective-native-v1'/(mode+'.log')
  with direct.open() as f:d=lookup_coverage(f,panel,mode=='trained',False,mode=='reject')
  rows.append(dict(x,arm=mode,log_sha256=sha(p),local_lookup=l,direct_lookup=d,direct_log_sha256=sha(direct)))
 out.write_text(json.dumps({'status':'ACTUAL_REFERENCE_PINS_AND_ACCESS_COVERAGE_PASS','reference_assets':sorted(pins.values(),key=lambda r:r['path']),'coverage':rows,'model_configurations':0},indent=2)+'\n')
if __name__=='__main__':run(*map(P.Path,sys.argv[1:4]))
