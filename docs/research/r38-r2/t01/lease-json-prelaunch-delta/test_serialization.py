"""Execute exact original/candidate format templates in bash, never acquire a lease."""
from pathlib import Path as P
import subprocess,json,hashlib
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(p,units,desc,reason):
 s=p.read_text()
 helper=next(l for l in s.splitlines() if l.startswith('json_str(){'))
 result={}
 # Exact printf format strings from actual shared script, actual escaping helper.
 for marker in ('"locks_all_free"','"event":"acquire_refused"','"format":"v100-shared-lease/1"','"event":"acquire"'):
  line=next(l for l in s.splitlines() if "printf '{" in l and marker in l)
  fmt=line.split("printf '",1)[1].split("' ",1)[0]
  vals={
   '"locks_all_free"':['2026-12-09T00:21:06Z','null','1','@desc','0','0','0','@units','0','0.48','142112772096'],
   '"event":"acquire_refused"':['2026-12-09T00:21:06Z','test','test','gpu','@reason','0','0','@units','0','0.48'],
   '"format":"v100-shared-lease/1"':['r38-r2-t01-repair-g3-10','mt-pruning-platform','r38-r2-t01-repair-g3-10','gpu','lease-r38-r2-t01-repair-g3-10','2026-12-09T00:21:06Z','15','2026-12-09T00:36:06Z','0','0','@units','0','0.48','142112772096',',"akg-manual-full"'],
   '"event":"acquire"':['2026-12-09T00:21:06Z','test','mt-pruning-platform','test','gpu','test','15','0','@units','0','0.48']
  }[marker]
  args=[{'@desc':desc,'@units':units,'@reason':reason}.get(v,v) for v in vals]
  import shlex
  cmd=helper+"\nprintf "+shlex.quote(fmt)+" "+' '.join('$(false)' if False else ('"$(json_str '+shlex.quote(a)+')"' if v.startswith('@') else shlex.quote(a)) for v,a in zip(vals,args))
  # format contains \n, bash printf interprets exactly as production.
  raw=subprocess.check_output(['bash','-c',cmd],text=True)
  try:
   x=json.loads(raw)
   for k,value in [('locks',desc),('mt_units',units),('mt_active_units',units),('reasons',reason)]:
    obj=x.get('precheck',x)
    if k in obj:assert obj[k]==value,(k,obj[k],value)
   result[marker]={'valid':True}
  except json.JSONDecodeError as e:
   result[marker]={'valid':False,'column':e.colno,'error':e.msg}
 return result
rows=[]
for units,desc,reason in [('', 'FREE a FREE b',''),('r38-a,r38-b','FREE x','MT_WAVE_ACTIVE r38-a'),('r38-"x"\\y','FREE "a"\\b','MT "quoted"\\path')]:
 a=run(P('original.sh'),units,desc,reason);b=run(P('candidate.sh'),units,desc,reason)
 assert all(not x['valid'] for x in a.values()) and all(x['valid'] for x in b.values())
 rows.append({'case':units or 'empty','original':a,'candidate':b})
print(json.dumps({'status':'EXACT_FORMAT_REPRODUCTION_CANDIDATE_PASS_NOT_DEPLOYED','original_sha256':sha(P('original.sh')),'candidate_sha256':sha(P('candidate.sh')),'patch_sha256':sha(P('lease-json.patch')),'cases':rows,'format_cases':12,'actual_lease_started':False,'shared_script_modified':False},indent=2))
