"""Repair only the redundant JSON quoting in the shared lease producer.
Stage and validate without acquiring GPU or changing lease policy.
"""
import pathlib,hashlib,json,subprocess,re,os,shlex
R=pathlib.Path('/home/cc/.cache/mt-pruning')
L=pathlib.Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
D=R/'r38r4-native-recovery-20261214-v3'
EXPECTED='29b3efbdc9f751963686f5d7abac112fc20803973fc6f3bdd0aa703a6fe84ad8'
def sha(b):return hashlib.sha256(b).hexdigest()
def need(x,m):
 if not x:raise RuntimeError(m)
def stage():
 old=L.read_bytes();need(sha(old)==EXPECTED,'manager source changed')
 s=old.decode();n=s
 for field,count in [('locks',1),('mt_active_units',1),('mt_units',3),('reasons',1)]:
  a='"'+field+'":"%s"';b='"'+field+'":%s'
  need(n.count(a)==count,'unexpected format '+field)
  n=n.replace(a,b)
 need(n!=s,'no change')
 # Exact inverse transformation must recover original bytes.
 inv=n
 for field in ('locks','mt_active_units','mt_units','reasons'):
  inv=inv.replace('"'+field+'":%s','"'+field+'":"%s"')
 need(inv==s,'nonformat change')
 D.mkdir(mode=0o700,exist_ok=True)
 for f,b in [('lease.original.sh',old),('lease.jsonfix.sh',n.encode())]:
  p=D/f
  if p.exists():need(p.read_bytes()==b,'staged file changed')
  else:p.write_bytes(b);p.chmod(0o700)
 subprocess.run(['bash','-n',str(D/'lease.jsonfix.sh')],check=True)
 lines=n.splitlines()
 fn=next(x for x in lines if x.startswith('json_str(){'))
 # Exercise the real printf templates and existing json_str on controlled fields.
 testrows=[]
 for line in lines:
  if not line.lstrip().startswith("printf '{") or not any('"'+k+'":%s' in line for k in ('locks','mt_active_units','mt_units','reasons')):continue
  fmt=line.split("printf '",1)[1].split("'",1)[0]
  keys=re.findall(r'"([^"]+)":%s',fmt)
  count=fmt.count('%s')
  # Reuse template with placeholder strings for ordinary string slots, valid numeric
  # values for bare numeric slots, quoted values for fields that use json_str,
  # and the real literal optional lock suffix.
  for val in ('','unit-a.service,unit-b.service','a"b\\c'):
   args=[];expected={}
   for i,m in enumerate(re.finditer('%s',fmt)):
    pre=fmt[:m.start()]
    key=re.search(r'"([^"]+)":(?:"?)$',pre)
    k=key.group(1) if key else None
    if k in ('locks','mt_active_units','mt_units','reasons'):
     args.append(' "$(json_str "$1")"');expected[k]=val
    elif not k:args.append(' ""')
    elif pre.endswith('"'):args.append(' "sample"')
    elif k=='lease':args.append(' "null"')
    else:args.append(' "0"')
   need(len(args)==count,'format arity')
   raw=subprocess.check_output(['bash','-c',fn+'\nprintf '+shlex.quote(fmt)+''.join(args),'fixture',val],text=True)
   obj=json.loads(raw)
   need(all(obj[k]==v or obj.get('precheck',{}).get(k)==v for k,v in expected.items()) if 'precheck' not in obj else all(obj.get(k,obj['precheck'].get(k))==v for k,v in expected.items()),'value mismatch')
   testrows.append(dict(template=line.strip()[:120],value=val,passed=True))
 need(len(testrows)==12,'test coverage')
 actual=json.loads(subprocess.check_output([str(D/'lease.jsonfix.sh'),'status'],text=True))
 out=dict(scope='SERIALIZATION_ONLY_CPU_STAGE',original_sha=sha(old),patched_sha=sha(n.encode()),tests=testrows,status=actual)
 (D/'lease_stage.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out))
if __name__=='__main__':stage()
