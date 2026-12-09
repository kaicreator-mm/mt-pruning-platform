"""Route-group audit, not a kernel trace. All unknown/incomplete events fail closed."""
import hashlib,re
TARGET=('ffn_gate-47','ffn_up-47','ffn_swiglu-47')
SELECT={(0,'token',227,1),(0,'token',228,1),(1,'token',184,1),(1,'token',185,1),(2,'token',243,1),(2,'token',244,1)}
def digest(x):return hashlib.sha256(('\n'.join(x)+'\n').encode()).hexdigest()
def normalize(events):
 groups=[];i=0
 while i<len(events):
  a=events[i].split('|');assert len(a)==10
  n=int(a[0]);assert n>=1 and int(a[1])==0 and i+n<=len(events)
  g=[s.split('|') for s in events[i:i+n]]
  assert all(len(z)==10 and int(z[0])==n and int(z[1])==j for j,z in enumerate(g))
  groups.append(g);i+=n
 stable=[];target=[];i=0
 while i<len(groups):
  g=groups[i];names=tuple(z[3] for z in g)
  if names==TARGET and len(g)==3:
   target.append(('fused',[z[2:] for z in g]));stable.append('L47_TRIPLE_SLOT');i+=1
  elif names==(TARGET[0],) and i+2<len(groups) and all(len(z)==1 for z in groups[i:i+3]) and tuple(z[0][3] for z in groups[i:i+3])==TARGET:
   target.append(('ordinary',[z[0][2:] for z in groups[i:i+3]]));stable.append('L47_TRIPLE_SLOT');i+=3
  else:
   stable.extend('|'.join(z) for z in g);i+=1
 return {'other':digest(stable),'count':len(stable),'target':target,'full':digest(events)}
def parse(lines):
 handles={};graph=None;pos=None;pending=[];events=[];out={}
 for line in lines:
  if not line.startswith('R38T01 '):continue
  s=line[len("R38T01 "):].strip()
  if s.startswith('DECODE_BEGIN '):
   assert pos is None and graph is None
   r,m,p,n=s.split()[1:];pos=int(r),m,int(p),int(n);events=[]
  elif s.startswith('DECODE_END '):
   r,m,p,n=s.split()[1:];assert pos==(int(r),m,int(p),int(n)) and graph is None and pos not in out and events
   out[pos]=normalize(events);pos=None
  elif s.startswith('GRAPH_BEGIN '):
   assert graph is None and not pending
   a=re.fullmatch(r'GRAPH_BEGIN graph=([01]) capture=([01])',s);assert a
   graph=int(a[1]),int(a[2]);assert graph in ((0,0),(1,0),(1,1))
  elif s=='GRAPH_END':
   assert graph is not None and not pending;graph=None
  elif s.startswith('ROUTE '):
   assert graph in ((0,0),(1,1))
   if graph==(1,1):pending.append(s[6:])
   elif pos is not None:events.append(s[6:])
  elif s.startswith('CAPTURE_LAUNCH '):
   assert graph==(1,1)
   a=re.fullmatch(r'CAPTURE_LAUNCH handle=(0x[0-9a-fA-F]+) chunk=([0-9]+)',s);assert a
   handles[a[1]]=pending[:]
   if pos is not None:events.extend(pending)
   pending=[]
  elif s.startswith('REPLAY_LAUNCH '):
   assert graph==(1,0)
   a=re.fullmatch(r'REPLAY_LAUNCH handle=(0x[0-9a-fA-F]+)',s);assert a and a[1] in handles
   if pos is not None:events.extend(handles[a[1]])
  elif s.startswith(('FUSED_MMVF3 ','FUSED_RANGE ','ORDINARY ')):pass
  else:raise ValueError(s)
 assert graph is None and pos is None and not pending and SELECT<=set(out)
 return out
def compare(a,b,allow_target):
 assert set(a)==set(b) and SELECT<=set(a)
 changes=[];bad=[]
 for k in sorted(a):
  x,y=a[k],b[k]
  if x==y:continue
  if x['other']!=y['other'] or x['count']!=y['count']:
   bad.append((k,'unrelated dispatch'));continue
  u,v=x['target'],y['target']
  if allow_target and len(u)==len(v)==1 and u[0][0]=='ordinary' and v[0][0]=='fused' and u[0][1]==v[0][1]:changes.append(k)
  else:bad.append((k,'unexpected target or descriptor'))
 return {'status':'PASS_HOST_ROUTE_SCOPE' if not bad else 'HOLD_ROUTE_DIFFERENCE','changed_target_batches':changes,'unexpected':bad}
