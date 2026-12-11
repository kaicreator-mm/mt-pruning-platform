"""Exact cooperative GPU window gate; no resource acquisition or scheduling writes."""
import datetime as dt
import hashlib,json,re,subprocess
from concurrent.futures import ThreadPoolExecutor

TARGETS={'gpu-av1':(28,7625587558),'audio-kg':(402,7625589119),'domain-harness':(1847,7625590323)}
REPO='kaicreator-mm/mt-pruning-platform'
OWNER=7626074059
def need(v,msg):
    if not v:raise ValueError(msg)
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def api(repo,path):
    return json.loads(subprocess.check_output(['gh','api','repos/'+repo+'/'+path],timeout=20))
def utc(s):
    need(isinstance(s,str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z',s),'UTC format')
    return dt.datetime.fromisoformat(s.replace('Z','+00:00'))
def lines(body):
    result={}
    for line in body.splitlines():
        if '=' not in line:continue
        k,v=line.split('=',1)
        need(k not in result,'duplicate window field')
        result[k]=v
    return result
def verify_window(window_id,window_sha,head,*,read=api,now=None):
    need(type(window_id) is int and window_id>OWNER and re.fullmatch('[0-9a-f]{64}',window_sha),'window identity')
    x=read(REPO,'issues/comments/'+str(window_id))
    need(x['id']==window_id and x['issue_url']=='https://api.github.com/repos/'+REPO+'/issues/127' and sha(x['body'])==window_sha,'window receipt identity')
    f=lines(x['body'])
    for k,v in dict(OUTPUT_LABEL='MT_PRUNING_R38_R3_EL03_V5_QUIET_WINDOW_CONFIRMED',STATUS='CONFIRMED_COOPERATIVE_WINDOW',OWNER_AUTHORITY=str(OWNER),EXACT_HEAD=head).items():
        need(f.get(k)==v,'window '+k)
    start,end=utc(f.get('START_UTC')),utc(f.get('END_UTC'))
    need(end-start==dt.timedelta(minutes=150),'window length')
    def ack(name):
        issue,request=TARGETS[name];r='kaicreator-mm/'+name
        key=name.upper().replace('-','_')
        pin=f[key+'_ACK'].split(':')
        need(len(pin)==2 and re.fullmatch('[1-9][0-9]*',pin[0]) and re.fullmatch('[0-9a-f]{64}',pin[1]),'ACK pin')
        ident=int(pin[0]);need(ident>request,'ACK chronology')
        y=read(r,'issues/comments/'+str(ident))
        need(y['id']==ident and y['issue_url']=='https://api.github.com/repos/'+r+'/issues/'+str(issue) and sha(y['body'])==pin[1],'ACK exact identity')
        a=lines(y['body'])
        for k,v in dict(OUTPUT_LABEL='MT_PRUNING_R38_R3_EL03_V5_QUIET_WINDOW_ACK',STATUS='ACK_AVAILABLE',REQUEST_ID=str(request),START_UTC=f['START_UTC'],END_UTC=f['END_UTC'],GPU_DISPATCH='DEFER_NEW_GPU_DISPATCH_DURING_CONFIRMED_WINDOW',EXISTING_GPU_JOBS='DRAINED_OR_FINISH_BEFORE_START').items():
            need(a.get(k)==v,'ACK '+name+' '+k)
        return dict(id=ident,sha256=pin[1])
    with ThreadPoolExecutor(max_workers=3) as p:acks=dict(zip(TARGETS,p.map(ack,TARGETS)))
    # Evaluate time after fresh network reads; 120 min lease plus 20 min buffer.
    n=now if now is not None else dt.datetime.now(dt.timezone.utc)
    need(start<=n<=start+dt.timedelta(minutes=10) and end-n>=dt.timedelta(minutes=140),'outside admission window')
    return dict(id=window_id,sha256=window_sha,start=f['START_UTC'],end=f['END_UTC'],acks=acks)
