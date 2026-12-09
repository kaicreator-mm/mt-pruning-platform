"""Reference greedy continuation bookkeeping; no model imports or GPU dispatch.
A segment is part of the same request, not a fresh evaluation request.
Only a successful complete segment is eligible for continuation.
"""
import hashlib,json,os
from pathlib import Path
MAX_SEGMENT=16
def require(ok,why):
    if not ok:raise ValueError(why)
def sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sync(p):
    fd=os.open(p,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def write(p,x):
    with p.open('x') as f:
        json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    sync(p.parent)
def read(p):return json.loads(p.read_text())

class Segments:
    def __init__(self,root,identity,*,limit,eos,vocab=120832):
        require(1<=limit<=640,'generation cap')
        require(type(eos)==int and 0<=eos<vocab,'EOS identity')
        self.root=root;self.identity=identity;self.limit=limit;self.eos=eos;self.vocab=vocab
    def create(self):
        self.root.mkdir(mode=0o700,exist_ok=False)
        sync(self.root.parent)
        write(self.root/'request.json',dict(identity=self.identity,limit=self.limit,eos=self.eos,vocab=self.vocab,max_segment=MAX_SEGMENT))
    def state(self):
        require(read(self.root/'request.json')==dict(identity=self.identity,limit=self.limit,eos=self.eos,vocab=self.vocab,max_segment=MAX_SEGMENT),'request identity drift')
        tokens=[];calls=0;seconds=0.;n=0;stop=None
        for i in range(1,(self.limit+MAX_SEGMENT-1)//MAX_SEGMENT+1):
            a=self.root/f'{i:03}.attempt.json';r=self.root/f'{i:03}.result.json'
            require(a.exists()==r.exists(),'incomplete consumed segment: HOLD, no retry')
            if not a.exists():break
            require(stop is None,'segment after terminal')
            cap=min(MAX_SEGMENT,self.limit-len(tokens));before=sha(tokens)
            att=read(a);res=read(r)
            require(att==dict(index=i,before_sha256=before,remaining=self.limit-len(tokens),cap=cap,request_sha256=sha(self.identity)),'segment attempt drift')
            require(res['attempt_sha256']==sha(att),'result attempt drift')
            part=res['tokens'];why=res['stop']
            require(isinstance(part,list) and all(type(v)==int and 0<=v<self.vocab and v!=self.eos for v in part),'invalid token')
            require((why=='EOS' and len(part)<cap) or (why=='LENGTH' and len(part)==cap),'segment length/stop drift')
            require(type(res['forward_routed_expert_calls'])==int and res['forward_routed_expert_calls']>=0,'invalid visit count')
            require(type(res['wall_seconds']) in (int,float) and 0<=res['wall_seconds']<float('inf'),'invalid duration')
            tokens.extend(part);calls+=res['forward_routed_expert_calls'];seconds+=res['wall_seconds'];n=i
            stop='EOS' if why=='EOS' else 'LENGTH' if len(tokens)==self.limit else None
        expected={self.root/'request.json'}
        for i in range(1,n+1):expected.update((self.root/f'{i:03}.attempt.json',self.root/f'{i:03}.result.json'))
        require(set(self.root.iterdir())==expected,'noncontiguous or unexpected segment ledger')
        return dict(tokens=tokens,calls=calls,wall_seconds=seconds,segments=n,stop=stop)
    def run_next(self,prompt,greedy_call,*,clock):
        """Use original greedy callback on exact full prefix; no approximations.
        Callback returns (new_tokens, EOS|LENGTH, actual routed forward visits).
        """
        s=self.state();require(s['stop'] is None,'request terminal')
        require(sha(prompt)==self.identity['prompt_ids_sha256'],'prompt drift')
        i=s['segments']+1;cap=min(MAX_SEGMENT,self.limit-len(s['tokens']))
        att=dict(index=i,before_sha256=sha(s['tokens']),remaining=self.limit-len(s['tokens']),cap=cap,request_sha256=sha(self.identity))
        write(self.root/f'{i:03}.attempt.json',att)
        t=clock();tokens,stop,calls=greedy_call(prompt+s['tokens'],cap,self.eos)
        dt=clock()-t
        require(isinstance(tokens,list) and all(type(v)==int and 0<=v<self.vocab and v!=self.eos for v in tokens),'invalid token')
        require((stop=='EOS' and len(tokens)<cap) or (stop=='LENGTH' and len(tokens)==cap),'invalid result')
        require(type(calls)==int and calls>=0 and 0<=dt<float('inf'),'invalid cost')
        write(self.root/f'{i:03}.result.json',dict(attempt_sha256=sha(att),tokens=tokens,stop=stop,forward_routed_expert_calls=calls,wall_seconds=dt))
        return self.state()
