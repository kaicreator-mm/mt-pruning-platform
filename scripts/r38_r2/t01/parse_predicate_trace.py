"""Strict host dispatch/capture/replay trace decoder. No inference from absent logs."""
import json,pathlib as P,re,sys
PREFIX='R38T01 '
SELECT={(0,'token',227,1),(0,'token',228,1),(1,'token',184,1),(1,'token',185,1),(2,'token',243,1),(2,'token',244,1)}
def decode(lines):
    handles={}; graph=None; position=None; events=[]; pending=[]; positions={}
    for line in lines:
        if not line.startswith(PREFIX):continue
        s=line[len(PREFIX):].strip()
        if s.startswith('DECODE_BEGIN '):
            assert position is None and graph is None
            r,m,p,n=s.split()[1:];position=(int(r),m,int(p),int(n));events=[]
        elif s.startswith('DECODE_END '):
            r,m,p,n=s.split()[1:];assert position==(int(r),m,int(p),int(n)) and graph is None
            if position in SELECT:
                assert position not in positions;positions[position]=events[:]
            position=None
        elif s.startswith('GRAPH_BEGIN '):
            assert graph is None
            a=re.fullmatch(r'GRAPH_BEGIN graph=([01]) capture=([01])',s);assert a
            graph=(int(a[1]),int(a[2]));assert graph in ((0,0),(1,0),(1,1));pending=[]
        elif s=='GRAPH_END':
            assert graph is not None and not pending
            graph=None
        elif s.startswith(('FUSED_MMVF3 ','FUSED_RANGE ','ORDINARY ','PRED ')):
            assert graph in ((0,0),(1,1))
            if graph==(1,1):pending.append(s)
            elif position is not None:events.append(s)
        elif s.startswith('CAPTURE_LAUNCH '):
            assert graph==(1,1)
            a=re.fullmatch(r'CAPTURE_LAUNCH handle=(0x[0-9a-fA-F]+) chunk=([0-9]+)',s);assert a
            handles[a[1]]=pending[:]
            if position is not None:events.extend(pending)
            pending=[]
        elif s.startswith('REPLAY_LAUNCH '):
            assert graph==(1,0)
            a=re.fullmatch(r'REPLAY_LAUNCH handle=(0x[0-9a-fA-F]+)',s);assert a and a[1] in handles
            if position is not None:events.extend(handles[a[1]])
        else:raise ValueError('unrecognized trace event '+s)
    assert position is None and graph is None and set(positions)==SELECT
    out=[]
    for p,ev in sorted(positions.items()):
        named={m[1] for e in ev if (m:=re.match(r'ORDINARY node=(\S+)',e))}
        fused=[e for e in ev if e.startswith('FUSED_MMVF3 ')]
        ranges=[e for e in ev if e.startswith('FUSED_RANGE ')]
        f=[e for e in fused if set(re.findall(r'(?:up|gate|glu)=(\S+)',e))=={'ffn_up-47','ffn_gate-47','ffn_swiglu-47'}]
        other=[e for e in ranges if 'node=ffn_shared_out-47 ' in e]
        down='ffn_shared_out-47' in named or bool(other)
        ordinary={'ffn_up-47','ffn_gate-47','ffn_swiglu-47'}<=named
        fused_range={m[1] for e in ranges if (m:=re.match(r'FUSED_RANGE node=(\S+)',e))}
        upgate={'ffn_up-47','ffn_gate-47','ffn_swiglu-47'}
        if len(f)==1 and not named&upgate and upgate<=fused_range and down:route='FUSED_MMVF3'
        elif not fused and ordinary and not fused_range&upgate and down:route='ORDINARY'
        else:route='UNKNOWN_OR_AMBIGUOUS'
        out.append({'row':p[0],'schedule':p[1],'position':p[2],'n':p[3],'route':route,'events':ev})
    return out
def disposition(got,expected,traces):
    # Observer path only; not model or numerical gate qualification.
    if len(got)!=325 or got!=expected:return 'HOLD_OBSERVER_PARITY'
    if len(traces)!=6 or any(x['route']=='UNKNOWN_OR_AMBIGUOUS' for x in traces):return 'HOLD_ROUTE_UNKNOWN'
    return 'ACTUAL_HOST_DISPATCH_ROUTE_OBSERVED'
if __name__=='__main__':
    # Raw trace parsing only, full hash parity is evaluated by caller with actual outputs.
    P.Path(sys.argv[2]).write_text(json.dumps(decode(P.Path(sys.argv[1]).read_text().splitlines()),indent=2)+'\n')
