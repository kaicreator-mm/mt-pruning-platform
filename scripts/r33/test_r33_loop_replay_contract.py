"""Production-sized synthetic capture records: tests parser, route weights, and local core."""
import pathlib as P
import struct
import tempfile
import numpy as np
from r33_loop_replay_contract import read_trace, route_weight_bridge, cost_contract
from r33_loop_budget_core import split_budget, proxy_gate


def expect_rejected(fn):
    try:
        fn()
    except (AssertionError,ValueError,UnicodeError):
        return
    raise AssertionError('invalid fixture admitted')


def fixture(path, malformed=None):
    prompt, prefix = list(range(33)), [1,2,3]
    n=len(prompt)
    rng=np.random.default_rng(127)
    ids=np.array([1,8,4,2,6,3,7,5],dtype='<f4')
    w=np.arange(1,9,dtype='<f4');w *= np.float32(2.826)/w.sum()
    states=[]
    with path.open('wb') as f:
        f.write(struct.pack('<6i',0x52333231,120832,n,n+len(prefix),64,1))
        pos=0
        for k in (32,1,1,1,1):
            f.write(struct.pack('<3i',pos,k,378))
            pos+=k
            f.write(np.zeros(120832,dtype='<f4').tobytes())
            h=rng.normal(size=2048).astype('<f4')
            x=h/np.sqrt(np.mean(h*h)+1e-5)
            records=[('ffn_norm-18',x),('ffn_moe_out-18',x*.1),
                     ('ffn_moe_topk-18',ids),('ffn_moe_weights_scaled-18',w),('l_out-18',h+x*.2)]
            if 0<=pos-n<len(prefix): states.append((pos-n,x.copy()))
            if pos==n and malformed=='width': records[0]=(records[0][0],x[:-1])
            if pos==n and malformed=='duplicate': records[1]=records[0]
            if pos==n and malformed=='nan': records[0]=(records[0][0],np.full(2048,np.nan,dtype='<f4'))
            records += [(f'other-{j}',np.zeros(1,dtype='<f4')) for j in range(373)]
            for tag,v in records:
                t=tag.encode('ascii')
                f.write(struct.pack('<i',len(t)));f.write(t)
                f.write(struct.pack('<i',v.size));f.write(v.astype('<f4').tobytes())
        f.write(struct.pack('<i',-1))
        if malformed=='trailing': f.write(b'x')
    return dict(prompt_ids=prompt,prefix=prefix),states,ids,w


def main():
    with tempfile.TemporaryDirectory() as td:
        p=P.Path(td)/'capture.bin'
        q,expected,ids,w=fixture(p)
        out,nll=read_trace(p,q,[18],[0,1,2])
        assert [t for t,_ in out]==[0,1,2] and abs(nll-np.log(120832))<1e-5
        assert all(np.array_equal(x,s['ffn_norm-18']) for (_,x),(_,s) in zip(expected,out))
        X=np.stack([s['ffn_norm-18'] for _,s in out])
        ci=np.stack([s['ffn_moe_topk-18'] for _,s in out]);cw=np.stack([s['ffn_moe_weights_scaled-18'] for _,s in out])
        order=np.argsort(ci,axis=1)
        I=np.take_along_axis(ci,order,1).astype(int);W=np.take_along_axis(cw,order,1)
        assert route_weight_bridge(I,W,ci,cw)==0
        # End-to-end synthetic state -> route parity -> actual shared core -> identity.
        h0=np.stack([s['l_out-18']-s['ffn_moe_out-18']-s['ffn_norm-18']*.1 for _,s in out])
        norm=lambda h:h/np.sqrt(np.mean(h*h,axis=1,keepdims=True)+1e-5)
        routed=lambda x,i,v:np.roll(x,1,axis=1)*(i*v).sum(1,keepdims=True)*.01
        shared=lambda x:x*.1
        candidate,control=split_budget(h0,X,I,W,routed,shared,norm)
        assert np.allclose(control,routed(X,I,W)+shared(X),rtol=1e-6,atol=1e-6)
        assert not np.allclose(candidate,control)
        perm=cw.copy();perm[:,[0,7]]=perm[:,[7,0]]
        expect_rejected(lambda:route_weight_bridge(I,W,ci,perm))
        bad=ci.copy();bad[:,0]+=.5
        expect_rejected(lambda:route_weight_bridge(I,W,bad,cw))
        bad=ci.copy();bad[:,0]=bad[:,1]
        expect_rejected(lambda:route_weight_bridge(I,W,bad,cw))
        bad=ci.copy();bad[:,0]=63
        expect_rejected(lambda:route_weight_bridge(I,W,bad,cw))
        expect_rejected(lambda:route_weight_bridge(I,W,ci,cw*2))
        expect_rejected(lambda:read_trace(p,q,[18],[]))
        expect_rejected(lambda:read_trace(p,q,[18],[0,0]))
        expect_rejected(lambda:read_trace(p,q,[18],[3]))
        raw=p.read_bytes();p.write_bytes(raw[:-1]);expect_rejected(lambda:read_trace(p,q,[18],[0,1,2]))
        for problem in ('width','duplicate','nan','trailing'):
            fixture(p,problem);expect_rejected(lambda:read_trace(p,q,[18],[0,1,2]))
        counts=cost_contract();assert counts['split_budget']['routed']==counts['top8']['routed']==8
        assert counts['split_budget']['shared']==2 and counts['split_budget']['router']==1
        stats=lambda n,g,w:dict(n=n,relative_gain=g,max_relative_worsening=w)
        assert proxy_gate({'zh-my':stats(16,.02,.02),'my-zh':stats(16,.02,.02)}, {'my-zh':stats(8,0,.05)})
        assert not proxy_gate({'zh-my':stats(16,.02,.02),'my-zh':stats(16,.005,.02)}, {'my-zh':stats(8,0,.05)})
    print('PASS: production-format synthetic capture (378 tensors/record, 120832 logits, 2048 hidden width), 3 positions; ID-aligned route weights; split core; 13 rejected malformed cases; explicit cost and gate checks')


if __name__=='__main__':main()
