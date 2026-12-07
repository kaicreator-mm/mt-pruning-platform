"""Research fixture: physical weights vs virtual KV slots for a two-pass core.
Synthetic causal attention; no Hy-V3 inference, no candidate admission.
"""
import numpy as np


def schedule(n=48, start=16, end=20, passes=1):
    assert 0 < start < end < n and 1 <= passes <= 2
    return ([(p,p,0) for p in range(start)] +
            [(p,p if t==0 else n+(t-1)*(end-start)+p-start,t)
             for t in range(passes) for p in range(start,end)] +
            [(p,p,0) for p in range(end,n)])


def rms(x):
    return np.sqrt(np.mean(x*x)+1e-5)


def run(tokens, weights, passes, carry=.03, exit_gate=.25, alias=False, wrong_pos=False):
    n=len(weights); start,end=16,20
    cache={}; visits=schedule(n,start,end,passes)
    def rope(x,pos):
        y=x.copy(); a=pos*np.arange(1,len(x)//2+1)*.13
        y[::2]=x[::2]*np.cos(a)-x[1::2]*np.sin(a)
        y[1::2]=x[::2]*np.sin(a)+x[1::2]*np.cos(a)
        return y
    def block(p,slot,t,x,pos):
        if alias: slot=p
        if wrong_pos and t: pos+=len(tokens)
        Q,K,V,O,F=weights[p]
        z=x/rms(x); q=rope(z@Q,pos); k=rope(z@K,pos); v=z@V
        bank=cache.setdefault(slot,[])
        assert not bank or bank[-1][0]<pos, 'cache slot position collision'
        bank.append((pos,k,v))
        scores=np.array([q@kk/np.sqrt(len(q)) for _,kk,_ in bank]); probs=np.exp(scores-scores.max()); probs/=probs.sum()
        y=x+(probs@np.stack([vv for _,_,vv in bank]))@O
        return y+np.tanh(y/rms(y)@F)
    outputs=[]
    for pos,h in enumerate(tokens):
        x=h.copy(); entry=first=None
        for p,slot,t in visits:
            if p==start and t==0: entry=x.copy()
            if p==start and t==1:
                assert entry is not None
                first=x.copy(); matched=first*(rms(entry)/rms(first))
                x=entry+carry*(matched-entry)
            x=block(p,slot,t,x,pos)
            if p==end-1 and t==1:
                x=first+exit_gate*(x-first)
        outputs.append(x)
    return np.stack(outputs),cache


def main():
    for passes in (1,2):
        s=schedule(passes=passes); slots=[q[1] for q in s]
        assert len(s)==48+4*(passes-1) and len(slots)==len(set(slots))
        assert set(slots)==set(range(len(s)))
        assert len({q[0] for q in s})==48
        assert s[-1]==(47,47,0)
    rng=np.random.default_rng(127)
    weights=rng.normal(0,.04,(48,5,8,8)); tokens=rng.normal(size=(7,8))
    base,c1=run(tokens,weights,1)
    same,c2=run(tokens,weights,2,carry=0,exit_gate=1)
    np.testing.assert_array_equal(base,same)
    same_exit,_=run(tokens,weights,2,carry=.03,exit_gate=0)
    np.testing.assert_array_equal(base,same_exit)
    loop,c3=run(tokens,weights,2)
    assert not np.array_equal(base,loop)
    assert len(c3)==52 and all(len(v)==len(tokens) for v in c3.values())
    for i in range(1,len(tokens)+1):
        prefix,_=run(tokens[:i],weights,2)
        np.testing.assert_allclose(prefix,loop[:i],rtol=0,atol=0)
    try: run(tokens,weights,2,alias=True)
    except AssertionError as e: assert 'collision' in str(e)
    else: raise AssertionError('physical/cache alias accepted')
    # All passes must use the original sequence positions, not layer visit indices.
    wrong,_=run(tokens,weights,2,wrong_pos=True)
    # Constant position offset across one independent pass cancels in RoPE dot products;
    # prefix mismatch is still visible in recorded positions, so inspect cache positions.
    _,bad=run(tokens,weights,2,wrong_pos=True)
    assert [x[0] for x in bad[48]]!=list(range(len(tokens)))
    assert [x[0] for x in c3[48]]==list(range(len(tokens)))
    print('PASS: 48 physical/52 cache slots, zero-entry and zero-exit identity, nonzero loop, prefix invariance, alias rejection, position contract')

if __name__=='__main__': main()
