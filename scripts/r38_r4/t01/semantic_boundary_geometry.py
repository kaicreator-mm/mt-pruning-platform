"""Validate an explicitly selected semantic boundary in token arrays.

Pure geometry checks only, no tokenizer, corpus, fit binding, authority decision,
or training entry. A separate semantic reviewer must establish that the
alternative is factually wrong at the selected boundary.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Boundary:
    position: int
    correct: int
    wrong: int

def validate_boundary(prompt, correct, wrong, position, *, vocab=120818, eos=120025, max_context=2048):
    if type(vocab) is not int or type(eos) is not int or not 0 <= eos < vocab or type(max_context) is not int or max_context<2:
        raise ValueError('invalid token geometry')
    def seq(x, name):
        if type(x) not in (list,tuple) or not x or any(type(i) is not int or not 0<=i<vocab for i in x):
            raise ValueError(name+' token IDs')
        return tuple(x)
    p,c,w=seq(prompt,'prompt'),seq(correct,'correct'),seq(wrong,'wrong')
    # Chat templates may contain EOS delimiters in prompts. Only response EOS is constrained.
    if c[-1]!=eos or w[-1]!=eos or eos in c[:-1] or eos in w[:-1]:
        raise ValueError('exactly one final response EOS required')
    if len(p)+max(len(c),len(w))>max_context:
        raise ValueError('context overflow; do not silently truncate')
    if type(position) is not int or not 0<=position<min(len(c),len(w))-1:
        raise ValueError('content boundary required; EOS is a separate objective')
    if c[:position]!=w[:position] or c[position]==w[position]:
        raise ValueError('identical causal prefix and distinct next token required')
    return Boundary(position,c[position],w[position])

def self_test():
    p=[9,120025,10];c=[2,3,4,120025];w=[2,3,5,120025]
    assert validate_boundary(p,c,w,2)==Boundary(2,4,5)
    assert validate_boundary(p,[4,120025],[5,120025],0)==Boundary(0,4,5)
    assert validate_boundary(p,c,w,2,max_context=7)==Boundary(2,4,5)
    neg=[
      (p,c,w,1,{}),(p,c,[8,3,5,120025],2,{}),(p,c,[2,3,4,120025],2,{}),
      (p,c,[2,3,120025],2,{}),(p,[2,120025,4,120025],w,2,{}),
      (p,c,[2,3,5],2,{}),(p,c,w,True,{}),(p,c,w,-1,{}),
      (p,c,[2,3,120818,120025],2,{}),(p,c,[2,3,True,120025],2,{}),
      ([],c,w,2,{}),(p,c,w,2,{'max_context':6}),
      (p,c,w,2,{'eos':120818}),(p,c,w,2,{'max_context':True})
    ]
    for a,b,d,i,kw in neg:
        try:validate_boundary(a,b,d,i,**kw)
        except ValueError:pass
        else:raise AssertionError('invalid boundary accepted')
    print('PASS 3 positive + 14 negative token-geometry fixtures; semantic qualification not asserted')
if __name__=='__main__':self_test()
