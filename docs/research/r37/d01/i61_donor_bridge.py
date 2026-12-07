"""Generate a prospective isolated donor-enabled I61 bridge from the exact source.
No model load/monkey-patch; only D01 research feasibility, not D03 authorization."""
import ast
import hashlib
import pathlib
import sys

SOURCE_SHA = 'a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35'

def generate(source):
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA:
        raise ValueError('unexpected I61 source')
    s=source.decode('utf-8')
    def replace(old,new):
        nonlocal s
        if s.count(old)!=1:raise ValueError('ambiguous bridge insertion')
        s=s.replace(old,new,1)
    replace('from torch.utils.checkpoint import checkpoint\n',
            'from torch.utils.checkpoint import checkpoint\nfrom detached_donor import add_detached_donor\n')
    replace(' def forward(self,x):\n  shape=x.shape;v=x.reshape(-1,2048);',
            ' def forward(self,x,donor=None,alpha=0.0):\n  shape=x.shape;v=x.reshape(-1,2048);')
    replace('  return (z+self.shared(v)).reshape(shape)',
            '  if alpha != 0.0:z=add_detached_donor(z,v,donor,alpha)\n  return (z+self.shared(v)).reshape(shape)')
    replace(' def forward(self,x):\n  b,n,_=x.shape;',
            ' def forward(self,x,donor=None,alpha=0.0):\n  b,n,_=x.shape;')
    replace('  x=x+self.o(z);return x+self.mlp(self.n2(x))',
            '  x=x+self.o(z);h=self.n2(x)\n  if alpha==0.0:return x+self.mlp(h)\n  return x+self.mlp(h,donor,alpha)')
    replace(' def hidden(self,t,grad=False):',' def hidden(self,t,grad=False,*,donor=None,alpha=0.0):\n  if not math.isfinite(alpha) or not 0<=alpha<=0.5:raise ValueError("invalid alpha")\n  if alpha!=0.0 and donor is None:raise ValueError("missing donor")')
    replace('  for layer in self.blocks:x=checkpoint(layer,x,use_reentrant=False) if grad else layer(x)',
            '  for i,layer in enumerate(self.blocks):\n   if i==15 and alpha!=0.0:\n    x=checkpoint(layer,x,donor,alpha,use_reentrant=False) if grad else layer(x,donor,alpha)\n   else:x=checkpoint(layer,x,use_reentrant=False) if grad else layer(x)')
    replace(' def forward(self,t,last_only=True,grad=False):\n  x=self.hidden(t,grad)',
            ' def forward(self,t,last_only=True,grad=False,*,donor=None,alpha=0.0):\n  x=self.hidden(t,grad,donor=donor,alpha=alpha)')
    ast.parse(s)
    return s

def method_subset(source, names):
    """Extract exact named methods for CPU fixtures, no production weight constructors."""
    t=ast.parse(source)
    out={}
    for cls in t.body:
        if isinstance(cls,ast.ClassDef) and cls.name in names:
            for fn in cls.body:
                if isinstance(fn,ast.FunctionDef) and fn.name in names[cls.name]:
                    out[cls.name+'.'+fn.name]=ast.get_source_segment(source,fn)
    if set(out)!={a+'.'+b for a,v in names.items() for b in v}:raise ValueError('method set')
    return out

if __name__=='__main__':
    data=pathlib.Path(sys.argv[1]).read_bytes()
    result=generate(data)
    pathlib.Path(sys.argv[2]).write_text(result)
    print('GENERATED_SHA256',hashlib.sha256(result.encode()).hexdigest())
