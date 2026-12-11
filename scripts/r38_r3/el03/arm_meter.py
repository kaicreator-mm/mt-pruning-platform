"""Exact logical operation budget and per-arm timing for the L3 witness.
Counters cover top-level full forwards, fixed cache appends and backward;
they are not GPU kernel, FLOP or physical expert-call measurements.
"""
import time
from collections import Counter

CONTROL={'reference':1,'window':1,'logits':2,'cache_append':3,'rewind':1,'reset':1}
ACTIVE={'reference':2,'window':6,'logits':4,'cache_append':3,'rewind':1,'reset':1,'backward':1}
EXPECTED={k:dict(CONTROL if k in ('SINGLE','SHARED') else ACTIVE)
          for k in ('SINGLE','SHARED','PAR_ROUTER','LOOP_ROUTER')}

class ArmMeter:
    def __init__(self,arm,check_resource):
        self.arm=arm;self.count=Counter();self.check=check_resource
        self.started=time.monotonic();self.closed=False
        if hasattr(check_resource,'begin_arm'):check_resource.begin_arm(arm)
        else:check_resource()
    def call(self,name,fn,*args,**kw):
        if self.closed or self.count[name]>=EXPECTED[self.arm].get(name,0):
            raise ValueError('arm operation budget: '+self.arm+' '+name)
        self.count[name]+=1
        self.check()
        result=fn(*args,**kw)
        self.check()
        return result
    def finish(self):
        if self.closed or dict(self.count)!=EXPECTED[self.arm]:
            raise ValueError('arm operation coverage: '+self.arm)
        self.closed=True
        resource=self.check.end_arm(self.arm) if hasattr(self.check,'end_arm') else None
        return dict(operations=dict(self.count),wall_seconds=time.monotonic()-self.started,
                    resource=resource,resource_scope='ARM_CUDA_PEAK' if resource is not None else 'FIXTURE_ONLY')
