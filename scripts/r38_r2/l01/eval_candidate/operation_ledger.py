"""Bounded operation attempts and observed resource accounting."""
from admission import durable,require

class OperationLedger:
    def __init__(self,out,caps,snapshot):
        self.out=out
        self.caps=dict(caps)
        self.calls=dict.fromkeys(caps,0)
        self.snapshot=snapshot
        self.index=0
        self.phase='reserved'
    def call(self,kind,label,fn):
        require(kind in self.caps and self.calls[kind]<self.caps[kind],'operation cap '+kind)
        self.phase=label
        self.calls[kind]+=1
        self.index+=1
        prefix=f'op-{self.index:03}'
        durable(self.out/(prefix+'.attempt.json'),dict(kind=kind,label=label,calls=dict(self.calls)))
        before=self.snapshot()
        result=fn()
        after=self.snapshot()
        durable(self.out/(prefix+'.result.json'),dict(before=before,after=after))
        return result
