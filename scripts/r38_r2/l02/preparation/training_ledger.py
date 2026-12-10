"""CPU-prepared durable training ledger; no lease acquisition or dispatch."""
import hashlib
import io
import json
import os
from pathlib import Path
import torch


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def exclusive(path, data):
    with path.open('xb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    sync_dir(path.parent)


class TrainingLedger:
    def __init__(self, root, binding, schedule, *, create=False):
        self.root = Path(root)
        self.schedule = tuple(schedule)
        if not self.schedule or len(self.schedule)>1800 or any(not isinstance(s,str) or len(s)!=64 or any(c not in '0123456789abcdef' for c in s) for s in self.schedule):
            raise ValueError('schedule pins')
        self.header = canonical({'schema':'l02-training-ledger/v1','binding':binding,'schedule':self.schedule})
        self.identity = sha(self.header)
        if create:
            self.root.mkdir(mode=0o700)
            sync_dir(self.root.parent)
            exclusive(self.root/'header.json', self.header)
        if (self.root/'header.json').read_bytes()!=self.header:
            raise ValueError('ledger identity mismatch')

    def scan(self):
        if (self.root/'header.json').read_bytes()!=self.header:
            raise ValueError('ledger identity mismatch')
        entries={p.name for p in self.root.iterdir()}-{'header.json'}
        previous=self.identity; done=[]
        for i, schedule_sha in enumerate(self.schedule,1):
            name=f'{i:04d}'; folder=self.root/name
            if name not in entries: break
            entries.remove(name)
            if not folder.is_dir() or {p.name for p in folder.iterdir()}!={'attempt.json','checkpoint.pt','result.json'}:
                raise ValueError(f'consumed incomplete step {i}: HOLD')
            attempt=(folder/'attempt.json').read_bytes()
            expected=canonical({'identity':self.identity,'step':i,'schedule_sha256':schedule_sha,'previous':previous})
            if attempt!=expected: raise ValueError('attempt identity')
            raw=(folder/'result.json').read_bytes(); result=json.loads(raw)
            if result.get('attempt_sha256')!=sha(attempt) or result.get('checkpoint_sha256')!=sha((folder/'checkpoint.pt').read_bytes()):
                raise ValueError('result binding')
            previous=sha(raw); done.append(result)
        if entries: raise ValueError('noncontiguous or unexpected ledger entries')
        return done,previous

    def reserve(self):
        done,previous=self.scan(); i=len(done)+1
        if i>len(self.schedule): raise ValueError('step budget exhausted')
        folder=self.root/f'{i:04d}';folder.mkdir(mode=0o700);sync_dir(self.root)
        exclusive(folder/'attempt.json',canonical({'identity':self.identity,'step':i,'schedule_sha256':self.schedule[i-1],'previous':previous}))
        return i

    def finish(self, step, adapter, optimizer, metrics):
        folder=self.root/f'{step:04d}'
        if not 1<=step<=len(self.schedule) or {p.name for p in folder.iterdir()}!={'attempt.json'}:
            raise ValueError('not a fresh reserved step')
        raw=(folder/'attempt.json').read_bytes(); a=json.loads(raw)
        if a.get('identity')!=self.identity or a.get('step')!=step or a.get('schedule_sha256')!=self.schedule[step-1]:
            raise ValueError('attempt identity')
        buf=io.BytesIO();torch.save({'identity':self.identity,'step':step,'adapter':adapter.state_dict(),'optimizer':optimizer.state_dict(),'cpu_rng':torch.get_rng_state()},buf)
        data=buf.getvalue(); receipt=canonical({'attempt_sha256':sha(raw),'checkpoint_sha256':sha(data),'metrics':metrics})
        exclusive(folder/'checkpoint.pt',data);exclusive(folder/'result.json',receipt)
        return sha(receipt)

    def restore(self, adapter, optimizer):
        done,_=self.scan(); i=len(done)
        if not i: return 0
        data=(self.root/f'{i:04d}'/'checkpoint.pt').read_bytes()
        if sha(data)!=done[-1]['checkpoint_sha256']: raise ValueError('checkpoint changed')
        ck=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
        if ck['identity']!=self.identity or ck['step']!=i: raise ValueError('checkpoint identity')
        adapter.load_state_dict(ck['adapter'],strict=True);optimizer.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['cpu_rng'])
        return i
