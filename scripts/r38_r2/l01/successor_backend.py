"""V4 source backend, requires a separately authenticated entry and controller lock.
No CLI or standalone admission. Never retries a worker or external POST.
"""
import json
import subprocess
import time
from successor_boundary import canonical, digest, require, DEADLINE, METADATA_SHA
from successor_journal import exclusive, sync_dir
from successor_worker import paths
from successor_history import LAST_EXTERNAL, verify_v3_history


class SourceBackend:
    def __init__(self, v3, journal, history, cid, authority, elapsed):
        self.v3=v3; self.j=journal; self.cid=cid; self.live_authority=authority; self.elapsed=elapsed
        self.out,self.ctrl=paths(v3)
        require(journal.root==self.ctrl and len(history['seals'])==65 and history['external']==LAST_EXTERNAL,
                'source entry identity')
        require(digest(history['request66'])==METADATA_SHA, 'import pin')
        self.history=history; self.seals=list(history['seals']); self.ext=history['external']
        self.wait_key=None; self.wait_deadline=None; self.plan_pin=None
        self.out.mkdir(mode=0o700,exist_ok=False); sync_dir(self.out.parent)

    def authority(self, plan_pin):
        require(self.plan_pin is None or self.plan_pin==plan_pin,'plan authority drift')
        self.plan_pin=plan_pin
        return self.live_authority(self.cid,plan_pin)

    def guard(self,s,row,gi):
        v=self.v3; key=(row['index'],gi)
        if key!=self.wait_key:
            self.wait_key=key; self.wait_deadline=time.monotonic()+v.WAIT_CAP
        v.wait_admissible(self.elapsed,s.leases,row['index'],s.segments,s.decisions,s.completed,
                          DEADLINE,wait_deadline=self.wait_deadline)
        # Match V3: project only at a new matched-group boundary, not after
        # consuming a partial lease of the next request. All hard guards above
        # still run for every group, including gi > 0.
        if gi==0 and s.completed%6==0:
            v.progress(self.elapsed(),s.leases,s.completed)
        v.base.snapshot()

    def segment(self,row):
        return self.v3.Segments(self.out/f"{row['index']:03}"/'segments',self.v3.identity(row),limit=640,eos=self.v3.EOS)

    def open_request(self,row,*,imported):
        v=self.v3; seg=self.segment(row); i=row['index']
        require(i==self.j.state.completed+1 and imported==(i==66),'request cursor')
        seg.root.parent.mkdir(mode=0o700,exist_ok=False); sync_dir(self.out)
        if imported:
            raw=(self.ctrl/'imported-request-066.json').read_bytes()
            require(raw==self.history['request66'] and digest(raw)==METADATA_SHA,'import byte drift')
            seg.root.mkdir(mode=0o700,exist_ok=False); sync_dir(seg.root.parent)
            exclusive(seg.root/'request.json',raw)
            require(seg.state()['segments']==0 and seg.state()['stop'] is None,'import state')
        else:
            seg.create()

    def execute_reconciled(self,row,gi,group,slot,attempt):
        v=self.v3; s=self.j.state; i=row['index']; seg=self.segment(row)
        require(s.leases==slot and self.j.attempt==attempt and s.pending==(group['segments'],group['segments']*16),'reserved slot')
        require(self.authority(self.plan_pin)==self.j.admission_sha,'pre-launch authority drift')
        body=v.base.comment(self.ext['comment'])
        require(digest(body.encode())==self.ext['body_sha256'],'external predecessor drift')
        prior=v.manifest(seg); pin=v.sha(prior)
        if gi:
            prev=self.seals[-1]
            require(prev['index']==i and prev['group_index']==gi-1 and prev['terminal_sha256'] is None
                    and prior==prev['manifest'] and pin==prev['manifest_sha256'],'sealed prefix drift')
        else:
            require(prior['segment_count']==0 and prior['stop'] is None,'fresh request prefix')
            if i==66:require(prior['files']=={'request.json':METADATA_SHA},'import manifest drift')
        st=v.verify(seg,prior,trusted_manifest_sha256=pin)
        require(st['stop'] is None and len(st['tokens'])==group['start_decision'],'source prefix')
        d=self.ctrl/f'{slot:03}'; d.mkdir(mode=0o700,exist_ok=False); sync_dir(self.ctrl)
        batch=f'r38-r2-l01-formal-recovery-v4-{slot:03}'
        att=dict(slot=slot,admission=self.cid,batch=batch,index=i,group_index=gi,group=group,
            prompt_tokens=row['prompt_tokens'],identity_sha256=v.sha(v.identity(row)),prior_manifest_sha256=pin,
            outer_deadline_epoch=DEADLINE,journal_attempt_sha256=attempt)
        v.write(d/'prior.json',prior); v.write(d/'attempt.json',att)
        # Final guard after reservation: refuse, never wait/replay a consumed slot.
        require(time.monotonic()<=self.wait_deadline and time.time()+11100<=DEADLINE
                and self.elapsed()+11100<=v.WALL_CAP,'pre-launch deadline')
        v.base.guard_idle(); v.host_check(); require(v.cpu_load()<6.0,'CPU busy'); v.base.snapshot()
        code=v.STAGE/'reference-grouped-recovery-v4'/'successor_entry.py'
        cmd=[str(v.base.LEASE),'run','--holder',batch,'--project','mt-pruning-platform','--batch',batch,
             '--kind','gpu','--max-minutes','180','--hold-akg-lock','--',str(v.base.PYTHON),'-I','-B','-X',
             'pycache_prefix='+str(v.STAGE/'kv-no-pyc-v1'),str(code),'worker',str(self.cid),str(slot)]
        with (d/'stdout').open('xb') as o,(d/'stderr').open('xb') as e:
            rc=subprocess.run(cmd,stdout=o,stderr=e).returncode
        require(rc==0,'lease/worker failed: HOLD no replay')
        w=v.read(d/'worker.json'); wa=v.read(d/'worker-attempt.json')
        require(wa==dict(attempt_sha256=v.sha(att),lease=w['lease']) and w['metric_sha256']==v.METRIC_PIN,'worker identity')
        z=v.reconcile(seg,group,att,w,v.base.releases(),prior,pin)
        require(z['lease'] not in {x['lease'] for x in self.seals},'lease reuse')
        terminal=z['terminal_sha256'] is not None
        require((seg.root.parent/'terminal.json').exists()==terminal,'terminal presence')
        if terminal:v.terminal_check(seg,z['terminal_sha256'])
        z.update(index=i,group_index=gi,metric_sha256=v.METRIC_PIN,attempt_sha256=v.file_hash(d/'attempt.json'),
                 worker_sha256=v.file_hash(d/'worker.json'),worker_attempt_sha256=v.file_hash(d/'worker-attempt.json'))
        v.write(d/'seal.json',z)
        ext=v.external_seal(self.cid,slot,z,self.ext); v.write(d/'external.json',ext)
        self.seals.append(z); self.ext=ext
        return dict(attempt_sha=attempt,index=i,slot=slot,group_index=gi,terminal=terminal,
                    segments=z['segments'],decisions=z['actual_decisions'],seal_sha=v.sha(z),release_sha=z['release_sha256'])

    def final_reconcile(self,state):
        v=self.v3; last={}; ext=self.history['external']; units={z['lease'] for z in self.history['seals']}
        rr=v.base.releases()
        require(len(self.seals)==state.leases-1 and state.completed==192 and state.reserved_requests==193,'final totals')
        require(sum(z['segments'] for z in self.seals)==state.segments and sum(z['actual_decisions'] for z in self.seals)==state.decisions,'final segment totals')
        require({p.name for p in self.out.iterdir()}=={f'{i:03}' for i in range(66,193)},'request roots')
        require({p.name for p in self.ctrl.iterdir() if p.is_dir()}=={f'{i:03}' for i in range(67,state.leases+1)},'physical roots')
        require(len(list(self.ctrl.glob('*.attempt.json')))==len(list(self.ctrl.glob('*.sealed.json')))==state.leases-66,'journal counts')
        p=v.config()
        inherited=verify_v3_history(v,p,comment=v.base.comment)
        require(inherited==self.history,'historical final drift')
        for slot,z in enumerate(self.seals[65:],67):
            i=z['index']; row=p['rows'][i-1]; seg=self.segment(row); d=self.ctrl/f'{slot:03}'
            j=v.read(self.ctrl/f'{slot:03}.sealed.json'); a=v.read(d/'attempt.json'); e=v.read(d/'external.json')
            require(a['index']==i and a['slot']==slot and a['admission']==self.cid and a['group_index']==z['group_index']
                    and a['journal_attempt_sha256']==j['attempt_sha']==v.file_hash(self.ctrl/f'{slot:03}.attempt.json'),'final attempt identity')
            require(j['seal_sha']==v.sha(z) and j['release_sha']==z['release_sha256'] and v.read(d/'seal.json')==z,'final journal seal')
            require(all(v.file_hash(d/f)==z[k] for f,k in [('attempt.json','attempt_sha256'),('worker.json','worker_sha256'),('worker-attempt.json','worker_attempt_sha256')]),'final receipt bytes')
            require(z['lease'] not in units,'duplicate release');units.add(z['lease'])
            release=[r for r in rr if r.get('unit')==z['lease']]
            require(len(release)==1 and v.sha(release[0])==z['release_sha256'] and release[0]['rc']==0 and release[0]['tree_terminated'] is True,'final release')
            body=v.base.comment(e['comment']); require(digest(body.encode())==e['body_sha256'] and e['seal_sha256']==v.sha(z)
                and body.startswith('OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_FORMAL_GROUP_RELEASE\n')
                and json.loads(body.split('\n',1)[1])==dict(admission=self.cid,slot=slot,previous_external=ext,seal_sha256=v.sha(z),seal=z),'final external chain')
            require(v.sha(z['manifest'])==z['manifest_sha256'] and all(v.file_hash(seg.root/k)==h for k,h in z['manifest']['files'].items()),'final prefix bytes')
            if i in last:
                prev=last[i];require(prev['terminal_sha256'] is None and z['group_index']==prev['group_index']+1 and all(z['manifest']['files'].get(k)==h for k,h in prev['manifest']['files'].items()),'final prefix chain')
            else:require(z['group_index']==0,'initial group')
            last[i]=z;ext=e
        require(ext==self.ext and set(last)==set(range(66,193)),'complete external chain')
        for i,z in last.items():
            seg=self.segment(p['rows'][i-1]);v.verify(seg,z['manifest'],trusted_manifest_sha256=z['manifest_sha256'])
            require(z['terminal_sha256'] is not None,'missing terminal');v.terminal_check(seg,z['terminal_sha256'])
