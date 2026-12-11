"""Read-only V4 history gate. No model load, GPU, or successor writes.

Production caller must authenticate live authority and hold the original
controller lock; historical verification does not itself authorize dispatch.
The comment callback must supply exact unedited GitHub bodies or fail closed.
"""
import hashlib
import json
from pathlib import Path

from successor_boundary import canonical, digest, metadata, require

V3_ADMISSION = 7591505732
V3_CLOSURE = 'd56e1d4c5817d965ce0fc85ca24df853602a1b507cb574db80346f7b13c8e03f'
V3_TERMINAL = '20ebc1981a52eeaca4fa5a4049beed5440e05c1a5f56310cde9176055ce715e5'
V3_CHAIN = 'd5559c7bc972479b485e98b2120d82783e99da98d1619fd96e7aab83515c81df'
LAST_EXTERNAL = dict(comment=7601706334,
    body_sha256='5054bf33cc3a8a097fdd908cd667e6953094d383fdbf7f0e7fb0ba1bc5f8c4fe',
    seal_sha256='322343b06b96bb2986a9f4de16650b586732e2515f0cd3c2893bed3194f92029')
RELEASE_LABEL = 'OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_FORMAL_GROUP_RELEASE\n'


def file_hash(path):
    require(path.is_file() and not path.is_symlink(), 'historical regular file')
    return digest(path.read_bytes())


def closure(ctrl, out):
    result = {}
    for prefix, root in (('controller',ctrl),('request',out)):
        require(root.is_dir() and not root.is_symlink(), 'historical root')
        for path in root.rglob('*'):
            require(not path.is_symlink(), 'historical symlink')
            if path.is_file():
                result[prefix+'/'+path.relative_to(root).as_posix()] = file_hash(path)
            else:
                require(path.is_dir(), 'historical unsupported entry')
    return result


def verify_v3_history(v3, p, *, comment):
    """Verify all historical roots and reuse exact V3 state/release reconciler.

    v3 must be imported from the exact approved source closure BEFORE calling;
    caller validates that closure and prior live authority separately. No change
    of v3 globals, model/runtime/roles or original paths. No output text leaves
    source custody. Returns metadata-only 66 bytes and verified history.
    """
    require([r['index'] for r in p['rows']] == list(range(1,193)), 'plan order')
    roots = ((v3.OLD_CTRL,v3.OLD_OUT,v3.OLD_ADMISSION),
             (v3.V2_CTRL,v3.V2_OUT,v3.V2_ADMISSION),
             (v3.CTRL,v3.OUT,V3_ADMISSION))
    maps = [closure(ctrl,out) for ctrl,out,_ in roots]
    old = v3.read(v3.CODE/'actual-formal-partial-v1.json')
    require(v3.file_hash(v3.CODE/'actual-formal-partial-v1.json')==v3.OLD_EVIDENCE
            and len(maps[0])==143 and maps[0]==old['file_hashes'], 'V1 closure')
    require(len(maps[1])==98 and v3.sha(maps[1])==v3.V2_CLOSURE, 'V2 closure')
    require(len(maps[2])==961 and v3.sha(maps[2])==V3_CLOSURE
            and maps[2]['controller/terminal.json']==V3_TERMINAL, 'V3 closure')
    require({x.name for x in v3.CTRL.iterdir() if x.is_dir()}=={f'{i:03}' for i in range(21,67)}
            and {x.name for x in v3.OUT.iterdir() if x.is_dir()}=={f'{i:03}' for i in range(20,67)}, 'V3 root coverage')
    terminal = v3.read(v3.CTRL/'terminal.json')
    require(terminal==dict(status='HOLD_NO_REPLAY', error_type='ValueError', completed=65,
        reserved_leases=66,reserved_requests=67, attempted_segment_records=270,
        sealed_segments=270,sealed_decisions=3890,external=LAST_EXTERNAL,
        seal_chain_sha256=V3_CHAIN), 'V3 terminal counters')
    releases = v3.base.releases()
    refused = v3.read(v3.OLD_CTRL/'012/attempt.json')
    require(refused['index']==refused['slot']==12 and refused['admission']==v3.OLD_ADMISSION
            and refused['identity_sha256']==v3.sha(v3.identity(p['rows'][11]))
            and not any(r.get('batch')==refused['batch'] for r in releases), 'historic refusal')
    seals=[]; previous=None; units=set()
    for i in range(1,66):
        ctrl,_,admission = roots[0 if i<=11 else 1 if i<=19 else 2]
        slot=i if i<=11 else i+1; row=p['rows'][i-1]
        d=ctrl/f'{slot:03}'; seg=v3.segment_dir(row)
        att=v3.read(d/'attempt.json'); w=v3.read(d/'worker.json'); prior=v3.read(d/'prior.json')
        z=v3.read(d/'seal.json'); ext=v3.read(d/'external.json')
        require(att['index']==i and att['slot']==slot and att['admission']==admission
                and att['group_index']==0 and att['identity_sha256']==v3.sha(v3.identity(row)), 'historical attempt identity')
        require(v3.read(d/'worker-attempt.json')==dict(attempt_sha256=v3.sha(att),lease=w['lease']), 'historical worker attempt')
        got=v3.reconcile(seg,row['lease_groups'][0],att,w,releases,prior,att['prior_manifest_sha256'])
        got.update(index=i,group_index=0,metric_sha256=v3.METRIC_PIN,
            attempt_sha256=file_hash(d/'attempt.json'),worker_sha256=file_hash(d/'worker.json'),
            worker_attempt_sha256=file_hash(d/'worker-attempt.json'))
        require(got==z and z['metric_sha256']==w['metric_sha256']==v3.METRIC_PIN
                and z['lease'] not in units and z['terminal_sha256'] is not None, 'historical seal')
        body=RELEASE_LABEL+canonical(dict(admission=admission,slot=slot,previous_external=previous,
            seal_sha256=v3.sha(z),seal=z)).decode()
        require(comment(ext['comment'])==body and digest(body.encode())==ext['body_sha256']
                and ext['seal_sha256']==v3.sha(z), 'external seal chain')
        v3.terminal_check(seg,z['terminal_sha256'])
        seals.append(z); units.add(z['lease']); previous=ext
    require(v3.sha(seals)==V3_CHAIN and previous==LAST_EXTERNAL
            and sum(s['segments'] for s in seals)==270
            and sum(s['actual_decisions'] for s in seals)==3890, 'inherited totals')
    root=v3.OUT/'066'; seg=v3.segment_dir(p['rows'][65])
    require(seg.root==root/'segments' and set(root.iterdir())=={seg.root}
            and set(seg.root.iterdir())=={seg.root/'request.json'}, 'metadata-only logical66')
    raw=(seg.root/'request.json').read_bytes(); identity=v3.identity(p['rows'][65])
    metadata(raw,identity)
    require(not (v3.CTRL/'067').exists() and not (v3.OUT/'067').exists()
            and not any(r.get('batch')=='r38-r2-l01-formal-recovery-v3-067' for r in releases), 'unexpected physical067')
    return dict(seals=seals,external=previous,request66=raw,identity66=identity,
                closure_sha256=[v3.sha(m) for m in maps])
