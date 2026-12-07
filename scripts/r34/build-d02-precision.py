"""R34 D02 fixed two-arm GGUF precision build. Requires CPU lease, exact D01 contract.
No inference/training. Source files read-only. All upgraded F16 slots must reproduce original Q4 bytes.
"""
import collections as C, concurrent.futures as CF, ctypes as ct, hashlib as H, json, math, os, pathlib as P, shutil, struct, sys, time
import numpy as np, gguf
R=P.Path.home()/'.cache/mt-pruning'
ROOT=R/'r34-c04-precision-v1'
def need(ok,msg):
    if not ok:raise ValueError(msg)
def file_sha(p):
    h=H.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def data_sha(a):
    h=H.sha256();v=memoryview(a).cast('B')
    for i in range(0,len(v),8<<20):h.update(v[i:i+(8<<20)])
    return h.hexdigest()
def save(p,j):
    with p.open('x') as f:json.dump(j,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def write_array(f,a):
    v=memoryview(a).cast('B')
    for i in range(0,len(v),8<<20):need(f.write(v[i:i+(8<<20)])==len(v[i:i+(8<<20)]),'short write')
def main(contract_sha):
    p=ROOT/'d01-admission.json';need(file_sha(p)==contract_sha,'D01 contract SHA')
    c=json.loads(p.read_bytes());need(c['id']=='R34_D01_C04_EQUAL_BYTE_PRECISION' and c['status']=='ADMITTED_BOUNDED_D02_BUILD_ONLY_D03_CONDITIONAL','contract status')
    lease=json.loads((P.Path.home()/'.cache/v100-shared-lease/lease.json').read_bytes())
    need(lease['project']=='mt-pruning-platform' and lease['kind']=='cpu' and lease['batch']==lease['unit']=='r34-c04-build-v1','CPU lease')
    need('/r34-c04-build-v1.service' in P.Path('/proc/self/cgroup').read_text(),'lease unit')
    need(file_sha(ROOT/'d01-prospective-panel.json')==c['panel']['sha256'],'panel')
    paths={k:R/v['path'] for k,v in c['source'].items()}
    for k in ('mask','quant_library','fusion','original'):
        v=c['source'][k];path=paths[k]
        need(path.is_file() and ('bytes' not in v or path.stat().st_size==v['bytes']),'source size '+k)
        actual=file_sha(path);need(actual==v['sha256'],'source hash '+k)
        print('SOURCE_SHA_PASS',k,actual,flush=True)
    mask=json.loads(paths['mask'].read_bytes())
    need(set(mask)=={str(i) for i in range(1,48)} and all(len(v)==len(set(v))==64 and min(v)>=0 and max(v)<128 for v in mask.values()),'mask')
    a=gguf.GGUFReader(paths['fusion']);b=gguf.GGUFReader(paths['original'])
    at={t.name:t for t in a.tensors};bt={t.name:t for t in b.tensors}
    need(len(at)==len(bt)==766 and set(at)==set(bt) and a.alignment==32,'inventory')
    layers=c['candidate']['expert_layers'];need(len(layers)==24,'layers')
    attention={f'blk.{l}.attn_{k}.weight' for l in range(48) for k in ('q','k','v','output')}
    need(len(attention)==192 and all(int(at[k].tensor_type)==1 for k in attention),'attention')
    banks={arm:{f'blk.{l}.ffn_{arm}_exps.weight' for l in layers} for arm in ('down','gate')}
    for ks in banks.values():
        for k in ks:
            x,y=at[k],bt[k];need(int(x.tensor_type)==12 and int(y.tensor_type)==1 and tuple(x.shape[:-1])==tuple(y.shape[:-1]) and x.shape[-1]==64 and y.shape[-1]==128,'expert geometry '+k)
    with paths['fusion'].open('rb') as f:header=f.read(a.data_offset)
    need(len(header)==a.data_offset==5128224,'header')
    lib=ct.CDLL(str(paths['quant_library']));q=lib.ggml_quantize_chunk
    q.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int64,ct.c_int64,ct.c_int64,ct.c_void_p];q.restype=ct.c_size_t
    bsbb={8:(32,34),12:(256,144),14:(256,210)}
    def quant(x,t):
        x=np.ascontiguousarray(x,dtype=np.float32);nr,nc=x.shape;bs,bb=bsbb[t]
        need(nc%bs==0 and np.isfinite(x).all(),'finite aligned input')
        out=np.empty((nr,nc//bs*bb),dtype=np.uint8)
        need(q(t,x.ctypes.data,out.ctypes.data,0,nr,nc,None)==out.nbytes,'native quantize length')
        # Check the exact output representation decodes to finite values, not a quality test.
        z=gguf.quants.dequantize(out,gguf.GGMLQuantizationType(t));need(z.shape==x.shape and np.isfinite(z).all(),'finite native quant')
        return out
    def aligned(n):return (n+31)//32*32
    def make_header(types):
        h=bytearray(header);off=0;expected={}
        for t in a.tensors:
            k=t.name;pos=int(t.field.offset);nb=len(k.encode())
            need(struct.unpack_from('<Q',h,pos)[0]==nb and h[pos+8:pos+8+nb]==k.encode(),'name '+k)
            nd=struct.unpack_from('<I',h,pos+8+nb)[0];need(nd==len(t.shape),'ndims')
            p=pos+8+nb+4+8*nd
            typ,oldoff=struct.unpack_from('<IQ',h,p);need(typ==int(t.tensor_type) and oldoff==t.data_offset-a.data_offset,'tensor-info '+k)
            new=types.get(k,typ);n=int(t.n_bytes)
            if new!=typ:
                bs,bb=bsbb[new];need(int(t.shape[0])%bs==0,'row geometry')
                n=math.prod(map(int,t.shape))//bs*bb
            struct.pack_into('<IQ',h,p,new,off)
            expected[k]=(new,off,n);off=aligned(off+n)
        need(sum(x[2] for x in expected.values())==c['candidate']['common_payload_bytes'],'payload')
        return h,expected,off+a.data_offset
    # Quantizer correctness on original fixed tiny witness is already D01-pinned; actual
    # full parity below is mandatory before completing an arm. No candidate chosen by outcome.
    outputs={};start=time.monotonic()
    need(shutil.disk_usage(ROOT).free>=c['build']['storage_extra_cap_bytes'],'disk budget')
    for arm in ('down','gate'):
        out=ROOT/(arm+'.gguf');tmp=ROOT/(arm+'.partial.gguf')
        need(not out.exists() and not tmp.exists(),'fresh output '+arm)
        types={k:8 for k in attention}|{k:14 for k in banks[arm]}
        h,expected,total=make_header(types)
        need(total<=c['source']['fusion']['bytes'] and total*2<=c['build']['storage_extra_cap_bytes'],'artifact budget')
        prior=gguf.GGUFReader(ROOT/'down.gguf') if arm=='gate' else None
        pt={t.name:t for t in prior.tensors} if prior else {}
        hashes={};parity={};t0=time.monotonic()
        with tmp.open('xb') as f, CF.ThreadPoolExecutor(max_workers=4) as pool:
            f.write(h)
            for t in a.tensors:
                k=t.name;typ,off,n=expected[k];need(f.tell()==a.data_offset+off,'offset '+k)
                hh=H.sha256()
                def emit(arr):
                    v=memoryview(arr).cast('B');hh.update(v);write_array(f,arr)
                if k in attention:
                    if prior:
                        emit(pt[k].data)
                    else:
                        for i in range(0,t.data.shape[0],256):emit(quant(t.data[i:i+256],8))
                elif k in banks[arm]:
                    l=int(k.split('.')[1]);y=bt[k]
                    def slot(i):
                        raw=y.data[mask[str(l)][i]];old=t.data[i]
                        q4=quant(raw,12)
                        need(np.array_equal(q4,old),'FULL_Q4_PROVENANCE_FAIL '+k+' slot '+str(i))
                        return quant(raw,14)
                    count=0
                    for arr in pool.map(slot,range(64)):emit(arr);count+=1
                    need(count==64,'slot count');parity[k]=count
                    print('BANK_PASS',arm,k,count,flush=True)
                else:emit(t.data)
                need(f.tell()==a.data_offset+off+n,'payload length '+k)
                hashes[k]=hh.hexdigest()
                f.write(bytes(aligned(n)-n))
            need(f.tell()==total,'file size');f.flush();os.fsync(f.fileno())
        # Separate full readback: tensor type, shape, byte offsets, actual byte hashes,
        # unchanged tensor hashes relative to source, and shared Q8 equivalence.
        rr=gguf.GGUFReader(tmp);rt={t.name:t for t in rr.tensors}
        need(len(rt)==766 and set(rt)==set(at) and rr.data_offset==a.data_offset,'readback inventory')
        need(tmp.stat().st_size==total and len(parity)==24 and sum(parity.values())==1536,'size/parity')
        same=0
        for k,t in rt.items():
            typ,off,n=expected[k]
            need(int(t.tensor_type)==typ and tuple(t.shape)==tuple(at[k].shape) and t.n_bytes==n and t.data_offset==rr.data_offset+off,'readback geometry '+k)
            s=data_sha(t.data);need(s==hashes[k],'readback hash '+k)
            if k not in types:
                need(s==data_sha(at[k].data),'untouched '+k);same+=1
            if prior and k in attention:need(s==data_sha(pt[k].data),'matched attention '+k)
        need(same==550,'untouched count')
        sha=file_sha(tmp);tmp.rename(out)
        receipt={'status':'ACTUAL_D02_GGUF_BUILD_PASS_NOT_QUALITY','arm':arm,'path':str(out),'sha256':sha,'bytes':total,'payload_bytes':sum(x[2] for x in expected.values()),'untouched':same,'changed':216,'full_q4_parity_banks':parity,'tensor_hashes':hashes,'seconds':time.monotonic()-t0,'contract_sha256':contract_sha,'source_sha256':{k:c['source'][k]['sha256'] for k in paths},'limits':'Actual native quantization and artifact identity only; no inference, kernel or translation qualification.'}
        save(ROOT/(arm+'-receipt.json'),receipt);outputs[arm]={k:receipt[k] for k in ('path','sha256','bytes','payload_bytes','untouched','changed','seconds')}
        print('ARM_COMPLETE',json.dumps(outputs[arm]),flush=True)
    need(outputs['down']['bytes']==outputs['gate']['bytes'],'equal file bytes')
    save(ROOT/'complete.json',{'status':'ACTUAL_D02_TWO_EQUAL_BYTE_MODELS_BUILT','arms':outputs,'contract_sha256':contract_sha,'seconds':time.monotonic()-start,'limits':'D03 separate actual native translation required.'})
    print('COMPLETE',json.dumps(outputs),flush=True)
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('usage: build-d02-precision.py CONTRACT_SHA')
    try:main(sys.argv[1])
    except Exception as e:
        print('FAILED',type(e).__name__,str(e),flush=True)
        if ROOT.is_dir() and not (ROOT/'failed.json').exists():save(ROOT/'failed.json',{'status':'FAIL_CLOSED_PRESERVED','type':type(e).__name__,'error':str(e)})
        raise
