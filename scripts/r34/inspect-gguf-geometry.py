"""Inspect GGUF v3 metadata/tensor geometry without reading model weight payload.
Usage: python scripts/r34/inspect-gguf-geometry.py MODEL...
Supported payload accounting: F32/F16/Q4_K/Q6_K. Fail closed for other tensor types.
"""
import collections, hashlib, json, math, pathlib, struct, sys
FORMATS={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
BLOCK={0:(1,4),1:(1,2),12:(256,144),14:(256,210)}
def inspect(path):
    p=pathlib.Path(path)
    with p.open('rb') as f:
        def n(fmt):
            b=f.read(struct.calcsize('<'+fmt))
            return struct.unpack('<'+fmt,b)[0]
        def s(keep=True):
            size=n('Q')
            if size>=1<<30:raise ValueError('string too long')
            if keep:return f.read(size).decode('utf8')
            f.seek(size,1)
        def val(t,keep=True):
            if t in FORMATS:return n(FORMATS[t])
            if t==8:return s(keep)
            if t==9:
                et=n('I');count=n('Q')
                if count>=2_000_000:raise ValueError('array too long')
                if keep and count<=64:return [val(et) for _ in range(count)]
                if et in FORMATS:f.seek(count*struct.calcsize('<'+FORMATS[et]),1)
                else:
                    for _ in range(count):val(et,False)
                return {'count':count,'type':et}
            raise ValueError('metadata type '+str(t))
        if f.read(4)!=b'GGUF' or n('I')!=3:raise ValueError('GGUF v3 required')
        nt=n('Q');nk=n('Q');metadata={}
        for _ in range(nk):
            k=s();t=n('I');keep=k.startswith(('hy_v3.','general.architecture','general.name','general.file_type','general.quantization_version','tokenizer.ggml.model','tokenizer.ggml.pre','tokenizer.ggml.bos_token_id','tokenizer.ggml.eos_token_id','tokenizer.ggml.padding_token_id','tokenizer.ggml.tokens','tokenizer.ggml.merges'))
            v=val(t,keep)
            if keep:metadata[k]=v
        roles=collections.defaultdict(lambda:{'tensors':0,'elements':0,'payload_bytes':0,'types':{}})
        blocks=set();names=set()
        def classify(k):
            if k=='token_embd.weight':return 'embedding'
            if k=='output.weight':return 'lm_head'
            if 'norm' in k:return 'norm'
            if 'ffn_gate_inp' in k or 'exp_probs_b' in k:return 'router'
            if '_exps.' in k:return 'routed_expert'
            if '_shexp.' in k:return 'shared_expert'
            if '.attn_' in k:return 'attention'
            if '.ffn_' in k:return 'dense_ffn'
            return 'other'
        for _ in range(nt):
            k=s();nd=n('I');dims=[n('Q') for _ in range(nd)];typ=n('I');off=n('Q')
            if k in names or not dims:raise ValueError('invalid tensor')
            names.add(k)
            if k.startswith('blk.'):blocks.add(int(k.split('.')[1]))
            count=math.prod(dims);bs,bb=BLOCK[typ]
            if dims[0]%bs:raise ValueError('unaligned row')
            role=roles[classify(k)]
            role['tensors']+=1;role['elements']+=count;role['payload_bytes']+=count//bs*bb
            role['types'][str(typ)]=role['types'].get(str(typ),0)+1
        end=f.tell();f.seek(0);header_sha=hashlib.sha256(f.read(end)).hexdigest()
    return {'name':p.name,'file_bytes':p.stat().st_size,'header_sha256':header_sha,'tensor_count':nt,'block_ids':sorted(blocks),'metadata':metadata,'roles':dict(roles),'elements':sum(x['elements'] for x in roles.values()),'payload_bytes':sum(x['payload_bytes'] for x in roles.values()),'limits':'Header geometry only; no weight payload hash or inference. File bytes include metadata/alignment. Tensor elements include norm/router; not active parameters.'}
if __name__=='__main__':
    if len(sys.argv)<2:raise SystemExit('usage: MODEL...')
    print(json.dumps([inspect(p) for p in sys.argv[1:]],ensure_ascii=False,sort_keys=True))
