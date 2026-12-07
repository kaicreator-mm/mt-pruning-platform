"""C04 design feasibility: native quantizer on a fixed tiny subset of actual source weights.
Read only, no model artifact, no inference. Run using pinned gguf-py and native library.
"""
import ctypes as ct, hashlib as H, json, pathlib as P
import numpy as np, gguf
R=P.Path.home()/'.cache/mt-pruning'
F=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf'
T=R/'gguf-r20-r1/k128-f16.gguf'
M=R/'r28-mask-design/out/mask-robust64.json'
L=R/'r20-r1/build/bin/libggml-base.so.1.1.0'
def sha(b):return H.sha256(b).hexdigest()
def main():
    maskraw=M.read_bytes();assert sha(maskraw)=='b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3'
    mask=json.loads(maskraw);assert set(mask)=={str(i) for i in range(1,48)} and all(len(v)==len(set(v))==64 and min(v)>=0 and max(v)<128 for v in mask.values())
    a={t.name:t for t in gguf.GGUFReader(F).tensors}; b={t.name:t for t in gguf.GGUFReader(T).tensors}
    assert len(a)==len(b)==766 and set(a)==set(b)
    layers=sorted(int(k.split('.')[1]) for k,x in a.items() if k.endswith('ffn_down_exps.weight') and int(x.tensor_type)==12)
    assert len(layers)==24
    lib=ct.CDLL(str(L)); q=lib.ggml_quantize_chunk
    q.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int64,ct.c_int64,ct.c_int64,ct.c_void_p];q.restype=ct.c_size_t
    def quant(x,t):
        x=np.ascontiguousarray(x,dtype=np.float32);nr,nc=x.shape;bs,bb={8:(32,34),12:(256,144),14:(256,210)}[t]
        assert nc%bs==0 and np.isfinite(x).all()
        out=np.empty((nr,nc//bs*bb),dtype=np.uint8)
        n=q(t,x.ctypes.data,out.ctypes.data,0,nr,nc,None)
        assert n==out.nbytes
        z=gguf.quants.dequantize(out,gguf.GGMLQuantizationType(t))
        assert z.shape==x.shape and np.isfinite(z).all()
        err=float(np.linalg.norm(z-x)/max(np.linalg.norm(x),1e-20))
        return out,err
    rows=[]
    for l in (6,15,30,40):
        assert l in layers
        for role in ('down','gate'):
            k=f'blk.{l}.ffn_{role}_exps.weight';x=a[k];y=b[k]
            assert int(x.tensor_type)==12 and int(y.tensor_type)==1 and tuple(x.shape[:-1])==tuple(y.shape[:-1])
            for slot in (0,63):
                original=mask[str(l)][slot];raw=y.data[original,:4,:];old=x.data[slot,:4,:]
                q4,e4=quant(raw,12);q6,e6=quant(raw,14)
                rows.append({'layer':l,'role':role,'slot':slot,'original_id':original,'q4_exact_bytes':bool(np.array_equal(q4,old)),'source_f16_sha256':sha(raw.tobytes()),'q4_error':e4,'q6_error':e6})
    attn=[]
    for l in (0,15,47):
        for role in ('q','output'):
            k=f'blk.{l}.attn_{role}.weight';x=a[k];assert int(x.tensor_type)==1
            raw=x.data[:4,:];_,e=quant(raw,8);attn.append({'layer':l,'role':role,'q8_relative_weight_error':e})
    down_delta=24*64*2048*768//256*(210-144)
    attn_saving=905969664*(64-34)//32
    assert down_delta==622854144 and attn_saving==849346560
    print(json.dumps({'status':'ACTUAL_TINY_NATIVE_QUANTIZATION_PROVENANCE_SCREEN','library_sha256':sha(L.read_bytes()),'mask_sha256':sha(maskraw),'q4_down_layers':layers,'rows':rows,'q4_exact_count':sum(x['q4_exact_bytes'] for x in rows),'q6_lower_error_count':sum(x['q6_error']<x['q4_error'] for x in rows),'attention_q8':attn,'bytes':{'fusion_payload':11288874752,'attention_saving':attn_saving,'q6_upgrade_cost_each_arm':down_delta,'equal_payload_each_arm':11288874752-attn_saving+down_delta,'gross_net_saving':attn_saving-down_delta},'limits':'Fixed 16 expert slices of four rows, six attention slices. Q4 byte witness for sampled original slots only, not full provenance. Weight error vs source, not functional or translation error. No model build/training/inference.'},sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
