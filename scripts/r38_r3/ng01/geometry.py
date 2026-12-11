"""Static PLE table accounting; no tensor/model loads."""
from math import isqrt,ceil
def prime(n):
    return n>=2 and (n==2 or n%2 and all(n%d for d in range(3,isqrt(n)+1,2)))
def table(config):
    c=config.get('text_config',config)
    h=(c['ngram_size']-1)*c['heads_per_ngram']
    assert c['ple_embed_dim']%h==0 and len(c['ple_layer_ids'])==1
    n=c['ngram_vocab_size_base']-1;sizes=[]
    while len(sizes)<h:
        n+=1
        if prime(n):sizes.append(n)
    div=c['make_ngram_vocab_size_divisible_by']
    rows=ceil(sum(sizes)/div)*div
    dim=c['ple_embed_dim']//h
    return dict(heads=h,head_dim=dim,prime_sizes=sizes,padded_rows=rows,parameters=rows*dim,fp16_bytes=rows*dim*2)
def proposed():
    # Historical layout retained only for matched accounting, not collision qualification.
    rows=2*8192+2*32768;dim=32;concat=4*dim;hidden=2048
    table=rows*dim;projections=2*concat*hidden;norm=hidden
    total=table+projections+norm
    return dict(rows=rows,head_dim=dim,table_parameters=table,key_value_parameters=projections,query_norm_parameters=norm,total_parameters=total,fp16_payload_bytes=2*total,fp32_payload_bytes=4*total,linear_macs_per_token=projections,hash_heads=4,baseline_deployed_bytes=11294002976,deployed_bytes_with_fp16_payload=11294002976+2*total,minimum_reclaimed_bytes=2*total)
