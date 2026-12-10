"""Bounded fit-only reference greedy parity witness, CPU callback fixtures.
No CLI, no model load, no dispatch. Requires separately reviewed authority.
"""
import math,time
from segments import require,sha
CAP=17
EOS=120025
VOCAB=120832
CASES=(('FUSION_OFF','ALT_ARTICLE:141897','my-zh'),('L15_18_LOOP','ALT_ARTICLE:122440','zh-my'))
def checked(result,cap):
    tokens,stop,calls=result
    require(isinstance(tokens,list) and all(type(x)==int and 0<=x<VOCAB and x!=EOS for x in tokens),'token drift')
    require((stop=='EOS' and len(tokens)<cap) or (stop=='LENGTH' and len(tokens)==cap),'stop/cap drift')
    require(type(calls)==int and calls>=0,'visit count drift')
    return tokens,stop,calls
def compare(prompt,reference,segmented,clock=time.monotonic):
    """Callbacks use exact original greedy. Caller must independently reload
    matching pinned model/adapter between physical runs, bind lease and memory.
    No retries; early EOS means no segment boundary witness."""
    require(isinstance(prompt,list) and 0<len(prompt)<=2048-CAP and all(type(x)==int and 0<=x<VOCAB for x in prompt),'prompt scope')
    t=clock();full,why,calls=checked(reference(prompt,CAP,EOS),CAP);full_seconds=clock()-t
    t=clock();part,stop,c=checked(segmented(prompt,16,EOS),16)
    decisions=len(part)+(stop=='EOS');seg_calls=c
    if stop=='LENGTH':
        tail,stop,c=checked(segmented(prompt+part,1,EOS),1)
        part=part+tail;decisions+=len(tail)+(stop=='EOS');seg_calls+=c
    split_seconds=clock()-t
    require(all(math.isfinite(x) and x>=0 for x in (full_seconds,split_seconds)),'timing drift')
    full_decisions=len(full)+(why=='EOS')
    equal=full==part and why==stop and calls==seg_calls and full_decisions==decisions
    return dict(status='PASS_BOUNDARY_WITNESS' if equal and full_decisions==17 else 'HOLD_NO_BOUNDARY' if equal else 'HOLD_PARITY_MISMATCH',
      full_decisions=full_decisions,split_decisions=decisions,full_token_sha256=sha(full),split_token_sha256=sha(part),full_stop=why,split_stop=stop,
      full_routed_calls=calls,split_routed_calls=seg_calls,full_wall_seconds=full_seconds,split_wall_seconds=split_seconds)
