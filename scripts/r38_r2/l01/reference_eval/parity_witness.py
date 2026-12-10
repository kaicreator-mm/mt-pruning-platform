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
    full_decisions=len(full)+(why=='EOS')
    # Determine the exact first-segment outcome implied by the unsplit
    # reference. EOS on decision17 is outside the first16 decisions.
    prefix_stop='EOS' if why=='EOS' and full_decisions<=16 else 'LENGTH'
    prefix_tokens=full if prefix_stop=='EOS' else full[:16]
    prefix_decisions=min(full_decisions,16)
    prefix_ok=(part==prefix_tokens and stop==prefix_stop and decisions==prefix_decisions)
    # For original greedy, every decision adds one full-prefix forward
    # with fixed routed visits per token for this arm. Infer the expected
    # prefix visit count from the full run, without inventing a tolerance.
    full_positions=full_decisions*len(prompt)+full_decisions*(full_decisions-1)//2
    prefix_positions=prefix_decisions*len(prompt)+prefix_decisions*(prefix_decisions-1)//2
    prefix_ok=prefix_ok and c*full_positions==calls*prefix_positions
    if prefix_ok and stop=='LENGTH':
        tail,stop,c=checked(segmented(prompt+part,1,EOS),1)
        part=part+tail;decisions+=len(tail)+(stop=='EOS');seg_calls+=c
    split_seconds=clock()-t
    require(all(math.isfinite(x) and x>=0 for x in (full_seconds,split_seconds)),'timing drift')
    equal=prefix_ok and full==part and why==stop and calls==seg_calls and full_decisions==decisions
    return dict(status='PASS_BOUNDARY_WITNESS' if equal and full_decisions==17 else 'HOLD_NO_BOUNDARY' if equal else 'HOLD_PARITY_MISMATCH',
      full_decisions=full_decisions,split_decisions=decisions,full_token_sha256=sha(full),split_token_sha256=sha(part),full_stop=why,split_stop=stop,
      full_routed_calls=calls,split_routed_calls=seg_calls,full_wall_seconds=full_seconds,split_wall_seconds=split_seconds)
