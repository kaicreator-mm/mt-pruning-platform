"""Descriptive paired group-bootstrap intervals, not product acceptance."""
from paired_metric import paired_summary, metric
import numpy as np


def paired_intervals(rows, *, role, control, candidate, expected_groups, seed, replicates=2000):
    if type(seed) is not int or not 0<=seed<2**32 or type(replicates) is not int or not 100<=replicates<=10000:
        raise ValueError('bootstrap configuration')
    rows=list(rows)
    result=paired_summary(rows,role=role,control=control,candidate=candidate,expected_groups=expected_groups)
    sb=metric()
    by={(r['arm'],r['group']):r for r in rows}
    # Separate deterministic streams for each direction; resample whole matched
    # groups, using the same indices for both arms and their reference.
    streams=np.random.SeedSequence(seed).spawn(2)
    for d,stream in zip(('zh-my','my-zh'),streams):
        groups=sorted(g for g,v in expected_groups.items() if v==d)
        n=len(groups)
        if n<2:raise ValueError('at least two independent groups per direction')
        ref=[by[control,g]['reference'] for g in groups]
        a=[by[control,g]['prediction'] for g in groups]
        b=[by[candidate,g]['prediction'] for g in groups]
        rng=np.random.default_rng(stream)
        samples=[]
        for indices in rng.integers(0,n,size=(replicates,n)):
            r=[ref[i] for i in indices]
            sa=sb.corpus_chrf([a[i] for i in indices],[r],word_order=2).score
            sc=sb.corpus_chrf([b[i] for i in indices],[r],word_order=2).score
            samples.append(sc-sa)
        lo,hi=np.quantile(samples,[.025,.975],method='linear')
        result['directions'][d]['paired_group_bootstrap']={'lower_95':float(lo),'upper_95':float(hi),'replicates':replicates,'groups':n}
    result['bootstrap']={'seed':seed,'method':'paired group percentile bootstrap; corpus chrF++ recomputed per draw',
                         'interpretation':'DESCRIPTIVE_UNADJUSTED_INTERVALS_NOT_ACCEPTANCE'}
    return result
