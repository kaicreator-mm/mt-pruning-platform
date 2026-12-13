"""Local paired research scoring. Semantic adjudication explicitly remains separate."""
import json,sys,re,collections
import sacrebleu
from sacrebleu.metrics import CHRF
def score(rows):
    out=[]
    metric=CHRF(char_order=6,word_order=2,beta=2)
    for row in rows:
        hyp,ref=row['hypothesis'],row['reference']
        out.append({'chrfpp':metric.sentence_score(hyp,[ref]).score,'exact':hyp==ref,'digit_multiset_diff':collections.Counter(re.findall(r'\d+',hyp))!=collections.Counter(re.findall(r'\d+',ref)),'eos':row['eos'],'capped':row['capped'],'semantic_status':'PENDING_SOURCE_GROUNDED_REVIEW'})
    return {'sacrebleu':sacrebleu.__version__,'metric':'chrF++ char6 word2 beta2','rows':out}
if __name__=='__main__':print(json.dumps(score(json.load(sys.stdin)),sort_keys=True))
