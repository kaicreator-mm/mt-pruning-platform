"""Independent rank/weight validation of an observed native step."""
import math,sys
def need(x,m):
 if not x:raise ValueError(m)
def validate(trace,path,n,mask,layers=48):
 width=96 if path=="compact96" else 128
 for l in range(1,layers):
  key=lambda t:f"{t}-{l}"
  sel=trace[key("ffn_moe_probs_biased")];probs=trace[key("ffn_moe_probs")]
  ids=trace[key("ffn_moe_topk")];weights=trace[key("ffn_moe_weights_scaled")]
  allowed=mask[str(l)] if path=="masked128" else list(range(width))
  for t in range(n):
   ii=ids[t*8:t*8+8];ww=weights[t*8:t*8+8]
   need(all(i==int(i) and int(i) in allowed for i in ii) and len(set(ii))==8,"route IDs")
   ii=list(map(int,ii));x=sel[t*width:(t+1)*width];p=probs[t*width:(t+1)*width]
   need(all(0<=v<=1 for v in p),"probabilities")
   need(max((x[i] for i in allowed if i not in ii),default=-math.inf)-min(x[i] for i in ii)<=1e-6,"selected rank")
   den=max(math.fsum(p[i] for i in ii),6.103515625e-5)
   need(all(abs(w-p[i]/den*2.826)<=1e-6 for w,i in zip(ww,ii)),"unbiased normalized weights")
def selftest():
 mask={"1":list(range(1,97))};p=[.5]*128;s=[float(128-i) if i in mask["1"] else -math.inf for i in range(128)]
 x={"ffn_moe_probs_biased-1":s,"ffn_moe_probs-1":p,"ffn_moe_topk-1":list(range(1,9)),"ffn_moe_weights_scaled-1":[2.826/8]*8}
 validate(x,"masked128",1,mask,layers=2)
 for k,v in (("ffn_moe_topk-1",list(range(2,10))),("ffn_moe_weights_scaled-1",[0.]*8),("ffn_moe_topk-1",list(range(8)))):
  try:validate(dict(x,**{k:v}),"masked128",1,mask,layers=2)
  except ValueError:pass
  else:raise AssertionError("rank/weight negative")
 print("PASS synthetic native rank and unbiased-weight checks +3 negatives; actual backend NOT_RUN")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
