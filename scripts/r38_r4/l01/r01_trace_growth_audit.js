// Independent CPU analysis of archived numerical trace data only.
function analyze(raw){
 const stages=["input","normalized","attention_residual","output"];
 const rows=raw.map(x=>{
  const visits=x.visits.map((v,i)=>({index:i,layer:v[0],visit:v[1],input:v[2],normalized:v[3],attention_residual:v[4],output:v[5],margin_full:v[6],margin_other:v[7],weight_max_abs:v[8],route_set_equal:v[9]}));
  const first={};for(const t of [1e-5,1e-4,1e-3,.002,.01]){let v=visits.find(v=>stages.some(s=>v[s]>t));first[t]=v?{layer:v.layer,visit:v.visit,stages:stages.filter(s=>v[s]>t),max:Math.max(...stages.map(s=>v[s]))}:null}
  const jumps=visits.filter(v=>v.index>0).map(v=>({layer:v.layer,visit:v.visit,input:v.input,output:v.output,delta:v.output-v.input,ratio:v.output/Math.max(v.input,1e-12)})).sort((a,b)=>b.delta-a.delta);
  const w=visits.filter(v=>v.weight_max_abs!==null);return {file:x.file,repeat:x.repeat,tokens:x.tokens,logit:x.logit,pass:x.logit<=.002,first,top3_absolute_growth:jumps.slice(0,3),max_weight_drift:Math.max(...w.map(v=>v.weight_max_abs)),min_route_margin:Math.min(...w.map(v=>Math.min(v.margin_full,v.margin_other))),route_set_changes:w.filter(v=>v.route_set_equal!==true).length,last_output:visits.at(-1).output,visits};
 });
 return {scope:"HISTORICAL_ACTUAL_CACHE_TRACE_CPU_STAGE_LOCALIZATION_NOT_CAUSAL_PROOF",count:rows.length,visit_count:rows.reduce((n,x)=>n+x.visits.length,0),rows};
}
