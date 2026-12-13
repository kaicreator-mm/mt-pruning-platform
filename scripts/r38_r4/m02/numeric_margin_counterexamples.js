// Authored counterexamples on actual tokenizer lengths; no model probabilities or inference.
function run(geometry){
 const scenarios=["equal_token_likelihood","first_divergence_vs_suffix","eos_override","length_normalization_conflict"];
 const sum=x=>x.reduce((a,b)=>a+b,0);
 const result=[];
 for(const g of geometry){
  for(const scenario of scenarios){
   const a=Array(g.good_tokens).fill(-2),b=Array(g.bad_tokens).fill(-2);
   let ae=-2,be=-2;const k=g.shared_prefix;
   if(scenario==="first_divergence_vs_suffix"){
    a[k]=-1;b[k]=-2;
    for(let i=k+1;i<a.length;i++)a[i]=-3;
    for(let i=k+1;i<b.length;i++)b[i]=-1;
   }else if(scenario==="eos_override"){a[k]=-1;b[k]=-2;ae=-15;be=-.1;}
   else if(scenario==="length_normalization_conflict"){
    for(let i=k;i<a.length;i++)a[i]=-2.08;
    for(let i=k;i<b.length;i++)b[i]=-2;
   }
   if(!a.slice(0,k).every((x,i)=>x===b[i]))throw Error("prefix inconsistency");
   const margin={first:a[k]-b[k],content_sum:sum(a)-sum(b),content_mean:sum(a)/a.length-sum(b)/b.length,total_sum:sum(a)+ae-sum(b)-be,total_mean:(sum(a)+ae)/(a.length+1)-(sum(b)+be)/(b.length+1),eos:ae-be};
   const sign=x=>Math.abs(x)<1e-10?0:Math.sign(x);
   result.push({case:g.case,family:g.family,scenario,good_content:a,bad_content:b,good_eos:ae,bad_eos:be,margin,signs:Object.fromEntries(Object.entries(margin).map(([k,v])=>[k,sign(v)]))});
  }
 }
 return result;
}
// run(geometry.rows) using pinned numeric_pair_geometry_cpu.json
