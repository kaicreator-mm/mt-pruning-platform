// Read-only CPU analysis of actual archived contrast panel.
function analyze(original){
 const rows=original.rows;
 if(rows.length!==24||original.training_steps!==0||original.free_generation_requests!==0||original.promotion_eligible!==false)throw Error("unexpected panel");
 const pairs=[];
 for(const r of rows){
  if(r.arm==="BASE")continue;
  const b=rows.find(x=>x.case===r.case&&x.arm==="BASE");
  if(!b||b.direction!==r.direction||b.family!==r.family)throw Error("base identity");
  const [g,w]=r.alternatives,[bg,bw]=b.alternatives;
  if(g.label!=="correct"||w.label!=="wrong"||g.tokens!==bg.tokens||w.tokens!==bw.tokens)throw Error("alternative identity");
  const dg=g.content_mean_logp-bg.content_mean_logp,dw=w.content_mean_logp-bw.content_mean_logp;
  const dmargin=r.content_margin-b.content_margin;
  if(Math.abs(dmargin-(dg-dw))>1e-10)throw Error("decomposition");
  const dcontentSum=(g.sum_logp-g.eos_logp)-(w.sum_logp-w.eos_logp)-((bg.sum_logp-bg.eos_logp)-(bw.sum_logp-bw.eos_logp));
  const deos=(g.eos_logp-w.eos_logp)-(bg.eos_logp-bw.eos_logp);
  if(Math.abs((r.sum_margin-b.sum_margin)-dcontentSum-deos)>1e-9)throw Error("EOS decomposition");
  pairs.push({case:r.case,direction:r.direction,family:r.family,arm:r.arm,good_tokens:g.tokens,wrong_tokens:w.tokens,delta_good_content_mean:dg,delta_wrong_content_mean:dw,delta_content_margin:dmargin,delta_total_mean_margin:r.mean_margin-b.mean_margin,delta_content_sum_margin:dcontentSum,delta_eos_margin:deos,delta_total_sum_margin:r.sum_margin-b.sum_margin,delta_correct_top1:g.top1_correct-bg.top1_correct,delta_premature_eos_max:g.premature_eos_max_logp-bg.premature_eos_max_logp,correct_eos_rank:g.eos_rank,wrong_eos_rank:w.eos_rank,base_content_margin:b.content_margin,arm_content_margin:r.content_margin});
 }
 const agg=[];const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
 for(const arm of [...new Set(pairs.map(x=>x.arm))])for(const d of ["all","zh-my","my-zh"]){
  const g=pairs.filter(x=>x.arm===arm&&(d==="all"||x.direction===d));agg.push({arm,direction:d,n:g.length,good:mean(g.map(x=>x.delta_good_content_mean)),wrong:mean(g.map(x=>x.delta_wrong_content_mean)),margin:mean(g.map(x=>x.delta_content_margin)),positive_margin:g.filter(x=>x.delta_content_margin>0).length,correct_content_improved:g.filter(x=>x.delta_good_content_mean>0).length,mean_eos_margin_delta:mean(g.map(x=>x.delta_eos_margin)),max_abs_eos_margin_delta:Math.max(...g.map(x=>Math.abs(x.delta_eos_margin)))});
 }
 return {scope:"EXISTING_ACTUAL_DEVELOPMENT_CONTRAST_SCORE_DECOMPOSITION_NOT_GENERATION",pairs,aggregate:agg,all_correct_preferred:rows.every(x=>x.mean_margin>0&&x.sum_margin>0&&x.content_margin>0),all_eos_rank1:rows.every(x=>x.alternatives.every(y=>y.eos_rank===1))};
}
// analyze(original) using original field of companion result.
