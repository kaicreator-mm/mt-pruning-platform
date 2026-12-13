// CPU metadata comparison of archived W1 records, not a semantic assessment.
function analyze(rows){
 const groups={};for(const x of rows)(groups[x.batch+"/"+x.record.direction]??=[]).push(x);
 const pairs=[];
 for(const [key,g] of Object.entries(groups)){
  const b=g.find(x=>x.arm==="BASE");if(!b||g.filter(x=>x.arm==="BASE").length!==1)throw Error("base identity");
  for(const x of g.filter(x=>x.arm!=="BASE")){
   const a=x.record,r=b.record;
   if(a.group_sha256!==r.group_sha256||a.reference_sha256!==r.reference_sha256||a.token_record_sha256!==r.token_record_sha256)throw Error("pair identity mismatch");
   pairs.push({batch:x.batch,direction:a.direction,arm:x.arm,base_sha256:b.sha256,arm_sha256:x.sha256,identical_hypothesis:a.hypothesis_sha256===r.hypothesis_sha256,complete:a.eos&&!a.capped&&r.eos&&!r.capped,delta_chrFpp:a.chrfpp-r.chrfpp,base_digit_flag:r.digit_multiset_diff,arm_digit_flag:a.digit_multiset_diff,base_tokens:r.generated_tokens,arm_tokens:a.generated_tokens,base_seconds:r.seconds,arm_seconds:a.seconds,elapsed_ratio:a.seconds/r.seconds,seconds_per_token_ratio:(a.seconds/a.generated_tokens)/(r.seconds/r.generated_tokens),semantic_status:a.semantic_status});
  }
 }
 return {scope:"HISTORICAL_W1_GENERATION_METADATA_ONLY_NO_SOURCE_SEMANTIC_VERDICT",source_count:rows.length,group_count:Object.keys(groups).length,pairs,summary:{total:pairs.length,identical:pairs.filter(x=>x.identical_hypothesis).length,complete:pairs.filter(x=>x.complete).length,capped:pairs.filter(x=>!x.complete).length,digit_flags_persist:pairs.filter(x=>x.base_digit_flag&&x.arm_digit_flag).length,complete_positive:pairs.filter(x=>x.complete&&x.delta_chrFpp>0).length,complete_negative:pairs.filter(x=>x.complete&&x.delta_chrFpp<0).length,complete_zero:pairs.filter(x=>x.complete&&x.delta_chrFpp===0).length}};
}
// Call analyze(rows) with the original readback rows in the companion JSON.
