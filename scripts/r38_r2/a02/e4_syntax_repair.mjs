/* Pure syntax-only E4 repair; never qualifies a name or changes the original row. */
export function repairRow(x) {
  if(x.role!=="QUARANTINE_CANDIDATE_ONLY")throw Error("role");
  const re=/^\(\s*(['"])([^'"\r\n]+)\1\s*,\s*(['"])(SUGGESTED_TRANSLITERATION)\3\s*\)(.+)$/u;
  const m=x.entity_zh_name.match(re);
  if(!m)return null;
  const old=x.entity_zh_name, name=m[2]+m[5];
  const field=x.direction==="zh-my"?"source_text":x.direction==="my-zh"?"target_text":null;
  if(!field)throw Error("direction");
  const other=field==="source_text"?"target_text":"source_text";
  if(x[field].split(old).length!==2||x[other].includes(old)||x.translation_note.includes(old))throw Error("unexpected name placement");
  const y={...x,entity_zh_name:name,[field]:x[field].replace(old,()=>name)};
  if(/\(\s*['"][^'"\r\n]+['"]\s*,\s*['"][A-Z_]{3,}['"]\s*\)/u.test(y.entity_zh_name+y.source_text+y.target_text+y.translation_note))throw Error("residual marker");
  return {schema:"e4-syntax-repair-candidate/v1",original_example_id:x.example_id,entity_id:x.entity_id,lineage_group_id:x.lineage_group_id,changed_fields:["entity_zh_name",field],name_status:m[4],disposition:"QUARANTINE_SYNTAX_ONLY_MASTER_AND_RIGHTS_HOLD",candidate:y};
}
