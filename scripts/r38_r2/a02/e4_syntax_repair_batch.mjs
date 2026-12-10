/* Offline candidate transformation only; no network, model, or data admission. */
import {createHash} from 'node:crypto';
import {readFileSync, mkdirSync, writeFileSync} from 'node:fs';
import {resolve, join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {repairRow} from './e4_syntax_repair.mjs';
const sha = b => createHash('sha256').update(b).digest('hex');
const check = (ok, message) => { if (!ok) throw Error(message); };
export function buildBatch(source, mapBytes, binding) {
  check(sha(source) === binding.source_sha256 && sha(mapBytes) === binding.map_sha256, 'input byte seal');
  const map = JSON.parse(mapBytes.toString('utf8'));
  check(map.schema === 'e4-syntax-repair-readback/v1', 'map schema');
  check(map.source_document === binding.source_document && map.source_revision === binding.source_revision, 'source identity');
  const rows = new TextDecoder('utf-8', {fatal:true}).decode(source).split(/\r?\n/u).filter(s => s.trim()).map(s => JSON.parse(s));
  check(rows.length === 400 && new Set(rows.map(x=>x.example_id)).size === 400, 'source coverage');
  check(map.records.length === 200 && new Set(map.records.map(x=>x.original_example_id)).size === 200, 'map coverage');
  const expected = new Map(map.records.map(x=>[x.original_example_id,x]));
  const result=[];
  for (const x of rows) {
    const a=expected.get(x.example_id), y=repairRow(x);
    check(Boolean(a)===Boolean(y), 'affected row mismatch');
    if (!y) continue;
    check(a.entity_id===y.entity_id && a.lineage_group_id===y.lineage_group_id && a.name_status===y.name_status && JSON.stringify(a.changed_fields)===JSON.stringify(y.changed_fields), 'row identity mismatch');
    const patch=Object.fromEntries(y.changed_fields.map(k=>[k,y.candidate[k]]));
    result.push({schema:'e4-syntax-repair-delta/v1',original_example_id:y.original_example_id,entity_id:y.entity_id,lineage_group_id:y.lineage_group_id,direction:x.direction,name_status:y.name_status,disposition:y.disposition,patch,original_row_sha256:sha(JSON.stringify(x))});
  }
  check(result.length===200 && result.filter(x=>x.direction==='zh-my').length===100 && result.filter(x=>x.direction==='my-zh').length===100, 'direction coverage');
  const output=Buffer.from(result.map(x=>JSON.stringify(x)).join('\n')+'\n','utf8');
  return {output,receipt:{schema:'e4-offline-syntax-repair-receipt/v1',source_document:binding.source_document,source_revision:binding.source_revision,source_sha256:binding.source_sha256,map_sha256:binding.map_sha256,output_sha256:sha(output),rows:400,candidates:200,zh_my:100,my_zh:100,status:'QUARANTINE_ONLY_NO_ADMISSION'}};
}
export function run(sourcePath,mapPath,bindingPath,outputDir){
  const {output,receipt}=buildBatch(readFileSync(sourcePath),readFileSync(mapPath),JSON.parse(readFileSync(bindingPath,'utf8')));
  // Exclusive directory, private file modes; a partial failure is not a sealed result.
  mkdirSync(outputDir,{mode:0o700});
  writeFileSync(join(outputDir,'candidates.jsonl'),output,{flag:'wx',mode:0o600});
  writeFileSync(join(outputDir,'receipt.json'),JSON.stringify(receipt,null,2)+'\n',{flag:'wx',mode:0o600});
  return receipt;
}
if (process.argv[1] && import.meta.url===pathToFileURL(resolve(process.argv[1])).href){
  check(process.argv.length===6,'usage: node e4_syntax_repair_batch.mjs source.jsonl map.json binding.json new-private-output-dir');
  console.log(JSON.stringify(run(...process.argv.slice(2)),null,2));
}
