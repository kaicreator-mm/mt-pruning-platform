import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtempSync,writeFileSync,readFileSync,statSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {buildBatch,run} from '../../../scripts/r38_r2/a02/e4_syntax_repair_batch.mjs';
const sha=b=>createHash('sha256').update(b).digest('hex');
function fixture(){
  const records=[],rows=[];
  for(let i=0;i<400;i++){
    const direction=i%2===0?'zh-my':'my-zh',name=i<200?"('示例', 'SUGGESTED_TRANSLITERATION')村":"普通村",field=direction==='zh-my'?'source_text':'target_text';
    const row={example_id:'EX-'+i,entity_id:'E-'+i,lineage_group_id:'LG-'+i,role:'QUARANTINE_CANDIDATE_ONLY',direction,entity_zh_name:name,source_text:'test',target_text:'test',translation_note:'test'};row[field]='前往'+name+'。';rows.push(row);
    if(i<200)records.push({original_example_id:row.example_id,entity_id:row.entity_id,lineage_group_id:row.lineage_group_id,changed_fields:['entity_zh_name',field],name_status:'SUGGESTED_TRANSLITERATION'});
  }
  const source=Buffer.from(rows.map(x=>JSON.stringify(x)).join('\n')+'\n');
  const map=Buffer.from(JSON.stringify({schema:'e4-syntax-repair-readback/v1',source_document:'doc',source_revision:'rev',records}));
  return {source,map,binding:{source_document:'doc',source_revision:'rev',source_sha256:sha(source),map_sha256:sha(map)}};
}
test('complete 400/200, both directions and byte receipt',()=>{const f=fixture(),r=buildBatch(f.source,f.map,f.binding);assert.equal(r.receipt.candidates,200);assert.equal(r.receipt.output_sha256,sha(r.output));const rows=r.output.toString().trim().split('\n').map(JSON.parse);assert.equal(rows[0].patch.source_text,'前往示例村。');assert.equal(rows[1].patch.target_text,'前往示例村。');assert.ok(rows.every(x=>x.disposition.startsWith('QUARANTINE')));});
test('reject changed input bytes',()=>{const f=fixture();assert.throws(()=>buildBatch(Buffer.concat([f.source,Buffer.from(' ')]),f.map,f.binding),/input byte seal/);});
test('reject incorrect revision',()=>{const f=fixture();assert.throws(()=>buildBatch(f.source,f.map,{...f.binding,source_revision:'wrong'}),/source identity/);});
test('reject row identity drift even when new map hash matches',()=>{const f=fixture(),m=JSON.parse(f.map);m.records[0].entity_id='bad';const mb=Buffer.from(JSON.stringify(m));assert.throws(()=>buildBatch(f.source,mb,{...f.binding,map_sha256:sha(mb)}),/row identity mismatch/);});
test('exclusive private outputs and exact readback',()=>{const f=fixture(),dir=mkdtempSync(join(tmpdir(),'e4-test-'));try{const paths=['source','map','binding'].map(x=>join(dir,x));writeFileSync(paths[0],f.source);writeFileSync(paths[1],f.map);writeFileSync(paths[2],JSON.stringify(f.binding));const output=join(dir,'new');const r=run(...paths,output);assert.equal(sha(readFileSync(join(output,'candidates.jsonl'))),r.output_sha256);assert.equal(statSync(output).mode&0o777,0o700);assert.equal(statSync(join(output,'receipt.json')).mode&0o777,0o600);assert.throws(()=>run(...paths,output),/EEXIST/);}finally{rmSync(dir,{recursive:true,force:true});}});
