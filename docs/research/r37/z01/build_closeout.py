"""Exact bounded R37.1 archival synthesis; no model/measurement execution."""
import hashlib as H,json,pathlib as P,sys
ROOT=P.Path(__file__).resolve().parents[4]
R=ROOT/'docs/research/r37';LEDGER=ROOT/'docs/research/experience/hy-mt3-r27-r32.jsonl'
OLD='f0ac92723afc352fe13dd7515fa4040281312273687b4e5b65d7720ccc3445b1'
BASE='993b1d05f621a221162de1ff235652f6ecd8af68'
COMMON='9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc'
URL='https://github.com/kaicreator-mm/mt-pruning-platform'
def require(v,msg):
 if not v:raise ValueError(msg)
def sha(b):return H.sha256(b).hexdigest()
def load(p,h=None):
 b=(R/p).read_bytes()
 if h:require(sha(b)==h,'source identity '+p)
 return json.loads(b)
def serial(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def validate_terminal(t):
 require(t['base']==BASE and t['task']==57 and t['native_blocked_by']==list(range(45,57)),'native gate')
 expected={45:('D01',7487820877),46:('N01',7494500895),47:('L01',7487865794),48:('D02',7495304804),49:('D03',7511681636),50:('D04',7515889739),51:('A01',7517228178),52:('L02',7517264906),53:('N02',7517267231),54:('C01',7517608822),55:('Q01',7517624723),56:('Q02',7517626784)}
 rows=t['predecessors'];require(len(rows)==12 and {x['issue'] for x in rows}==set(expected),'all terminals')
 for x in rows:
  require((x['task'],x['receipt'])==expected[x['issue']] and x['state']=='closed','terminal identity')
  skip=x['issue'] in (52,53,55,56)
  require(x['state_reason']==('not_planned' if skip else 'completed'),'closure reason')
  require(x['execution']==('NOT_RUN' if skip else 'ACTUAL_SCOPED_TASK'),'actual versus skip')
  require(x['disposition'].startswith('SKIPPED_' if skip else 'COMPLETE_SCOPED_'),'disposition')
  require((x['merge'] is None and x['snapshot']==BASE) if skip else (x['merge']==x['snapshot'] and len(x['merge'])==40),'merge/snapshot identity')
  require(len(x['receipt_body_sha256'])==64 and all(c in '0123456789abcdef' for c in x['receipt_body_sha256']),'receipt digest')
 return rows
def validate_prefix(b):
 require(b.endswith(b'\n') and sha(b)==OLD,'historical ledger byte identity')
 x=[json.loads(s) for s in b.splitlines()]
 require([v['id'] for v in x]==[f'EXP-{i:03d}' for i in range(1,296)],'historical ledger order')
def assemble():
 t=load('z01/native-terminal-snapshot.json');rows=validate_terminal(t)
 c=load('d02/common-research-contract.json',COMMON)
 a=load('a01/decision.json','41cbbe00c848f021cd9d87b798d1e4653e3b861812b0a1e61e5020fbcf35d1d8')
 co=load('c01/decision.json','2ba434f25d5ce33a624230bc7b29772408ce28fe74d34785638733058c63cf4b')
 d1=load('d01/d01-terminal.json');l=load('l01/recipient-router-mapping-result.json','d76b454e082c22edee0103f7e11f41abbfee18442b90fa3300dca96e6b3428f3')
 n=load('n01/n01-terminal.json')
 d3=load('d03/evidence/d03-execution-result.json','223983477f21d7f7dfafc69d4f6d43aafe61ec715cf55e220ea00dcd59761bc9')
 p=load('d03/evidence/preflight-result.json','2e8f721f4e2c8a70c7cb3a23317018b9690800da5e0ae4de727810282900c2a3')
 d4=load('d04/evidence/d04-execution-result.json','a8e6cd86febd297c203abd979a45e4bbd59f3605abd348130f66adfa0e76ca1f')
 score=load('d04/evidence/score-result.json','0eb90baac1f1e320aa137cfa89a84012f5e36040d9e94a2494da6383b3e1bbf4')
 require(c['status']=='FROZEN_RESEARCH_ONLY' and a['status']=='NO_GO' and co['selected_candidate'] is None and co['status']=='NO_GO_ZERO_CANDIDATES','scope')
 require(d3['status']=='COMPLETE_MATCHED_TRAINING_AND_PHYSICAL_EXPORTS' and p['status']=='PASS' and d4['status']=='NO_GO','actual outcomes')
 require(d4['generation_requests_sent']==294 and all(not v['pass'] for v in d4['comparisons'].values()),'D04')
 require(d3['direct']['model_sha256']==d4['arms']['direct']['model_sha256'] and d3['donor']['model_sha256']==d4['arms']['donor']['model_sha256'],'models')
 require(d4['arms']['fusion']['model_sha256']==c['models']['student']['sha256']==a['anchor']['model_sha256'],'anchor')
 refs={x['task']:f"{URL}/issues/{x['issue']}#issuecomment-{x['receipt']}" for x in rows}
 new=[]
 def entry(stage,level,obs,dec,transfer,limits,ev):
  new.append(dict(id=f'EXP-{296+len(new):03d}',stage=stage,evidence_level=level,observation=obs,decision=dec,transfer=transfer,limits=limits,evidence=[{'url':v} for v in ev]))
 entry('R37 D01 actual detached L15 donor feasibility','ACTUAL_CPU_PROBE_AND_FIXTURES_NOT_TRANSLATION_QUALITY',
  'Two exposed ALT training sources, four live phases with nonzero detached deleted-expert contribution; fixed ten-state batch loads 13 vs scalar17; CPU residual reduction observed. '+str(d1['fixed_candidate'])+'.',
  'D01 accepted scoped engineering feasibility; no standalone quality claim.',
  'Preserve current student state, frozen teacher Top8 weights, no renormalization, exact alpha-zero bypass and bounded extra expert calls; separate proxy from actual output quality.',
  'Historical exposed diagnostic states; cache warmup confounds scalar/batch timing; original full-model training not run at D01.',
  [refs['D01'],f'{URL}/blob/{BASE}/docs/research/r37/d01/d01-terminal.json'])
 entry('R37 L01 actual recipient-router shared-bank diagnostic','ACTUAL_ARCHIVED_STATE_DIAGNOSTIC_NOT_PHYSICAL_TIE',
  f"Fixed L15/L16; fit observed slots {l['fit_observed_slots']}/64; diagnostic mapped residual zh-my {l['summary']['zh-my/archival_diagnostic']['fit_mapped']:.6f}, my-zh {l['summary']['my-zh/archival_diagnostic']['fit_mapped']:.6f} vs zero 1; zero better-than-zero sources in either group. Potential gross payload {l['gross_recipient_bank_bytes_if_actually_removed']} bytes, not saved.",
  'NO_GO_NO_SUPPORTED_SHARED_BANK_CANDIDATE; L02 skipped.',
  'Require supported expert mapping and zero/no-transfer controls before committing actual tying; count unique stored payload only after real removal.',
  'Historical prefill captures, fixed pair, no learned state transfer, no runtime tying or decode; not a universal Loop refutation.',
  [refs['L01'],refs['L02']])
 entry('R37.1 N01 actual source-only conditional-memory eligibility','ACTUAL_INDEPENDENT_SOURCE_COVERAGE_NOT_MODEL_QUALITY',
  'Fixed 12 seeds,32 ordinary/dir,5 surface hits/dir, usable3/32 zh-my and2/32 my-zh vs8/32 required; unrelated challenge8/8 rejected per direction. Compound entity and prime-minister false matches. No learned contextual gate.',
  'NO_GO_COVERAGE; N02 skipped; preserve all exposures.',
  'Measure source-grounded usable coverage on predeclared unbiased source roles before retrieval training; superficial substring hits and rejection of absent keys are not context disambiguation.',
  'LLM source author, not human gold; fixed table only, no translation/inference or general memory refutation.',
  [refs['N01'],refs['N02'],f'{URL}/issues/46#issuecomment-7491357476'])
 entry('R37.1 D02 actual qualified research contract','ACTUAL_INDEPENDENT_RESEARCH_DATA_QUALIFICATION_AND_RECONSTRUCTION',
  '110 fit55/dir (54 ALT reference,56 local K128 targets),96 independent research eval fresh32/dir retention16/dir; bounded historical index39851 strings plus2400 Wave01 source-only records;253 candidate reads,96 accepted. Exact reconstruction zero mismatches; frozen contract '+COMMON+'.',
  'Research tier admitted, #13 formal private/human qualification deferred to Q02 only; no further data replenishment.',
  'Separate target-specific source/reference faithfulness and lawful data identity from exact tokens; article, lexical near/reverse and exposure-role isolation before outputs, retain rejected exposures, separate research from product qualification.',
  'Bounded lexical checks not exhaustive semantic duplicates or pretraining decontamination; independent same-account LLM not human gold. No new Wave01 target permission assumed.',
  [refs['D02'],f'{URL}/issues/48#issuecomment-7491933493',f'{URL}/issues/30#issuecomment-7491409853'])
 entry('R37.1 D03 actual real-model preflight','ACTUAL_REAL_MODEL_FIT_ONLY_PREFLIGHT',
  'Actual alpha-zero bit-equal logits and672/672 gradients, zero provider calls; nonzero L15 donor norm4.445676, <=7 deleted expert calls/token, current state recomputation and checkpoint replay verified; finite update changed672 tensors. Actual max253-token fit sequence peak11380 MiB,61.1s; projected215.85 GPU min with margin.',
  'PASS scoped real-model execution feasibility, not translation benefit; bounded two-arm training admitted.',
  'Real checkpoint recomputation, exact identity/gradient parity, maximum-length actual memory, authenticated resume and actual optimizer update precede matched training.',
  'Preflight only two fit sequences; no independent translation output or general convergence claim.',
  [refs['D03'],f'{URL}/blob/{BASE}/docs/research/r37/d03/evidence/preflight-result.json'])
 ratio=d3['donor']['wall_seconds']/d3['direct']['wall_seconds']
 entry('R37.1 D03 actual matched training and pure K64 export','ACTUAL_REAL_MODEL_TRAINING_AND_PHYSICAL_EXPORT_NOT_QUALITY',
  f"Each arm110 fit/21157 tokens,11 updates (6+5 resume),672 changed adapters,10076160 trainable params; same initial hashes, donor alpha last3 zero. Direct {d3['direct']['wall_seconds']:.3f}s, donor {d3['donor']['wall_seconds']:.3f}s, ratio {ratio:.4f}; donor {d3['donor']['extra_expert_calls']} extra expert calls, {d3['donor']['expert_triple_loads']} triple loads, {d3['donor']['forward_calls']} forwards. Both physical exports {d3['direct']['model_bytes']}B,336 intended targets/430 untouched, native load PASS. Peak {d3['peak_vram_mib']:.0f}MiB; verified GPU {d3['gpu_minutes']:.2f}min vs lease-held108.05min.",
  'Engineering complete; both artifacts kept research-only pending actual D04, no deploy donor. No parameter search.',
  'Use matched init/order/optimizer and per-source response mean CE; equal sample counts do not imply balanced direction gradients (actual D03 logs show higher my-zh norms). Count actual donor compute and all checkpoint replay; physically export and verify native load, not just adapters.',
  'One L15 mechanism,11 updates, one fit schedule, no dose-response/gradient causality or quality proof. Wall ratio includes actual implementation overhead and is not theoretical FLOPs.',
  [refs['D03'],f'{URL}/blob/{BASE}/docs/research/r37/d03/execution-report.md'])
 deltas={k:{r:round(v['delta'],6) for r,v in z['by_role'].items()} for k,z in d4['comparisons'].items()}
 counts={k:z['semantic_detail']['counts']['new_serious_error_rows'] for k,z in d4['comparisons'].items()}
 entry('R37.1 D04 actual matched translation and hard gate results','ACTUAL_FREE_GENERATION_AND_BLINDED_LLM_RESEARCH_REVIEW',
  f"294 answered,0 failed, EOS98/arm, both repeats equal; chrF++ deltas {json.dumps(deltas,sort_keys=True)}; new serious counts {counts}; all gain/retention/semantic fail, resource pass. Eleven of twelve paired intervals include zero. Decode Fusion114.114/direct113.913/donor111.662 tok/s, prefill .46037/.46412/.47383 ms/token, all11299MiB; lease-held GPU5.834min. Both new models same bytes as anchor.",
  'NO_GO all three comparisons; no donor mechanism established, no further sweep.',
  'Require actual matched free generation and direction-specific retention and semantic guards; local feasibility, small Fresh improvement, exact repeat or resource PASS do not imply useful migration. Keep threshold unchanged.',
  '96 research groups, independent blinded LLM review not human gold, no significance claim, limited train dose; not universal impossibility of knowledge migration.',
  [refs['D04'],f'{URL}/blob/{BASE}/docs/research/r37/d04/execution-report.md'])
 flags=[set(score['arms'][k]['flag_ids']['degenerate_repetition']) for k in ('fusion','direct','donor')]
 require(flags[0]==flags[1]==flags[2] and len(flags[0])==47,'flag evidence')
 entry('R37.1 D04 actual evaluation blind spots and facts','ACTUAL_REVIEW_DISCLOSURE_NOT_NEW_SCORING',
  'All three arms have the same47/96 unique degenerate-repetition flag IDs; disclosed Burmese word-boundary detection limitation. Blinded review serious errors frequently involve quantities (27 of41 flagged fresh zh-my outputs,25 of31 retention my-zh). Fusion itself contains number errors. One placeholder reviewer time and one inaccurate PR binding sentence (corrected) disclosed.',
  'Keep negative verdict unchanged; retain metric defect and review limitations. Future factual-preservation and Unicode-aware repetition tests require new scope, not reuse of this panel for optimization.',
  'Use language-appropriate segmentation or token/character-level repetition checks with positive/negative fixtures, source-grounded numeric/entity semantics and fresh separate evidence; validate reviewer provenance/time, preserve per-row error attribution.',
  'No new metric implementation or independent human confirmation; same flags do not show absence of repetition; no claimed root cause of quantity errors.',
  [refs['D04'],f'{URL}/issues/50#issuecomment-7515785949'])
 entry('R37.1 actual engineering recovery and resource accounting','ACTUAL_EXECUTION_AND_REVIEW_DISCLOSURES',
  'Power outage interrupted bootstrap, 646-byte NUL damage in shared lease ledger, one known lost acquire; no shared ledger modification. D03 six static defect classes and four pretraining bring-up fixes plus one post-training verifier geometry repair. D04 five fixes before first answered request; wrong initial server slots detected before request. Six post-collection verification leases7.744s disclosed separately; two self-tests wrong directory. D03 lease-held108.05 GPU min, verified104.65; D04 5.834 GPU min; total reported113.884 GPU min, not exhaustive lost-ledger or all CPU overhead.',
  'Preserve actual failure history and evidence; no unknown artifact deletion; report shared tooling issue to owner separately.',
  'Use immutable source+execution bindings, runtime /props before requests, exact launch base command not extra_args alone, persistent checkpoints and read-only recovery; count failed leases and distinguish verified compute, lease wall and unobservable damage.',
  'Damaged interval and evidence collection overhead incomplete; no guarantee all historical resource costs recovered. No repair of other project infrastructure.',
  [f'{URL}/issues/30#issuecomment-7515958722',refs['D03'],refs['D04']])
 entry('R37.1 A01/C01 actual zero candidate and Z01 terminal-only closeout','ACTUAL_DETERMINISTIC_DECISIONS_AND_NATIVE_TERMINAL_READBACK',
  'A01 and C01 independently accepted actual NO_GO zero candidates; all12 Z01 predecessor issues terminal, eight actual scoped tasks and four explicit not_planned skips L02/N02/Q01/Q02. Original Fusion retained unqualified. D04 state label P3 corrected. No new model experiment after D04.',
  'Closeout scope COMPLETE_SCOPED_RESEARCH_NO_GO pending Z01 independent acceptance/integration; no Q01/Q02 experiment or product qualification; preserve #13 obligation and original DAG.',
  'Do not promote an anchor just because every alternative failed. Terminal-only gate differs from positive eligibility; explicit skip is NOT_RUN, not failure of unexecuted mechanism or fake PASS. Reopen only with distinct justified evidence and new authority.',
  'Z01 not itself terminal until normal acceptance; candidate artifacts are research-only, no new host readback/deletion. No R38 authorization or universal negative.',
  [refs['A01'],refs['C01'],refs['Q01'],refs['Q02']])
 summary=dict(status='COMPLETE_SCOPED_RESEARCH_NO_GO_PENDING_Z01_ACCEPTANCE',predecessor_terminal_count=12,actual_scoped_tasks=8,skipped_not_run=4,qualified_candidates=0,anchor=a['anchor'],common_contract_sha256=COMMON,terminal_snapshot_sha256=sha((R/'z01/native-terminal-snapshot.json').read_bytes()),history_prefix_sha256=OLD,history_prefix_records=295,append_ids=[z['id'] for z in new],artifact_disposition={'fusion':'retain unqualified incumbent','direct':d3['direct']['model_sha256'],'donor':d3['donor']['model_sha256'],'new_models':'research-only, preserve evidence and current known persisted host artifacts; no deletion or fresh host verification'},quality={'comparisons':deltas,'new_serious_errors':counts,'all_comparisons_no_go':True},resource={'d03_gpu_verified_minutes':d3['gpu_minutes'],'d03_gpu_lease_minutes_reported':108.05,'d04_gpu_lease_minutes_reported':5.834,'total_gpu_lease_minutes_reported':113.884,'training_wall_donor_over_direct':ratio,'peak_training_vram_mib':d3['peak_vram_mib'],'accounting_limits':'reported intact evidence, shared ledger damage, CPU collection/verification overhead disclosed'},new_gpu_runs=0,new_training_runs=0,new_generation_requests=0,formal_product_qualification='NOT_ESTABLISHED',release='NOT_CLAIMED',q02_formal_obligation='RETAINED',z01_state='PENDING_INDEPENDENT_ACCEPTANCE')
 return new,summary
def main():
 old=LEDGER.read_bytes();lines=old.splitlines(keepends=True);prefix=b''.join(lines[:295]);validate_prefix(prefix)
 new,summary=assemble()
 suffix=b''.join((json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode() for x in new)
 require(old==prefix or old==prefix+suffix,'unexpected ledger modification')
 if '--apply' in sys.argv:
  LEDGER.write_bytes(prefix+suffix);(R/'z01/closeout-result.json').write_bytes(serial(summary))
 else:
  require(old==prefix+suffix,'ledger append not applied')
  require((R/'z01/closeout-result.json').read_bytes()==serial(summary),'closeout result mismatch')
 print(json.dumps(dict(records=295+len(new),appended=len(new),ledger_sha256=sha(prefix+suffix),result_sha256=sha(serial(summary)),prefix_preserved=True),sort_keys=True))
if __name__=='__main__':main()
