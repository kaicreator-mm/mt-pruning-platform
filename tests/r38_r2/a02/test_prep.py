import pathlib as P,sys,unittest,tempfile,json,copy
ROOT=P.Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/r38_r2/a02'))
import audit_prep as M
CONTRACT=ROOT/'docs/research/r38-r1/a01/final-research-contract.json'
# Artificial parser fixtures only. Not semantic training examples.
def common(t,i=1,g=None):
    return dict(schema_version=M.SCHEMA,track=t,batch_id=t+'-001',record_id=f'{t}-{i}',lineage_group_id=g or f'{t}-G{i}',origin='gemini_synthetic',role='QUARANTINE_CANDIDATE_ONLY',reference_status='UNVERIFIED_SYNTHETIC',generator_model='TEST_FIXTURE',self_check='PASS',quality_flags=[])
def ft(i=1,g=None):
    return dict(common('FT',i,g),direction='zh-my',category='test',length_bucket='short',source_text='测'+str(i),target_text='က'+str(i),semantic_invariants=[],ambiguity_note='')
def e1():
    return dict(common('E1'),doc_id='DOC-1',lang='my',text='က ခ ဂ',domain='test',register='test',candidate_spans=[dict(span='က ခ',gloss='test')])
def e2():
    return dict(common('E2'),direction='zh-my',source_lexeme='词',sense_id='S1',sense_gloss='test',target_equivalents=['က'],examples=[dict(example_id=f'X{i}',source_text=f'词{i}',target_text=f'က{i}',source_span='词',target_span='က',semantic_invariants=[]) for i in range(3)],confusable_senses=[],register='test',domain='test')
def e3():
    senses=[dict(sense_id=f'S{i}',gloss='test',target_equivalents=['က']) for i in (1,2)]
    cases=[dict(case_id=f'C{i}',source_text=f'词{i}',target_text=f'က{i}',query_span='词',visible_context=f'词{i}',visibility_phase='SOURCE_COMPLETE',source_or_target_prefix=f'词{i}',expected_sense_id=f'S{i}',expected_action='ACCEPT',negative_sense_ids=[f'S{3-i}'],reason='test') for i in (1,2)]
    cases.append(dict(case_id='C3',source_text='词',target_text=None,query_span='词',visible_context='词',visibility_phase='SOURCE_PREFIX',source_or_target_prefix='词',expected_sense_id=None,expected_action='ABSTAIN',negative_sense_ids=[],reason='test'))
    return dict(common('E3'),direction='zh-my',surface_form='词',senses=senses,cases=cases)
def loop():
    return dict(common('L'),direction='zh-my',category='test',contrast_type='single',variants=[dict(variant_id=v,source_text='句'+v,target_text='ခ'+v,semantic_invariants=[]) for v in ('A','B')],changed_factors=['test'],dependency_notes='test')
class Prep(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=P.Path(self.tmp.name)
    def folder(self,rows,track,manifest_patch=None):
        p=self.root/track;p.mkdir(exist_ok=True)
        (p/'data.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
        m=dict(batch_id=track+'-001',track=track,actual_records=len(rows),actual_groups=len({r['lineage_group_id'] for r in rows}),files=[dict(name='data.jsonl',rows=len(rows))],uncertain_count=sum(r['self_check']=='UNCERTAIN' for r in rows),completion_status='PARTIAL')
        m.update(manifest_patch or {});(p/'manifest.json').write_text(json.dumps(m));return p
    def row(self,r):return M.check_row(r,r['track'],r['batch_id'])
    def test_five_tracks(self):
        p=[self.folder([r],r['track']) for r in (ft(),e1(),e2(),e3(),loop())]
        x=M.audit(p,CONTRACT);self.assertEqual(x['total_records'],5);self.assertEqual(x['new_admitted_groups'],0);self.assertEqual(len(x['batches']),5)
    def test_wrong_role(self):
        r=ft();r['role']='fit'
        with self.assertRaises(ValueError):self.row(r)
    def test_span_literal(self):
        r=e2();r['examples'][0]['source_span']='无'
        with self.assertRaises(ValueError):self.row(r)
    def test_mono_span_schema(self):
        r=e1();r['candidate_spans']=[{'unknown':'က'}];self.assertIn('E1_SPAN_SCHEMA_REVIEW',self.row(r)[3])
    def test_abstain_not_translation_rejection(self):
        r=e3();self.assertEqual(self.row(r)[4]['cases'],3)
        r['cases'][2]['expected_sense_id']='S1'
        with self.assertRaises(ValueError):self.row(r)
    def test_missing_negative(self):
        r=e3()
        for v in r['cases']:v['negative_sense_ids']=[]
        with self.assertRaises(ValueError):self.row(r)
    def test_accept_negative_same(self):
        r=e3();r['cases'][0]['negative_sense_ids']=['S1']
        with self.assertRaises(ValueError):self.row(r)
    def test_future_source(self):
        r=e3();v=r['cases'][0];v.update(visibility_phase='SOURCE_PREFIX',source_or_target_prefix='词',visible_context='词1')
        self.assertIn('E3_SOURCE_PREFIX_LEAK_RISK',self.row(r)[3])
    def test_target_future(self):
        r=e3();v=r['cases'][0];v.update(visibility_phase='TARGET_PREFIX',source_or_target_prefix='က',visible_context='က1')
        self.assertIn('E3_TARGET_PREFIX_LEAK_RISK',self.row(r)[3])
    def test_target_prefix_never_runtime(self):
        r=e3();v=r['cases'][0];v.update(visibility_phase='TARGET_PREFIX',source_or_target_prefix='က',visible_context='က',query_span='က')
        self.assertIn('E3_SYNTHETIC_TARGET_PREFIX_ONLY',self.row(r)[3]);self.assertNotIn('E3_TARGET_PREFIX_LEAK_RISK',self.row(r)[3])
    def test_ambiguous_phase(self):
        r=e3();r['cases'][0]['visibility_phase']='decode'
        self.assertIn('E3_VISIBILITY_PHASE_REVIEW',self.row(r)[3])
    def test_single_factor(self):
        r=loop();r['changed_factors'].append('other')
        with self.assertRaises(ValueError):self.row(r)
    def test_cross_track_overlap(self):
        r=ft();s=e1();s['text']=r['target_text'];s['candidate_spans']=[]
        x=M.audit([self.folder([r],'FT'),self.folder([s],'E1')],CONTRACT);self.assertIn(('E1-G1','FT-G1'),x['cross_lineage_exact_or_reverse'])
    def test_shared_lineage_not_independent(self):
        r=ft();s=e1();s['lineage_group_id']=r['lineage_group_id'];x=M.audit([self.folder([r],'FT'),self.folder([s],'E1')],CONTRACT);self.assertEqual(x['distinct_lineages'],1);self.assertEqual(len(x['shared_lineages']),1)
    def test_duplicate_id(self):
        r=ft()
        with self.assertRaises(ValueError):M.audit([self.folder([r,copy.deepcopy(r)],'FT')],CONTRACT)
    def test_count_mismatch(self):
        with self.assertRaises(ValueError):M.audit([self.folder([ft()],'FT',{'actual_records':2})],CONTRACT)
    def test_wrong_hash(self):
        p=self.folder([ft()],'FT',{'files':[{'name':'data.jsonl','rows':1,'sha256':'0'*64}]})
        with self.assertRaises(ValueError):M.audit([p],CONTRACT)
    def test_manifest_path(self):
        p=self.folder([ft()],'FT',{'files':[{'name':'../data.jsonl','rows':1}]})
        with self.assertRaises(ValueError):M.audit([p],CONTRACT)
if __name__=='__main__':unittest.main()
