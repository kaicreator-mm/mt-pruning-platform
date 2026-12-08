import unittest,copy,json
import build_closeout as b
class Tests(unittest.TestCase):
 def setUp(self):self.t=b.load('z01/native-terminal-snapshot.json')
 def test_actual(self):
  rows,s=b.assemble()
  self.assertEqual(len(rows),10);self.assertEqual(s['qualified_candidates'],0);self.assertEqual(s['skipped_not_run'],4);self.assertEqual(s['formal_product_qualification'],'NOT_ESTABLISHED')
  self.assertEqual([x['id'] for x in rows],[f'EXP-{i:03d}' for i in range(296,306)])
 def test_byte_prefix(self):
  orig=b''.join(b.LEDGER.read_bytes().splitlines(keepends=True)[:295]);b.validate_prefix(orig)
  with self.assertRaises(ValueError):b.validate_prefix(orig+b' ')
 def test_missing_terminal(self):
  self.t['predecessors'].pop()
  with self.assertRaises(ValueError):b.validate_terminal(self.t)
 def test_blocked_not_terminal(self):
  self.t['predecessors'][0]['state']='open'
  with self.assertRaises(ValueError):b.validate_terminal(self.t)
 def test_skip_not_actual(self):
  row=next(x for x in self.t['predecessors'] if x['task']=='Q02');row['execution']='ACTUAL_SCOPED_TASK'
  with self.assertRaises(ValueError):b.validate_terminal(self.t)
 def test_skip_not_merge(self):
  row=next(x for x in self.t['predecessors'] if x['task']=='N02');row['merge']=b.BASE
  with self.assertRaises(ValueError):b.validate_terminal(self.t)
 def test_wrong_native(self):
  self.t['native_blocked_by'].pop()
  with self.assertRaises(ValueError):b.validate_terminal(self.t)
 def test_determinism(self):
  a,s=b.assemble();aa,ss=b.assemble();self.assertEqual(b.serial(a),b.serial(aa));self.assertEqual(b.serial(s),b.serial(ss))
  self.assertEqual(b.serial(s),(b.R/'z01/closeout-result.json').read_bytes())
if __name__=='__main__':unittest.main()
