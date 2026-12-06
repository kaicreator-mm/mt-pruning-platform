import unittest,sqlite3,struct,tempfile,pathlib
from r33_evidence_import import canon,add_route,units
class T(unittest.TestCase):
 def test_normalization(self):
  self.assertEqual(canon('Ａ 你好'),canon('ａ你好'))
  self.assertNotEqual(canon('1'),canon('၁'))
 def test_units(self):
  self.assertEqual(units('A 12.5 မြန်'),units('a  12.5မြန်'))
  self.assertNotEqual(units('a 12.5'),units('a12.5'))
 def test_route(self):
  db=sqlite3.connect(':memory:');db.execute('CREATE TABLE route(model,source,split,direction,phase,step,layer,rank,expert,weight,evidence)')
  add_route(db,'m','s','train','my-zh','forced_decode',1,1,list(range(8)),[.2]*8,'r')
  self.assertEqual(db.execute('SELECT count(*) FROM route').fetchone()[0],8)
  with self.assertRaises(AssertionError):add_route(db,'m','s','train','my-zh','forced_decode',1,1,[1]*8,[.2]*8,'r')
  with self.assertRaises(AssertionError):add_route(db,'m','s','train','my-zh','forced_decode',1,1,list(range(8)),[float('nan')]*8,'r')
  db.close()
if __name__=='__main__':unittest.main()
