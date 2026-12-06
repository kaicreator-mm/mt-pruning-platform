import unittest
from i54_paired_analysis import gate,ARMS,DIRS
class Test(unittest.TestCase):
 def setup(self):
  rows=[];v={}
  for d in DIRS:
   for role,n in [('held',4),('retention',6)]:
    for i in range(n):
     id=f'{d}:{role}:{i}';rows.append(dict(id=id,direction=d,role=role,precision_finish='eos',ordinary_finish='eos'))
     v[id]={a:dict(fact='P' if role=='retention' or i<(2 if a=='precision' else 1) else 'F',collateral='P',note='scoped') for a in ARMS}
  return rows,v
 def test_pass(self):
  r,v=self.setup();self.assertTrue(gate(r,v)['admitted'])
 def test_retention(self):
  r,v=self.setup();v['zh-my:retention:0']['precision']['fact']='F';self.assertFalse(gate(r,v)['admitted'])
 def test_hold(self):
  r,v=self.setup();v['my-zh:held:3']['precision']['collateral']='H';self.assertFalse(gate(r,v)['admitted'])
 def test_direction(self):
  r,v=self.setup()
  for i in range(4):v[f'my-zh:held:{i}']['precision']['fact']='F'
  self.assertFalse(gate(r,v)['admitted'])
 def test_length(self):
  r,v=self.setup();r[0]['ordinary_finish']='length';self.assertFalse(gate(r,v)['admitted'])
 def test_matched_tie(self):
  r,v=self.setup()
  for d in DIRS:v[f'{d}:held:1']['ordinary']['fact']='P'
  self.assertFalse(gate(r,v)['admitted'])
if __name__=='__main__':unittest.main()
