import unittest
import copy
from test_paired_metric import fixture
from paired_intervals import paired_intervals


def run(rows,groups,**kw):
    p=dict(role='calibration',control='base',candidate='candidate',expected_groups=groups,seed=42,replicates=100)
    p.update(kw)
    return paired_intervals(rows,**p)


class Tests(unittest.TestCase):
    def test_reproducible_order_invariant(self):
        rows,groups=fixture();a=run(rows,groups);b=run(list(reversed(rows)),dict(reversed(list(groups.items()))))
        self.assertEqual(a,b)
        for d in a['directions'].values():
            ci=d['paired_group_bootstrap']
            self.assertGreaterEqual(ci['lower_95'],0)
            self.assertGreater(ci['upper_95'],0)
            print(ci)
    def test_identical_arms(self):
        rows,groups=fixture()
        base={r['group']:r['prediction'] for r in rows if r['arm']=='base'}
        for r in rows:r['prediction']=base[r['group']]
        for d in run(rows,groups)['directions'].values():
            self.assertEqual(d['paired_group_bootstrap']['lower_95'],0)
            self.assertEqual(d['paired_group_bootstrap']['upper_95'],0)
    def test_incomplete_or_insufficient_groups(self):
        rows,groups=fixture()
        with self.assertRaises(ValueError):run(rows[:-1],groups)
        g={'a':'zh-my','c':'my-zh'}
        with self.assertRaises(ValueError):run([r for r in rows if r['group'] in g],g)
    def test_configuration(self):
        rows,groups=fixture()
        for change in (dict(seed=-1),dict(seed=True),dict(replicates=99),dict(replicates=10001)):
            with self.assertRaises(ValueError):run(rows,groups,**change)

if __name__=='__main__':unittest.main()
