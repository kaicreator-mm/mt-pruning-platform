import unittest
from geometry import prime,table,proposed
class Test(unittest.TestCase):
    def test_prime(self):
        self.assertTrue(prime(2));self.assertTrue(prime(17));self.assertFalse(prime(1));self.assertFalse(prime(49))
    def test_table(self):
        c=dict(ngram_size=3,heads_per_ngram=2,ple_embed_dim=128,ple_layer_ids=[2],ngram_vocab_size_base=7,make_ngram_vocab_size_divisible_by=8)
        t=table(c);self.assertEqual(t['prime_sizes'],[7,11,13,17]);self.assertEqual(t['padded_rows'],48);self.assertEqual(t['parameters'],1536)
    def test_budget(self):
        x=proposed();self.assertEqual(x['rows'],81920);self.assertEqual(x['table_parameters'],2621440)
        self.assertEqual(x['total_parameters'],3147776);self.assertEqual(x['minimum_reclaimed_bytes'],6295552)
        self.assertGreater(x['deployed_bytes_with_fp16_payload'],x['baseline_deployed_bytes'])
