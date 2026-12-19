"""R38-R8 P01: the memory reading of the runtime worker on logs written here. Standard library only."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r7/a03', 'scripts/r38_r6_1', 'scripts/r38_r6/b01',
           'scripts/r38_r6/a02', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_p01_memory', str(ROOT / 'scripts/r38_r8/p01/runtime_worker.py'))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

LOG = """load_tensors: CUDA0 model buffer size = 11300.00 MiB
llama_context: CUDA0 output buffer size = 0.46 MiB
llama_kv_cache: CUDA0 KV buffer size = 96.00 MiB
sched_reserve: CUDA0 compute buffer size = 64.02 MiB
sched_reserve: CUDA0 compute buffer size = 80.00 MiB
"""


class MemoryTests(unittest.TestCase):
    def test_the_buffers_are_read_per_backend_and_kind(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / 'server.log'
            log.write_text(LOG, encoding='utf-8')
            self.assertEqual(worker.buffers(log), {'CUDA0 model': 11300.0, 'CUDA0 KV': 96.0, 'CUDA0 compute': 80.0})
            with self.assertRaises(FileNotFoundError):
                worker.buffers(Path(folder) / 'missing.log')
            self.assertEqual(worker.buffers(log), worker.buffers(log))

    def test_the_sampler_reads_nothing_without_a_gpu(self):
        with worker.MemorySampler(False) as sampler:
            self.assertIsNone(sampler.peak())
            self.assertEqual(sampler.samples, [])

    def test_every_attribute_of_the_worker_modules_resolves(self):
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': worker.r8_common, 'b7': worker.b7, 'panels': worker.panels,
                 'teacher_panel': worker.teacher_panel, 'common': worker.common}
        self.assertEqual(test_static_names.attribute_errors(Path(worker.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
