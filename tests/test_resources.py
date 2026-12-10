import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import executor as e

ROWS = [dict(problem=f'Função {i}', solution=f'def f{i}():\n    return {i}') for i in range(600)]

class ResourceTests(unittest.TestCase):
    def test_code_keys_limit_and_small_validation(self):
        pairs = e.read_pairs(json.dumps(ROWS), conversational=True)
        self.assertEqual(len(pairs), 600)
        train, valid = e.llm_data(pairs, True, limit=400)
        self.assertEqual(len(valid), 80)
        train, valid = e.llm_data(pairs * 1, True)
        self.assertLessEqual(len(valid), e.MAX_VALIDATION)

    def test_memory_guard_and_options(self):
        with tempfile.TemporaryDirectory() as d, patch.object(e, 'HOME', Path(d)/'cat'), \
             patch.object(e, 'memory_available', lambda: 74 * 2**30):
            with patch.object(e, 'hub_model_params', lambda r: 30_532_122_624):
                with self.assertRaisesRegex(ValueError, 'Memória insuficiente'):
                    e.create(dict(root=d, name='G', mode='adapt', engine=e.LLM, model_repo='a/b', dataset=json.dumps(ROWS)))
            with patch.object(e, 'hub_model_params', lambda r: 7_615_616_512):
                p = e.locate(e.create(dict(root=d, name='C', mode='adapt', engine=e.LLM, model_repo='a/b',
                                           threads=2, max_examples=100, dataset=json.dumps(ROWS))))
                meta = e.load(p/'project.json')
                self.assertEqual((meta['dtype'], meta['threads'], meta['max_examples']), ('float32', 2, 100))
                self.assertEqual(e.summary(p)['data_report']['source_rows'], 600)
            with self.assertRaises(ValueError):
                e.create(dict(root=d, name='X', mode='train', engine=e.LLM, size='gigante', dataset=json.dumps(ROWS)))
