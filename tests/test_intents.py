import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import executor as e


class IntentTests(unittest.TestCase):
    def test_legacy_and_v2_features(self):
        self.assertEqual(e.features('Imóvel'), {'<bias>': 1, 'imóvel': 1})
        self.assertEqual(e.features('Imóvel', 2), e.features('IMOVEL', 2))
        self.assertIn('c:vis', e.features('visitar', 2))
        self.assertIn('c:vis', e.features('visita', 2))
        self.assertIn('b:agendar visita', e.features('agendar visita', 2))

    def test_category_detection(self):
        self.assertTrue(e.categorical_task([('a','BUSCA_IMOVEL'),('b','BUSCA_IMOVEL'),
                                            ('c','AGENDAR_VISITA'),('d','AGENDAR_VISITA')]))
        self.assertFalse(e.categorical_task(e.EXAMPLES))

    def test_train_and_predict_with_new_version(self):
        with tempfile.TemporaryDirectory() as t, patch.object(e, 'HOME', Path(t)/'catalog'):
            pid = e.create(dict(root=t, name='teste', mode='train', epochs=5))
            p = e.locate(pid)
            self.assertEqual(e.load(p/'checkpoint.json')['feature_version'], 2)
            e.train(p)
            reply = e.generate(p, {'messages':[{'role':'user','content':'Oi'}]})
            self.assertEqual(reply['parts'][0]['text'], 'Olá! Como posso ajudar?')
            self.assertEqual(reply['usage']['input_tokens'], 1)
            child = e.locate(e.create(dict(root=t,name='adapt',mode='adapt',epochs=1,base=str(p/'checkpoint.json'))))
            self.assertEqual(e.load(child/'checkpoint.json')['feature_version'], 2)

if __name__ == '__main__':
    unittest.main()
