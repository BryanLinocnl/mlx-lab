import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import executor as e

class LiveCurveTests(unittest.TestCase):
    def test_validation_schedule(self):
        self.assertEqual([i for i in range(1, 21) if e.validation_due(i, 10)], [3,5,8,10,13,15,18,20])
        self.assertEqual([i for i in range(1, 4) if e.validation_due(i, 3)], [1,2,3])

    def test_classifier_intermediate_validation(self):
        with tempfile.TemporaryDirectory() as d, patch.object(e,'HOME',Path(d)/'cat'):
            p=e.locate(e.create(dict(root=d,name='Curvas',mode='train',stop_policy='learning',epochs=2)))
            e.train(p)
            st=e.load(p/'checkpoint.json')
            n=e.load(p/'project.json')['per_epoch']
            self.assertEqual([v[0] for v in st['val_history']], [i for i in range(1,2*n+1) if e.validation_due(i,n)])
            self.assertEqual([v[1] for v in st['evals']], [n,2*n])
            self.assertEqual(e.summary(p)['val_history'],st['val_history'])

    def test_inference_exclusion(self):
        with tempfile.TemporaryDirectory() as d, patch.object(e,'HOME',Path(d)/'cat'):
            pid=e.create(dict(root=d,name='Bloqueio',mode='train',epochs=1))
            p=e.locate(pid)
            with e.lock(p,'.worker'):
                with self.assertRaisesRegex(ValueError,'Pause ou encerre'):
                    e.run(dict(action='generate',id=pid,messages=[dict(role='user',content='Oi')]))
                with self.assertRaisesRegex(ValueError,'Pause ou encerre'):
                    e.run(dict(action='chat',id=pid,text='Oi'))
            with e.lock(p,'.inference'):
                with self.assertRaisesRegex(ValueError,'Aguarde a geração'):
                    e.run(dict(action='start',id=pid))
            e.train(p)
            self.assertTrue(e.run(dict(action='chat',id=pid,text='Oi'))['answer'])
