import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import executor as e

class ContinuationTests(unittest.TestCase):
    def test_warning_does_not_stop(self):
        with tempfile.TemporaryDirectory() as d, patch.object(e,'HOME',Path(d)/'cat'), patch.object(e,'MIN_GAIN',.99), patch.object(e,'PATIENCE',1):
            p=e.locate(e.create(dict(root=d,name='Aviso',mode='train',stop_policy='learning',epochs=4)))
            e.train(p)
            st=e.load(p/'checkpoint.json');meta=e.load(p/'project.json')
            self.assertEqual(st['step'],meta['total'])
            self.assertTrue(st.get('warning'))
            self.assertTrue(st.get('resume_weights'))
            current=copy.deepcopy(st['resume_weights'])
            e.reopen_training(p,st,meta)
            self.assertEqual(st['weights'],current)
            self.assertEqual(st['step'],4*meta['per_epoch'])
            self.assertIsNone(meta['total'])
            self.assertNotIn('reason',st)
    def test_finish_and_continue_from_latest(self):
        with tempfile.TemporaryDirectory() as d, patch.object(e,'HOME',Path(d)/'cat'):
            p=e.locate(e.create(dict(root=d,name='Continuar',mode='train',epochs=2)))
            e.train(p)
            st=e.load(p/'checkpoint.json');meta=e.load(p/'project.json')
            before=st['step']
            e.reopen_training(p,st,meta);e.train(p)
            self.assertEqual(e.load(p/'checkpoint.json')['step'],before+meta['per_epoch'])
    def test_legacy_best_cursor(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);snap=p/'pesos-best';snap.mkdir();(snap/'training.pt').touch()
            st=dict(engine=e.LLM,step=30,best_step=10,best_epoch=1,snapshot=snap.name,best_snapshot=snap.name,reason='antigo',history=[[10,2],[30,4]],evals=[[1,10,1,2,0,0],[3,30,1,4,0,0]])
            meta=dict(auto=True,total=None,per_epoch=10)
            e.reopen_training(p,st,meta)
            self.assertEqual(st['step'],10)
            self.assertEqual(st['history'],[[10,2]])
            self.assertTrue(st['continuation_note'])
