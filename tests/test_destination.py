import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import executor as e

class DestinationTests(unittest.TestCase):
    def test_creates_nested_root(self):
        with tempfile.TemporaryDirectory() as d, patch.object(e,'HOME',Path(d)/'cat'):
            root = Path(d)/'new'/'nested'
            p=e.locate(e.create(dict(root=str(root),name='Teste',mode='train',epochs=1)))
            self.assertEqual(p.parent,root)
    def test_upload_creates_root(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'new'/'nested'
            r=e.upload_action(dict(action='upload_begin',root=str(root),size=10))
            self.assertTrue(root.is_dir())
            e.upload_action(dict(action='upload_cancel',root=str(root),upload=r['upload']))
    def test_rejects_file_or_relative(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'file';root.touch()
            for path in [str(root),'relative']:
                with self.assertRaises(ValueError):
                    e.project_root(path,create=True)
    def test_live_progress_is_not_checkpoint(self):
        with tempfile.TemporaryDirectory() as d, patch.object(e,'HOME',Path(d)/'cat'):
            p=e.locate(e.create(dict(root=d,name='Teste',mode='train',epochs=2)))
            e.live_progress(p,'Treinando',1,loss=2.1,ema=2.1)
            self.assertIsNone(e.summary(p)['progress'])
            with e.lock(p,'.worker'):
                s=e.summary(p)
                self.assertEqual(s['step'],0)
                self.assertEqual(s['progress']['step'],1)
