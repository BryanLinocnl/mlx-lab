import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import executor as e


class ImportTests(unittest.TestCase):
    def test_large_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = b"".join((json.dumps(dict(prompt=f"Pergunta {i}", completion="Descrição em português. " * 20),
                                       ensure_ascii=False) + "\n").encode() for i in range(20000))
            self.assertGreater(len(raw), 8 * 1024 * 1024)
            with patch.object(e, "HOME", root / "catalog"):
                token = e.run(dict(action="upload_begin", root=tmp, size=len(raw)))["upload"]
                with self.assertRaises(ValueError):
                    e.uploaded_file(root, token)
                for offset in range(0, len(raw), 4 * 1024 * 1024):
                    data = raw[offset:offset + 4 * 1024 * 1024]
                    result = e.run(dict(action="upload_chunk", root=tmp, upload=token,
                                        offset=offset, data=base64.b64encode(data).decode()))
                    self.assertEqual(result["received"], offset + len(data))
                p = e.locate(e.create(dict(root=tmp, name="Teste", mode="train", engine=e.LLM,
                                           epochs=1, dataset_upload=token, dataset_file=True,
                                           dataset_name="grande.jsonl")))
                self.assertEqual(len(e.load(p / "dataset.json")), 20000)
                e.run(dict(action="upload_cancel", root=tmp, upload=token))
                self.assertFalse(list(root.glob(".mlx-upload-*")))

    def test_empty_file_not_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "empty"
            p.touch()
            with self.assertRaisesRegex(ValueError, "Dataset vazio"):
                e.file_pairs(p, Path(tmp))


if __name__ == "__main__":
    unittest.main()
