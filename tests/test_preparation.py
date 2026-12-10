import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import executor as e


class PreparationTests(unittest.TestCase):
    def test_windows_preserve_every_target(self):
        for prompt_length, answer_length in [(10,20),(510,1000),(512,1),(1500,1200)]:
            prompt=list(range(prompt_length))
            answer=list(range(2000,2000+answer_length))
            windows=list(e.response_windows(prompt,answer))
            self.assertTrue(all(2 <= len(x) <= 512 and len(x)==len(y) and y[0]==-100 for x,y in windows))
            self.assertEqual([v for _,y in windows for v in y if v != -100],answer)

    def test_thread_with_history_and_split(self):
        rows=[]
        for i in range(10):
            rows.append(dict(messages=[dict(role='user',content=f'Pergunta {i}'),dict(role='assistant',content=f'Resposta {i}'),dict(role='user',content='E depois?'),dict(role='assistant',content=f'Continuação {i}')]))
        pairs=e.read_pairs(json.dumps(rows), conversational=True)
        train,validation=e.llm_data(pairs,True)
        self.assertEqual((len(train),len(validation)),(16,4))
        self.assertTrue(any(isinstance(q,list) and len(q)==3 for q,a in train))
        train_threads={q if isinstance(q,str) else q[0]['content'] for q,_ in train}
        self.assertFalse(train_threads & {q if isinstance(q,str) else q[0]['content'] for q,_ in validation})
        with tempfile.TemporaryDirectory() as tmp, patch.object(e,'HOME',Path(tmp)/'catalog'):
            pid=e.create(dict(root=tmp,name='Teste',mode='train',engine=e.LLM,dataset=json.dumps(rows)))
            p=e.locate(pid)
            self.assertEqual(e.summary(p)['data_report']['multiturn'],10)
            self.assertTrue(e.model_info(p)['samples'])
