import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import executor as e
class InferenceTests(unittest.TestCase):
    def test_base_ready(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            e.save(p/'project.json',dict(mode='adapt',model_repo='a/b'))
            self.assertTrue(e.inference_ready(p,dict(step=0)))
            e.save(p/'project.json',dict(mode='train'))
            self.assertFalse(e.inference_ready(p,dict(step=0)))
    def test_tools(self):
        tools=e.normalize_tools([dict(type='function',name='consultar_clima',parameters={'type':'object'})])
        parts=e.parse_tool_parts('Vou consultar.<tool_call>{"name":"consultar_clima","arguments":{"cidade":"Recife"}}</tool_call>',tools)
        self.assertEqual(parts[1]['args'],{'cidade':'Recife'})
        alias=e.parse_tool_parts('```xml\n<function_call>{"name":"consultar_clima","arguments":{"cidade":"Recife"}}</function_call>\n```',tools)
        self.assertEqual(len(alias),1)
        self.assertEqual(alias[0]['type'],'tool_call')
        self.assertEqual(e.parse_tool_parts('<tool_call>{"name":"outra","arguments":{}}</tool_call>',tools)[0]['type'],'text')
    def test_prompt_with_manual_result(self):
        class Tokenizer:
            chat_template='chat'
            def apply_chat_template(self,turns,**kwargs): return turns
        turns=[dict(role='user',content='Qual o clima?'),dict(role='tool',name='consultar_clima',content='20 graus')]
        data,mode=e.inference_prompt(Tokenizer(),turns,[dict(type='function',function=dict(name='consultar_clima'))])
        self.assertEqual(mode,'prompt');self.assertIn('20 graus',data[-1]['content'])
    def test_gguf_progress(self):
        self.assertEqual(e.gguf_conversion_phase("INFO: preparing tensors", "f16"), "Convertendo pesos para GGUF f16…")
        self.assertEqual(e.gguf_conversion_phase("Writing:  3%|xx\rWriting:  48%|xxx", "q8_0"), "Gravando GGUF q8_0 · 48%")
