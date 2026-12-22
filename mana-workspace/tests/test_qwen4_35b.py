import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mana.serving.catalog import discover


class Qwen4Integration(unittest.TestCase):
    def test_studio_agent_uses_native_gguf_message_and_cache_arguments(self):
        from unittest.mock import Mock
        from mana.serving.engines import ChatEngine
        model=SimpleNamespace(job={'context':512},
                              inspect_prompt=Mock(return_value={'input_tokens':30}),
                              generate=Mock(return_value={'text':'4','generated_tokens':2}))
        chat=ChatEngine(model,'gguf',{'prefix_cache':True},tool_family='qwen')
        messages=[{'role':'user','content':'What is two plus two?'}]
        self.assertEqual(chat.generate_tools(messages,12,[])['text'],'4')
        args,kwargs=model.generate.call_args
        self.assertEqual(args,('',12))
        self.assertEqual(kwargs['messages'],messages)
        self.assertTrue(kwargs['prefix_cache'])
        self.assertEqual(kwargs['tools'],[])

    def test_catalog_preserves_two_distinct_gguf_quantizations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'Qwen4-35B-A3B-GGUF'
            for name in ('UD-Q4_K_XL','UD-IQ2_XXS','MTP'):
                folder=root/name
                from tests.checkpoint_fixtures import gguf_model
                folder.mkdir(parents=True)
                (folder/'test.gguf').write_bytes(gguf_model())
            entries=discover([tmp])
            self.assertEqual({Path(entry['path']).name for entry in entries},{'UD-Q4_K_XL','UD-IQ2_XXS'})
            self.assertEqual(len({entry['id'] for entry in entries}),2)
            self.assertFalse(any(entry['speculative'] for entry in entries))
            draft=Path(tmp)/'.drafts'/'Qwen4-35B-A3B'/'MTP'/'mtp-Qwen4-35B-A3B-Q8_0.gguf'
            draft.parent.mkdir(parents=True)
            draft.touch()
            from mana_engine.core.runtime_spec import resolve_spec
            self.assertFalse(any(m["speculative"] for m in discover([tmp])))
            from unittest.mock import patch
            with patch("mana.serving.auxiliary.valid_draft",return_value=True):
                matching=discover([tmp])
            for entry in matching:
                self.assertEqual(entry['draft_path'],str(draft))
                entry['settings']={'speculative':True}
                self.assertTrue(resolve_spec(entry)['capabilities']['speculative'])
            draft.unlink()
            with self.assertRaisesRegex(ValueError,'draft_path'):
                resolve_spec(entry)
