"""DSpark metadata and configuration guards; inference validation uses real weights."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from mana_engine.backends.deepseek41.runtime import validate_dspark
from mana_engine.adapters.deepseek41.cli import resolve_checkpoint, resolve_dspark
from mana_engine.adapters.deepseek41.weights import locate_shards

class DSparkValidationTests(unittest.TestCase):
    def test_revision_and_sidecar_selection(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
                'mana_engine.adapters.deepseek41.cli.model_roots',return_value=[Path(tmp).resolve()]), patch(
                'mana_engine.adapters.deepseek41.cli.runtime_path',return_value=Path(tmp)/'cache'):
            root = Path(tmp).resolve()
            key = 'DeepSeek-V4.1-Flash-1214'
            quant = 'UD-IQ2_XXS'
            older = root / ('DeepSeek-V4.1-Flash-1017-GGUF-' + quant) / quant
            older.mkdir(parents=True)
            (older/'shard.gguf').touch()
            self.assertEqual(resolve_checkpoint(quant), (older,'1017'))
            with self.assertRaisesRegex(ValueError,'1214'):
                resolve_checkpoint(quant,'1214')
            folder = root / (key + '-' + quant)
            folder.mkdir()
            target = folder/'shard.gguf'
            target.touch()
            self.assertEqual(resolve_checkpoint(quant), (folder,'1214'))
            self.assertEqual(resolve_checkpoint(quant,'1017'), (older,'1017'))
            index=SimpleNamespace(meta={'general.version':'1214'},root=folder)
            (folder/'dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf').touch()
            with self.assertRaisesRegex(ValueError,'1214'):
                resolve_dspark(index)
            self.assertEqual(locate_shards(folder)[1],[target])
            draft = root/'.drafts'/key/'DSpark'/('dspark-'+key+'-Q8_0.gguf')
            draft.parent.mkdir(parents=True)
            draft.touch()
            self.assertEqual(resolve_dspark(index),draft)

    def test_matching_drafter_and_reject_incompatible_metadata(self):
        index=SimpleNamespace(config={'embedding_length':5120,'block_count':40},
            meta={'general.basename':'DeepSeek-V4.1-Flash','general.version':'1017'})
        meta={'general.architecture':'dflash','general.basename':'DeepSeek-V4.1-Flash',
            'general.version':'1017','dflash.embedding_length':5120,'dflash.target_layers':[37,38,39],'dflash.block_size':5}
        heads=[SimpleNamespace(name=n,nbytes=0) for n in ('markov_w1.weight','markov_w2.weight')]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'draft.gguf';path.write_bytes(b'test')
            with patch('mana_engine.adapters.minimax.gguf_weights.read_header',return_value=(meta,heads,'digest')):
                self.assertEqual(validate_dspark(path,index)['block_size'],5)
                index.meta['general.version']='1214'
                with self.assertRaisesRegex(ValueError,'version'):
                    validate_dspark(path,index)
                meta['general.version']='1214'
                self.assertEqual(validate_dspark(path,index)['block_size'],5)
                del meta['general.version']
                with self.assertRaisesRegex(ValueError,'version'):
                    validate_dspark(path,index)
                meta['general.version']='1214'
            for changed in ({'general.architecture':'deepseek41'},{'general.version':'0910'},
                            {'dflash.embedding_length':4096},{'dflash.target_layers':[40]}):
                with self.subTest(changed=changed),patch('mana_engine.adapters.minimax.gguf_weights.read_header',return_value=({**meta,**changed},heads,'digest')):
                    with self.assertRaises(ValueError):validate_dspark(path,index)
            with patch('mana_engine.adapters.minimax.gguf_weights.read_header',return_value=(meta,heads[:1],'digest')):
                with self.assertRaisesRegex(ValueError,'Markov'):validate_dspark(path,index)

    def test_truncated_draft_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'draft.gguf';path.write_bytes(b'GGUF')
            with self.assertRaises(ValueError):validate_dspark(path,None)

if __name__=='__main__':unittest.main()
