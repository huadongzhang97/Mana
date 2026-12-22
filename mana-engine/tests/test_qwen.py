import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
from mana_engine.core.download import download
from mana_engine.adapters.qwen.qwen import QwenExecutor

class Response:
    def __init__(self, body, status=200, headers=None):
        import io
        self.stream = io.BytesIO(body)
        self.status, self.headers = status, headers or {}

    def read(self, count):
        return self.stream.read(count)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stream.close()


class QwenTests(unittest.TestCase):
    def test_download_resume_and_hash(self):
        body = b"GGUF-pinned-file-contents"
        digest = hashlib.sha256(body).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.gguf"
            path.with_suffix(".gguf.part").write_bytes(body[:7])

            def open_request(request, timeout):
                self.assertEqual(request.get_header("Range"), "bytes=7-")
                return Response(body[7:], 206, {"Content-Range": "bytes 7-%d/%d" % (len(body) - 1, len(body))})
            with patch("urllib.request.urlopen", open_request):
                record = download("https://example.invalid/pinned", path, len(body), digest)
            self.assertEqual(path.read_bytes(), body)
            self.assertEqual(record["sha256"], digest)
            with patch("urllib.request.urlopen", side_effect=AssertionError("must reuse verified file")):
                download("https://example.invalid/pinned", path, len(body), digest)
            path.write_bytes(b"x" * len(body))
            with self.assertRaisesRegex(ValueError, "SHA256"):
                download("https://example.invalid/pinned", path, len(body), digest)

    def test_download_refuses_ignored_resume_and_wrong_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.gguf"
            part = path.with_suffix(".gguf.part")
            part.write_bytes(b"GG")
            with patch("urllib.request.urlopen", return_value=Response(b"GGUF")):
                with self.assertRaisesRegex(ValueError, "resume range"):
                    download("https://example.invalid/pinned", path, 4, "0" * 64)
            self.assertEqual(part.read_bytes(), b"GG")
            part.write_bytes(b"GGUF")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                download("https://example.invalid/pinned", path, 4, "0" * 64)
            self.assertFalse(path.exists())

    def test_public_result_and_messages_use_product_worker(self):
        worker=MagicMock();worker.index.meta={'general.architecture':'qwen4exp','tokenizer.ggml.eos_token_id':2}
        worker.plan={'ram_cache_bytes':1024,'gpu_cache_bytes':2048}
        worker.generate.return_value=dict(generated_ids=[1,2],input_tokens=11,decode_toks_per_s=7,
            decode_expert_read_bytes=3,before={'expert_ram':{'direct_read_bytes':10}},
            after={'expert_ram':{'direct_read_bytes':50}})
        with patch('mana_engine.adapters.qwen.qwen.NativeGGUFModel',return_value=worker):
            m=QwenExecutor('model',prompt_cache=1)
            rows=[{'role':'user','content':'hi'}];r=m.generate(rows,8)
            self.assertEqual(worker.generate.call_args.kwargs['messages'],rows)
            self.assertTrue(worker.generate.call_args.kwargs['prefix_cache'])
            self.assertEqual(r['request_expert_read_bytes'],40)
            self.assertEqual(r['decode_tokens_per_second'],7)
            self.assertEqual(r['finish_reason'],'stop')
            m.clear_prompt_cache();worker.clear.assert_called_once()

if __name__=='__main__':unittest.main()
