import unittest
from unittest.mock import patch,MagicMock
from pathlib import Path
from mana_engine.backends.deepseek41.execution import resolve_execution
from mana_engine.backends.shared.native_build import native_build
from mana_engine.core.runtime_spec import capabilities
from mana_engine.adapters.qwen.qwen import QwenExecutor

class ProductNativeTests(unittest.TestCase):
    def test_qwen_fixed_hybrid_preserves_decode_placement(self):
        from mana_engine.backends.deepseek41.execution import qwen_environment
        key='MANA_ENGINE_QWEN_GPU_HANDOFF'
        def policy(cpu,automatic=True,**overrides):
            return qwen_environment(automatic=automatic,adaptive_ram=False,ram_bytes=4*2**30,
                                    cpu_experts=cpu,expert_execution='gpu',environ=overrides)
        for cpu,expected in [(None,'1'),(0,'1'),(1,'0'),(2,'0')]:
            self.assertEqual(policy(cpu)[key],expected)
        self.assertNotIn(key,policy(2,automatic=False))
        self.assertEqual(policy(2,**{key:'1'})[key],'1')
        with self.assertRaises(ValueError):
            policy(2,**{key:'on'})

    def test_qwen_legacy_cache_overrides_reach_shared_policy(self):
        from mana_engine.backends.deepseek41.execution import qwen_environment
        kw=dict(automatic=True,adaptive_ram=False,ram_bytes=16*2**30,cpu_experts=None,expert_execution='gpu')
        for name in ('DEMAND_HISTORY','PREFIX_HOST_SEED','PREFILL_COMPLEMENT'):
            legacy='MANA_ENGINE_QWEN_'+name;canonical='MANA_ENGINE_EXPERT_'+name
            x=qwen_environment(**kw,environ={legacy:'0'})
            self.assertEqual(x[canonical],'0')
            x=qwen_environment(**kw,environ={legacy:'0',canonical:'1'})
            self.assertNotIn(canonical,x)
            with self.assertRaises(ValueError):qwen_environment(**kw,environ={legacy:'yes'})

    def test_shared_controls_include_cpu_gpu_supply_and_workset(self):
        p=resolve_execution(dict(ram_cache_bytes=1,ram_headroom_bytes=0),mode='auto',full_expert_bytes=100,
            cpu_experts=None,prepared_supported=False,free_ram=0,environ={},max_cpu_experts=10)
        for k in ('MANA_ENGINE41_CPU_ACQUIRE_PARALLEL','MANA_ENGINE41_HOST_JOINT_SUPPLY','MANA_ENGINE_PREFILL_WORKSET'):
            self.assertEqual(p['environment'][k],'1')
        self.assertEqual(p['automatic_cpu_expert_max'],10)
    def test_qwen_uses_shared_product_api(self):
        worker=MagicMock();worker.index.meta={'general.architecture':'qwen4exp'}
        with patch('mana_engine.adapters.qwen.qwen.NativeGGUFModel',return_value=worker) as factory:
            model=QwenExecutor('weights',ram_cache_gib=16,gpu_cache_gib=12,cpu_workers=16)
            self.assertEqual(factory.call_args.kwargs['cpu_threads'],16)
            self.assertIs(model.model,worker);model.close();worker.close.assert_called_once()
    def test_external_fallback_is_never_silent(self):
        with patch('mana_engine.adapters.qwen.qwen.NativeGGUFModel') as factory:
            for opts in ({'backend':'external'},{'engine':'old.exe'},{'mtp':True}):
                with self.assertRaises(ValueError):QwenExecutor('weights',**opts)
            factory.assert_not_called()
    def test_capabilities_match_independent_executors(self):
        q=capabilities(dict(family='qwen',format='gguf',path='weights'))
        self.assertEqual(q['backend'],'qwen-gguf');self.assertFalse(q['speculative'])
        d=capabilities(dict(family='deepseek',format='safetensors',path='weights'))
        self.assertEqual(d['backend'],'deepseek-native');self.assertFalse(d['speculative'])
    def test_minimax_gguf_uses_same_worker_for_all_directory_names(self):
        for name in ('MiniMax-M2.7-GGUF-UD-Q4_K_M','MiniMax-IQ2','renamed-model'):
            self.assertEqual(capabilities(dict(family='minimax',format='gguf',path=name))['backend'],'shared-gguf')

    def test_default_minimax_cli_calls_shared_product_worker(self):
        import argparse,tempfile
        from mana_engine.adapters.minimax import minimax_cli
        p=argparse.ArgumentParser();minimax_cli.add_commands(p.add_subparsers(dest='command'))
        with tempfile.TemporaryDirectory() as td:
            args=p.parse_args(['minimax-run','--model','weights','--context','128','--tokens','1','--raw','--output',str(Path(td)/'result.json')])
            worker=MagicMock();worker.inspect_prompt.return_value={'input_tokens':3}
            worker.generate.return_value=dict(text='A',generated_tokens=1,ttft_ms=1,decode_toks_per_s=0,
                decode_expert_read_bytes=0,reused_prefix_tokens=0,input_tokens=3,finish_reason='length')
            with patch('mana_engine.backends.shared.gguf_runtime.NativeGGUFModel',return_value=worker) as factory:
                minimax_cli.run_command(args)
            self.assertIsNone(factory.call_args.kwargs['chunk'])
            worker.generate.assert_called_once();worker.close.assert_called_once()

    def test_qwen_cpu_service_dependencies_and_explicit_quota(self):
        from mana_engine.backends.deepseek41.execution import qwen_environment
        kw=dict(automatic=True,adaptive_ram=False,ram_bytes=16*2**30,cpu_experts=None,expert_execution='gpu')
        self.assertEqual(qwen_environment(**kw,environ={})['MANA_ENGINE_QWEN_PERSISTENT_CPU'],'1')
        self.assertEqual(qwen_environment(**dict(kw,cpu_experts=4),environ={})['MANA_ENGINE_QWEN_PERSISTENT_CPU'],'0')
        self.assertEqual(qwen_environment(**kw,environ={'MANA_ENGINE_QWEN_EARLY_CPU':'0'})['MANA_ENGINE_QWEN_PERSISTENT_CPU'],'0')
        with self.assertRaisesRegex(ValueError,'requires early'):
            qwen_environment(**kw,environ={'MANA_ENGINE_QWEN_EARLY_CPU':'0','MANA_ENGINE_QWEN_PERSISTENT_CPU':'1'})
        for key in ('MANA_ENGINE41_DEVICE_ROUTE','MANA_ENGINE41_GRAPH_ROUTE'):
            self.assertEqual(qwen_environment(**kw,environ={key:'0'})['MANA_ENGINE_QWEN_PERSISTENT_CPU'],'0')
            with self.assertRaisesRegex(ValueError,'routing'):
                qwen_environment(**kw,environ={key:'0','MANA_ENGINE_QWEN_PERSISTENT_CPU':'1'})
        explicit={'MANA_ENGINE_QWEN_PERSISTENT_CPU':'1','MANA_ENGINE_QWEN_EARLY_CPU':'1','MANA_ENGINE_QWEN_PERSISTENT_SUPPLY':'1'}
        with self.assertRaisesRegex(ValueError,'routing'):
            qwen_environment(**dict(kw,automatic=False),environ=explicit)
        explicit.update(MANA_ENGINE41_DEVICE_ROUTE='1',MANA_ENGINE41_GRAPH_ROUTE='1')
        self.assertEqual(qwen_environment(**dict(kw,automatic=False),environ=explicit)['MANA_ENGINE_QWEN_PERSISTENT_CPU'],'1')
    def test_receipts_point_to_product_builds(self):
        for profile in ('shared','qwen','qwen8','route4','route8'):
            b=native_build(profile);parts=Path(b['engine']).parts
            self.assertNotIn('runs',parts);self.assertNotIn('research',parts)

class RequestProtocolTests(unittest.TestCase):
    def test_resident_deadline_drains_and_retains_native_worker(self):
        import queue, tempfile, threading
        from unittest.mock import Mock
        from mana_engine.backends.deepseek41.runtime import DeepSeek41Model
        with tempfile.TemporaryDirectory() as folder:
            model=DeepSeek41Model.__new__(DeepSeek41Model)
            model.timeout=.01;model.close=Mock();model.events=queue.Queue()
            model._generating=True;model.cancel_marker=Path(folder)/'generation.cancel'
            timer=threading.Timer(.05,lambda:model.events.put({'event':'cancelled'}))
            timer.start()
            try:
                result=next(model._events())
            finally:timer.join()
            self.assertEqual(result['event'],'cancelled')
            self.assertIn('time limit',result['message'])
            self.assertTrue(model.cancel_marker.is_file());model.close.assert_not_called()
            model._generating=False;model.cancel_marker.unlink()
            timer=threading.Timer(.05,lambda:model.events.put({'event':'prompt_info'}));timer.start()
            try:self.assertEqual(next(model._events()),{'event':'prompt_info'})
            finally:timer.join()
            self.assertFalse(model.cancel_marker.exists());model.close.assert_not_called()

    def test_cli_without_residency_contract_keeps_its_hard_deadline(self):
        import queue
        from unittest.mock import Mock
        from mana_engine.backends.deepseek41.runtime import DeepSeek41Model
        model=DeepSeek41Model.__new__(DeepSeek41Model)
        model.timeout=.001;model.close=Mock();model.events=queue.Queue();model.directory=Path('.')
        with self.assertRaises(TimeoutError):next(model._events())
        model.close.assert_called_once_with(force=True)

    def worker(self):
        import io
        from types import SimpleNamespace
        from mana_engine.backends.deepseek41.runtime import DeepSeek41Model
        m=DeepSeek41Model.__new__(DeepSeek41Model)
        m.native_profile='qwen';m.prefill_schedule='auto';m.activation_bytes=1024
        m.index=SimpleNamespace(meta={'tokenizer.ggml.tokens':['a','b','c']})
        m.job={'context':128,'chunk':64};m.process=SimpleNamespace(stdin=io.StringIO())
        m.close=MagicMock();return m
    def test_invalid_request_does_not_contaminate_worker(self):
        m=self.worker()
        for kw in ({'tokens':True},{'tokens':0},{'input_ids':[3]},{'input_ids':[]},
                   {'input_ids':[True]},{'prefill_schedule':'unknown'},{'audit_rows':0}):
            with self.subTest(kw=kw),self.assertRaises(ValueError):m.generate('hello',raw=True,**kw)
        self.assertEqual(m.process.stdin.getvalue(),'');m.close.assert_not_called()
    def test_interrupted_stream_is_not_reused(self):
        m=self.worker();m._events=lambda:iter([{'event':'token','id':0,'bytes':[65]}])
        def fail(text):raise RuntimeError('consumer failed')
        with self.assertRaisesRegex(RuntimeError,'consumer failed'):
            m.generate('hello',raw=True,on_token=fail)
        m.close.assert_called_once_with(force=True)
    def test_legacy_token_callback_receives_real_ids_and_utf8_text(self):
        m=self.worker();received=[]
        m._events=lambda:iter([{'event':'token','id':1,'bytes':[0xe4]}, {'event':'token','id':2,'bytes':[0xb8,0xad]}])
        with self.assertRaisesRegex(RuntimeError,'incomplete'):
            m.generate('hello',raw=True,on_token_ids=lambda ids,text:received.append((ids,text)))
        self.assertEqual(received,[([1],''),([1,2],'中')])

    def test_teacher_history_is_supported_by_all_native_profiles(self):
        for profile in ('shared','qwen','qwen8','route4','route8'):
            m=self.worker();m.native_profile=profile;m._events=lambda:iter([])
            # Request is accepted; a deliberately empty worker stream is rejected.
            with self.assertRaises(RuntimeError):m.generate('hello',tokens=2,raw=True,teacher_ids=[1])
            self.assertIn('"teacher_ids": [1]',m.process.stdin.getvalue())
    def test_single_call_residency_is_accepted_by_all_native_profiles(self):
        for profile in ('shared','qwen','qwen8','route4','route8'):
            m=self.worker();m.native_profile=profile;m._events=lambda:iter([])
            with self.assertRaises(RuntimeError):m.generate('hello',raw=True,prefill_schedule='warm')
            self.assertIn('"prefill_schedule": "warm"',m.process.stdin.getvalue())
    def test_teacher_and_speculation_are_not_combined(self):
        m=self.worker();m.draft_info={'block_size':2}
        with self.assertRaisesRegex(ValueError,'speculative'):m.generate('hello',tokens=2,raw=True,teacher_ids=[1])
        self.assertEqual(m.process.stdin.getvalue(),'')
    def test_force_tokens_rejects_draft_before_submission(self):
        m=self.worker();m.draft_info={'block_size':2}
        with self.assertRaisesRegex(ValueError,'force_tokens'):m.generate('hello',force_tokens=True)
        self.assertEqual(m.process.stdin.getvalue(),'')
    def test_qwen_rejects_ignored_legacy_knobs(self):
        with patch('mana_engine.adapters.qwen.qwen.NativeGGUFModel') as f:
            for kw in ({'prompt_cache':8},{'gpu_overlap':'compact'},{'suffix_draft':2}):
                with self.assertRaises(ValueError):QwenExecutor('weights',**kw)
            f.assert_not_called()
    def test_cli_exposes_only_product_backend(self):
        import argparse
        from mana_engine.adapters.qwen.qwen_cli import add_commands,executor
        p=argparse.ArgumentParser();add_commands(p.add_subparsers(dest='command'))
        a=p.parse_args(['qwen-run','--model','weights','--cpu-experts','4','--fixed-ram','--prefill-schedule','fixed-safe'])
        with patch('mana_engine.adapters.qwen.qwen.QwenExecutor') as f:
            executor(a,Path('run'))
            self.assertEqual(f.call_args.kwargs['cpu_experts'],4)
            self.assertFalse(f.call_args.kwargs['adaptive_ram'])

if __name__=='__main__':unittest.main()
