"""Requested native execution must be supported rather than silently ignored."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mana_engine.adapters.hf import hf_cli
from tests import test_hf_cli_cpu


class HFCliExecutionTests(unittest.TestCase):
    def test_compiled_mimo_glm_cli_preflight_accepts_supported_configuration(self):
        for arch in ('mimo_v2','glm5_next'):
            args = test_hf_cli_cpu.HFCliCpuTests().arguments()
            args.decode_execution = 'native'
            args.expert_execution = 'optimized'
            args.cpu_experts = 6
            args.attention_backend = 'auto'
            index = SimpleNamespace(architecture=arch,
                text_config={'num_experts_per_tok':8,'max_position_embeddings':8192})
            with patch.object(hf_cli,'HFIndex',return_value=index), \
                 patch.object(hf_cli,'load_torch',side_effect=RuntimeError('passed configuration')) as load:
                with self.assertRaisesRegex(RuntimeError,'passed configuration'):
                    hf_cli.run_command(args)
                load.assert_called_once()
            for quota in (-1,9):
                args.cpu_experts = quota
                with patch.object(hf_cli,'HFIndex',return_value=index), \
                     patch.object(hf_cli,'load_torch') as load:
                    with self.assertRaisesRegex(ValueError,'explicit CPU quota'):
                        hf_cli.run_command(args)
                    load.assert_not_called()

    def test_stateful_graph_requires_glm_and_resets_on_other_modes(self):
        store = SimpleNamespace(index=SimpleNamespace(architecture='glm5_next'),
            kernels=SimpleNamespace(has_pointwise_norm=True),fused_decode_ops=False)
        model = SimpleNamespace(decode_graphs=False,stateful_decode_graphs=False)
        hf_cli.configure_decode_execution(store,model,'graph-stateful')
        self.assertTrue(store.fused_decode_ops)
        self.assertTrue(model.decode_graphs)
        self.assertTrue(model.stateful_decode_graphs)
        hf_cli.configure_decode_execution(store,model,'graph-fused')
        self.assertFalse(model.stateful_decode_graphs)
        store.index.architecture = 'mimo_v2'
        with self.assertRaisesRegex(ValueError,'stateful.*GLM'):
            hf_cli.configure_decode_execution(store,model,'graph-stateful')
        self.assertFalse(model.stateful_decode_graphs)

    def test_stateful_wrong_architecture_fails_before_loading(self):
        args = test_hf_cli_cpu.HFCliCpuTests().arguments(backend='grouped')
        args.decode_execution = 'graph-stateful'
        with patch.object(hf_cli,'HFIndex',return_value=SimpleNamespace(architecture='mimo_v2')), \
             patch.object(hf_cli,'load_torch') as load:
            with self.assertRaisesRegex(ValueError,'stateful.*GLM'):
                hf_cli.run_command(args)
            load.assert_not_called()

    def test_full_native_decode_supports_three_adapters_and_preserves_graph_fusion(self):
        events = []
        store = SimpleNamespace(index=SimpleNamespace(architecture='gpt_oss'),
            kernels=SimpleNamespace(has_pointwise_norm=True, has_rotary=True))
        model = SimpleNamespace(native_decoder=False, decode_graphs=False, _rope=lambda: None,
                                release_native_epoch=lambda: events.append('release'))
        hf_cli.configure_decode_execution(store, model, 'native')
        self.assertTrue(model.native_decoder)
        self.assertTrue(model.decode_graphs)
        self.assertTrue(store.fused_decode_ops)
        hf_cli.configure_decode_execution(store, model, 'graph-fused')
        self.assertFalse(model.native_decoder)
        for arch in ('mimo_v2','glm5_next'):
            store.index.architecture = arch
            model.stateful_decode_graphs = False
            hf_cli.configure_decode_execution(store, model, 'native')
            self.assertTrue(model.native_decoder)
            self.assertTrue(model.decode_graphs)
        store.index.architecture = 'unsupported'
        with self.assertRaisesRegex(ValueError, 'no complete native'):
            hf_cli.configure_decode_execution(store, model, 'native')

    def test_native_pipeline_requires_gpt_hybrid_all_and_releases_old_epoch(self):
        events = []
        store = SimpleNamespace(kernels=SimpleNamespace(has_grouped_gated=True),
            index=SimpleNamespace(architecture='gpt_oss'), expert_backend='hybrid', cpu_experts=-1)
        model = SimpleNamespace(native_pipeline=False, release_native_epoch=lambda: events.append('release'))
        hf_cli.configure_expert_execution(store, 'native', model)
        self.assertTrue(model.native_pipeline)
        self.assertTrue(store.fused_expert_projection)
        self.assertEqual(events, ['release'])
        hf_cli.configure_expert_execution(store, 'baseline', model)
        self.assertFalse(model.native_pipeline)
        for architecture, backend, quota in [('mimo_v2','hybrid',-1),
                ('gpt_oss','grouped',-1), ('gpt_oss','hybrid',2)]:
            store.index.architecture = architecture
            store.expert_backend, store.cpu_experts = backend, quota
            with self.assertRaisesRegex(ValueError, 'requires GPT-OSS'):
                hf_cli.configure_expert_execution(store, 'native', model)
            self.assertFalse(model.native_pipeline)

    def test_expert_optimizations_are_explicit_and_architecture_specific(self):
        for arch in ('gpt_oss','mimo_v2','glm5_next'):
            store = SimpleNamespace(kernels=SimpleNamespace(has_grouped_gated=True),
                                    index=SimpleNamespace(architecture=arch))
            hf_cli.configure_expert_execution(store,'optimized')
            self.assertTrue(store.cached_expert_descriptors)
            self.assertTrue(store.fused_expert_projection)
            self.assertEqual(store.overlap_shared_expert,arch=='glm5_next')
            hf_cli.configure_expert_execution(store,'baseline')
            self.assertFalse(store.cached_expert_descriptors)
            self.assertFalse(store.fused_expert_projection)
            self.assertFalse(store.overlap_shared_expert)

    def test_expert_optimization_missing_abi_rejected_before_flags_change(self):
        store = SimpleNamespace(kernels=None,cached_expert_descriptors=False)
        with self.assertRaisesRegex(ValueError,'rebuilt native'):
            hf_cli.configure_expert_execution(store,'optimized')
        self.assertFalse(store.cached_expert_descriptors)
        with self.assertRaisesRegex(ValueError,'unknown expert'):
            hf_cli.configure_expert_execution(store,'unsupported')

    def test_optimized_experts_require_hybrid_before_weight_loading(self):
        for backend, reference in [('serial',False),('grouped',False),('hybrid',True)]:
            args = test_hf_cli_cpu.HFCliCpuTests().arguments(backend=backend)
            args.expert_execution = 'optimized'
            args.reference_kernels = reference
            with patch.object(hf_cli,'HFIndex',return_value=SimpleNamespace(architecture='gpt_oss')), \
                 patch.object(hf_cli,'load_torch') as load:
                with self.assertRaises(ValueError):
                    hf_cli.run_command(args)
                load.assert_not_called()

    def test_modes_preserve_independent_graph_and_fusion_controls(self):
        store = SimpleNamespace(kernels=SimpleNamespace(has_pointwise_norm=True,has_rotary=True))
        model = SimpleNamespace(decode_graphs=False,_rope=lambda:None)
        for mode, fused, graph in [('graph-fused',True,True),('fused',True,False),
                                   ('graph',False,True),('eager',False,False)]:
            hf_cli.configure_decode_execution(store,model,mode)
            self.assertEqual((store.fused_decode_ops,model.decode_graphs),(fused,graph))

    def test_missing_kernel_does_not_partially_change_policy(self):
        for capability in ('has_pointwise_norm','has_rotary'):
            kernels = SimpleNamespace(has_pointwise_norm=True,has_rotary=True)
            setattr(kernels,capability,False)
            store = SimpleNamespace(kernels=kernels,fused_decode_ops=False)
            model = SimpleNamespace(decode_graphs=False,_rope=lambda:None)
            with self.assertRaisesRegex(ValueError,'rebuilt native'):
                hf_cli.configure_decode_execution(store,model,'graph-fused')
            self.assertFalse(store.fused_decode_ops)
            self.assertFalse(model.decode_graphs)

    def test_norm_only_model_needs_no_rotary_abi(self):
        store = SimpleNamespace(kernels=SimpleNamespace(has_pointwise_norm=True),fused_decode_ops=False)
        model = SimpleNamespace()
        hf_cli.configure_decode_execution(store,model,'fused')
        self.assertTrue(store.fused_decode_ops)
        with self.assertRaisesRegex(ValueError,'does not support'):
            hf_cli.configure_decode_execution(store,model,'graph')

    def test_eager_needs_no_optional_kernel_abi(self):
        store = SimpleNamespace(kernels=None)
        hf_cli.configure_decode_execution(store,SimpleNamespace(),'eager')
        self.assertFalse(store.fused_decode_ops)

    def test_reference_and_unsupported_graph_rejected_before_torch(self):
        for arch, reference in [('gpt_oss',True),('unsupported',False)]:
            args = test_hf_cli_cpu.HFCliCpuTests().arguments(backend='grouped')
            args.reference_kernels = reference
            args.decode_execution = 'graph-fused'
            with patch.object(hf_cli,'HFIndex',return_value=SimpleNamespace(architecture=arch)), \
                 patch.object(hf_cli,'load_torch') as load:
                with self.assertRaises(ValueError):
                    hf_cli.run_command(args)
                load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
