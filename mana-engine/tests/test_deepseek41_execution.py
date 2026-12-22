import unittest
from mana_engine.backends.deepseek41.execution import resolve_execution
G=2**30
class ExecutionPolicyTests(unittest.TestCase):
    def test_secondary_gpu_restores_are_not_pcie_traffic(self):
        from mana_engine.backends.deepseek41.runtime import expert_transport
        before=dict(device_route=dict(pcie_read_bytes=100),expert_h2d_bytes=20,victim_cache=dict(hit_bytes=0))
        after=dict(device_route=dict(pcie_read_bytes=180),expert_h2d_bytes=30,victim_cache=dict(hit_bytes=25))
        x=expert_transport(before,after)
        self.assertEqual(x['decode_expert_primary_fill_bytes'],80)
        self.assertEqual(x['decode_expert_gpu_restore_bytes'],25)
        self.assertEqual(x['decode_expert_mapped_pcie_bytes'],55)
        self.assertEqual(x['decode_expert_transport_bytes'],65)
        del before['victim_cache'];del after['victim_cache']
        self.assertEqual(expert_transport(before,after)['decode_expert_transport_bytes'],90)
        after['victim_cache']=dict(hit_bytes=81)
        with self.assertRaises(RuntimeError):expert_transport(before,after)

    def test_elastic_phase_cache_is_opt_in_and_scoped(self):
        name='MANA_ENGINE41_ELASTIC_VICTIM_MIB'
        def resolve(arch='deepseek41',ram=8,gpu=8,env=None):
            return resolve_execution(dict(ram_cache_bytes=ram*G,gpu_cache_bytes=gpu*G,ram_headroom_bytes=6*G),mode='auto',full_expert_bytes=108*G,cpu_experts=None,prepared_supported=False,free_ram=80*G,environ=env or {},architecture=arch)['environment']
        self.assertNotIn(name,resolve())
        self.assertEqual(resolve(env={name:'4096'})[name],'4096')
        for value in ('-1','16385','nan','1.5','+1',''):
            with self.assertRaises(ValueError):resolve(env={name:value})
        for arch,ram,gpu in (('qwen4exp',8,8),('deepseek41',108,8),('deepseek41',8,0)):
            with self.assertRaises(ValueError):resolve(arch,ram,gpu,{name:'4096'})
        for flag in ('MANA_ENGINE41_GRAPH_ROUTE','MANA_ENGINE41_DEVICE_ROUTE'):
            with self.assertRaises(ValueError):resolve(env={name:'4096',flag:'0'})
        for flag in ('MANA_ENGINE41_VICTIM_HOST_AWARE','MANA_ENGINE41_VICTIM_DISPATCH'):
            for value in ('2','-1','yes'):
                with self.assertRaises(ValueError):resolve(env={flag:value})

    def resolve(self,**kwargs):
        options=dict(mode='auto',full_expert_bytes=108*G,cpu_experts=None,prepared_supported=True,short_prefix_supported=True,free_ram=200*G,environ={})
        options.update(kwargs)
        return resolve_execution(dict(ram_cache_bytes=108*G,ram_headroom_bytes=12*G),**options)
    def test_progressive_supply_scope_overrides_and_dependencies(self):
        def resolve(arch='deepseek41',ram=8,gpu=8,cpu=None,mode='auto',env=None):
            return resolve_execution(dict(ram_cache_bytes=ram*G,gpu_cache_bytes=gpu*G,ram_headroom_bytes=6*G),mode=mode,full_expert_bytes=108*G,cpu_experts=cpu,prepared_supported=False,free_ram=80*G,environ=env or {},architecture=arch)['environment']
        name='MANA_ENGINE41_PROGRESSIVE_GATHER'
        self.assertEqual(resolve()[name],'1')
        self.assertEqual(resolve(cpu=0)[name],'1')
        self.assertNotIn(name,resolve(cpu=2))
        self.assertNotIn(name,resolve(arch='qwen4exp'))
        self.assertNotIn(name,resolve(ram=108))
        self.assertNotIn(name,resolve(gpu=0))
        self.assertNotIn(name,resolve(mode='manual'))
        self.assertEqual(resolve(env={name:'0'})[name],'0')
        self.assertEqual(resolve(env={'MANA_ENGINE41_SUPPLY_MAILBOX':'0'})[name],'0')
        with self.assertRaises(ValueError):resolve(env={name:'1','MANA_ENGINE41_SUPPLY_MAILBOX':'0'})
        for value in ('-1','2','yes'):
            with self.assertRaises(ValueError):resolve(env={name:value})

    def test_managed_mapping_policy_keeps_architecture_and_manual_boundaries(self):
        for name in ('MANA_ENGINE_MANAGED_UNMAP',):
            self.assertEqual(self.resolve(architecture='deepseek41')['environment'][name],'1')
            self.assertNotIn(name,self.resolve(architecture='qwen4exp')['environment'])
            self.assertNotIn(name,self.resolve(architecture='deepseek41',mode='manual')['environment'])
            self.assertEqual(self.resolve(architecture='deepseek41',environ={name:'0'})['environment'][name],'0')
            for value in ('-1','2','yes'):
                with self.assertRaises(ValueError):self.resolve(environ={name:value})

    def test_paged_row_supply_override_and_validation(self):
        name='MANA_ENGINE_PREFILL_PAGED_ROWS'
        self.assertEqual(self.resolve()['environment'][name],'1')
        self.assertEqual(self.resolve(environ={name:'0'})['environment'][name],'0')
        self.assertNotIn(name,self.resolve(mode='manual')['environment'])
        for value in ('-1','2','yes'):
            with self.assertRaises(ValueError):self.resolve(environ={name:value})

    def test_bounded_prefill_window_defaults_and_override(self):
        def resolve(arch='deepseek41',env=None):
            return resolve_execution(dict(ram_cache_bytes=8*G,gpu_cache_bytes=8*G,ram_headroom_bytes=6*G),mode='auto',full_expert_bytes=108*G,cpu_experts=0,prepared_supported=False,free_ram=32*G,environ=env or {},architecture=arch)['environment']
        name='MANA_ENGINE_EXPERT_READAHEAD_MIB'
        self.assertEqual(resolve()[name],'2048')
        self.assertNotIn(name,resolve('qwen4exp'))
        self.assertEqual(resolve(env={name:'512'})[name],'512')
        for value in ('0','4097','-1','nan','1.5'):
            with self.assertRaises(ValueError):resolve(env={name:value})

    def test_resident_profile_budgets_extra_ram_and_bounds_prepare(self):
        x=self.resolve();self.assertEqual(x['cpu_execution_cache_bytes'],8*G);self.assertEqual(x['cpu_prepare_budget_ms'],100)
        self.assertEqual(x['environment']['MANA_ENGINE41_JOINT_FEEDBACK'],'2')
        self.assertEqual(x['environment']['MANA_ENGINE41_PHASE_CACHE'],'1')
        self.assertEqual(self.resolve(free_ram=122*G)['cpu_execution_cache_bytes'],2*G)
    def test_ram_shortfall_and_unsupported_kernel_disable_auto_extra_cache(self):
        x=resolve_execution(dict(ram_cache_bytes=20*G,ram_headroom_bytes=12*G),mode='auto',full_expert_bytes=108*G,cpu_experts=None,prepared_supported=True,free_ram=32*G,environ={})
        self.assertFalse(x['expert_residency_possible']);self.assertEqual(x['cpu_execution_cache_bytes'],0)
        self.assertEqual(x['environment']['MANA_ENGINE41_PHASE_CACHE'],'1')
        self.assertEqual(self.resolve(prepared_supported=False)['cpu_execution_cache_bytes'],0)
        self.assertEqual(self.resolve(prepared_supported=False)['environment']['MANA_ENGINE41_PREFIX_MICROBATCH'],'0')
        self.assertEqual(self.resolve(cpu_experts=0)['cpu_execution_cache_bytes'],0)
    def test_manual_does_not_inject_defaults_or_change_parent_environment(self):
        e={'MANA_ENGINE41_CPU_PHASED':'0','OTHER':'untouched'};copy=dict(e)
        x=self.resolve(mode='manual',environ=e)
        self.assertEqual(e,copy);self.assertEqual(x['environment'],{'MANA_ENGINE41_CPU_PHASED':'0'})
        self.assertEqual(x['cpu_prepare_budget_ms'],0)
    def test_explicit_values_override_environment_and_disabled_prerequisites(self):
        x=self.resolve(environ={'MANA_ENGINE41_CPU_PREPARED_MIB':'8','MANA_ENGINE41_PREPARE_MS':'22'},cpu_cache_mib=0,prepare_ms=0)
        self.assertEqual(x['cpu_execution_cache_bytes'],0);self.assertEqual(x['cpu_prepare_budget_ms'],0)
        self.assertEqual(self.resolve(environ={'MANA_ENGINE41_PHASE_CACHE':'0'})['environment']['MANA_ENGINE41_PHASE_CACHE'],'0')
        x=self.resolve(environ={'MANA_ENGINE41_DEVICE_ROUTE':'0','MANA_ENGINE41_CPU_PHASED':'0'})
        self.assertEqual(x['environment']['MANA_ENGINE41_GRAPH_ROUTE'],'0');self.assertEqual(x['cpu_execution_cache_bytes'],0)
    def test_partial_iq1_kernel_support_does_not_enable_short_prefix_policy(self):
        x=self.resolve(prepared_supported=True,short_prefix_supported=False)
        self.assertEqual(x['cpu_execution_cache_bytes'],8*G)
        self.assertEqual(x['environment']['MANA_ENGINE41_PREFIX_MICROBATCH'],'0')
        self.assertEqual(self.resolve()['environment']['MANA_ENGINE41_PREFIX_MICROBATCH'],'1')
    def test_automatic_cpu_ceiling_default_override_and_validation(self):
        self.assertEqual(self.resolve()['automatic_cpu_expert_max'],6)
        self.assertEqual(self.resolve(environ={'MANA_ENGINE41_AUTO_CPU_MAX':'2'})['automatic_cpu_expert_max'],2)
        self.assertNotIn('MANA_ENGINE41_AUTO_CPU_MAX',self.resolve(cpu_experts=0)['environment'])
        self.assertEqual(self.resolve(mode='manual')['environment'],{})
        for value in ('0','7','nan','2.5'):
            with self.assertRaises(ValueError):self.resolve(environ={'MANA_ENGINE41_AUTO_CPU_MAX':value})
    def test_prefill_supply_defaults_and_explicit_opt_out(self):
        for key in ('MANA_ENGINE_PREFILL_AHEAD','MANA_ENGINE_PREFILL_FULL_WINDOW'):
            self.assertNotIn(key,self.resolve()['environment'])
            for v in ('0','1'):
                self.assertEqual(self.resolve(environ={key:v})['environment'][key],v)
                self.assertEqual(self.resolve(mode='manual',environ={key:v})['environment'],{key:v})
            with self.assertRaises(ValueError):self.resolve(environ={key:'yes'})
        names=('MANA_ENGINE_PREFILL_PIPELINE','MANA_ENGINE_PREFILL_GPU_FILTER','MANA_ENGINE_PREFILL_REUSE')
        for name in names:
            self.assertEqual(self.resolve()['environment'][name],'1')
            self.assertEqual(self.resolve(environ={name:'0'})['environment'][name],'0')
            self.assertEqual(self.resolve(mode='manual',environ={name:'0'})['environment'],{name:'0'})
            with self.assertRaises(ValueError):self.resolve(environ={name:'yes'})
        self.assertEqual(self.resolve(mode='manual')['environment'],{})
    def test_supply_defaults_and_explicit_opt_out(self):
        names=('MANA_ENGINE41_SUPPLY_MAILBOX','MANA_ENGINE41_PIN_RECYCLE','MANA_ENGINE41_PREFILL_HANDOFF')
        for name in names:
            self.assertEqual(self.resolve(cpu_experts=0)['environment'][name],'1')
            self.assertEqual(self.resolve(environ={name:'0'})['environment'][name],'0')
            self.assertEqual(self.resolve(mode='manual',environ={name:'0'})['environment'],{name:'0'})
            with self.assertRaises(ValueError):self.resolve(environ={name:'yes'})
        for cpu in (None,1,4,6):
            flags=self.resolve(cpu_experts=cpu)['environment']
            self.assertEqual([flags[n] for n in names],['1','1','0'])
        self.assertEqual(self.resolve(environ={names[0]:'1'})['environment'][names[0]],'1')
        self.assertEqual(self.resolve(mode='manual')['environment'],{})
    def test_bad_budgets_rejected(self):
        for value in (-1,float('nan'),float('inf'),60001,True):
            with self.assertRaises(ValueError):self.resolve(prepare_ms=value)
        for value in (-1,1.5,262145):
            with self.assertRaises(ValueError):self.resolve(cpu_cache_mib=value)
        with self.assertRaises(ValueError):self.resolve(environ={'MANA_ENGINE41_PREPARE_MS':'nan'})
    def test_shared_cache_policy_is_explicit_and_validated(self):
        for flag in ('MANA_ENGINE_EXPERT_DEMAND_HISTORY','MANA_ENGINE_EXPERT_SIZE_REUSE','MANA_ENGINE_EXPERT_PREFIX_HOST_SEED','MANA_ENGINE_EXPERT_PREFILL_COMPLEMENT'):
            self.assertEqual(self.resolve()['environment'][flag],'1')
            self.assertNotIn(flag,self.resolve(mode='manual')['environment'])
            for value in ('0','1'):
                result=self.resolve(environ={flag:value})
                self.assertEqual(result['environment'][flag],value)
                self.assertIn(flag,result['environment_overrides'])
            with self.assertRaises(ValueError):self.resolve(environ={flag:'yes'})
    def test_request_batch_cannot_exceed_allocated_workspace(self):
        from mana_engine.backends.deepseek41.runtime import DeepSeek41Model
        model=DeepSeek41Model.__new__(DeepSeek41Model);model.job={'chunk':1024}
        for value in (0,-1,1025,1.5,True):
            with self.assertRaisesRegex(ValueError,'batch capacity'):
                model.generate('test',prefill_chunk=value)
    def test_result_delivery_mode_rejects_removed_trials_before_launch(self):
        for mode in ('auto','manual'):
            for value in ('0','1'):
                x=self.resolve(mode=mode,environ={'MANA_ENGINE_EXPERT_RESULT_MODE':value})
                self.assertEqual(x['environment']['MANA_ENGINE_EXPERT_RESULT_MODE'],value)
            for value in ('2','3','yes','-1','1.0'):
                with self.assertRaises(ValueError):self.resolve(mode=mode,environ={'MANA_ENGINE_EXPERT_RESULT_MODE':value})
    def test_ram_ready_dispatch_requires_presence_and_is_opt_in(self):
        def resolve(env):
            return resolve_execution(dict(ram_cache_bytes=8*G,gpu_cache_bytes=8*G,ram_headroom_bytes=6*G),mode='auto',full_expert_bytes=108*G,cpu_experts=None,prepared_supported=False,free_ram=32*G,environ=env,architecture='deepseek41')['environment']
        name='MANA_ENGINE41_RAM_READY_CPU'
        self.assertNotIn(name,resolve({}))
        for old in ('MANA_ENGINE41_READY_DISPATCH','MANA_ENGINE41_READY_COST'):
            with self.assertRaises(ValueError):resolve({old:'1'})
        base={'MANA_ENGINE41_ELASTIC_VICTIM_MIB':'4096','MANA_ENGINE41_VICTIM_HOST_AWARE':'1'}
        self.assertEqual(resolve(dict(base,**{name:'1'}))[name],'1')
        for value in ('2','3','-1','yes'):
            with self.assertRaises(ValueError):resolve(dict(base,**{name:value}))
        for env in ({name:'1'},{name:'1','MANA_ENGINE41_ELASTIC_VICTIM_MIB':'4096'}):
            with self.assertRaises(ValueError):resolve(env)

    def test_cli_default_and_opt_out(self):
        import argparse
        from mana_engine.adapters.deepseek41.cli import add_commands
        p=argparse.ArgumentParser();add_commands(p.add_subparsers(dest='command'))
        x=p.parse_args(['deepseek41-run']);self.assertEqual(x.optimization,'auto');self.assertIsNone(x.cpu_experts)
        x=p.parse_args(['deepseek41-run','--cpu-experts','0','--cpu-cache-mib','0','--optimization','manual'])
        self.assertEqual(x.cpu_experts,0);self.assertEqual(x.cpu_cache_mib,0);self.assertEqual(x.optimization,'manual')
if __name__=='__main__':unittest.main()
