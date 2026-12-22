import unittest
from mana_engine.backends.deepseek41.execution import resolve_execution

class PersistentServicePolicyTests(unittest.TestCase):
    def resolve(self, **overrides):
        args=dict(mode='auto',architecture='deepseek41',full_expert_bytes=100*2**30,
                  cpu_experts=None,prepared_supported=False,free_ram=200*2**30,environ={})
        args.update(overrides)
        return resolve_execution(dict(ram_cache_bytes=16*2**30,ram_headroom_bytes=12*2**30),**args)['environment']

    def test_qualified_automatic_service_uses_sleeping_workers(self):
        x=self.resolve()
        for name in ('GRAPH_ROUTE','DEVICE_ROUTE','SUPPLY_MAILBOX','EARLY_CPU','PERSISTENT_CPU'):
            self.assertEqual(x['MANA_ENGINE41_'+name],'1')
        self.assertEqual(x['MANA_ENGINE41_SPIN_TEAM'],'0')
        self.assertEqual(x['MANA_ENGINE41_CPU_PREPARED_MIB'],'0')

    def test_other_architectures_and_fixed_placement_keep_existing_policy(self):
        for architecture in (None,'qwen4exp','deepseek4','openai-moe','minimax-m2','mimo2','glm5-next'):
            self.assertNotIn('MANA_ENGINE41_PERSISTENT_CPU',self.resolve(architecture=architecture))
        for quota in (0,2,6):
            self.assertNotIn('MANA_ENGINE41_PERSISTENT_CPU',self.resolve(cpu_experts=quota))
        self.assertEqual(self.resolve(mode='manual'),{})

    def test_dependency_opt_out_disables_automatic_service(self):
        for key in ('GRAPH_ROUTE','DEVICE_ROUTE','SUPPLY_MAILBOX','EARLY_CPU'):
            x=self.resolve(environ={'MANA_ENGINE41_'+key:'0'})
            self.assertEqual(x['MANA_ENGINE41_PERSISTENT_CPU'],'0')
        x=self.resolve(environ={'MANA_ENGINE41_PERSISTENT_CPU':'0'})
        self.assertEqual(x['MANA_ENGINE41_PERSISTENT_CPU'],'0')

    def test_incompatible_explicit_service_fails_before_native_launch(self):
        for key in ('GRAPH_ROUTE','DEVICE_ROUTE','SUPPLY_MAILBOX','EARLY_CPU'):
            with self.assertRaisesRegex(ValueError,'requires'):
                self.resolve(environ={'MANA_ENGINE41_PERSISTENT_CPU':'1','MANA_ENGINE41_'+key:'0'})
        self.assertEqual(self.resolve(environ={'MANA_ENGINE41_SPIN_TEAM':'1'})['MANA_ENGINE41_SPIN_TEAM'],'1')
        for bad in ('true','2','-1'):
            with self.assertRaises(ValueError):self.resolve(environ={'MANA_ENGINE41_SPIN_TEAM':bad})

if __name__=='__main__':unittest.main()
