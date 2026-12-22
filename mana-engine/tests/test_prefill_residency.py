import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mana_engine.backends.shared.prefill_policy import graph_width, checkpoint_limit, MIB
from mana_engine.core.prefill_loan import WindowLoan
from mana_engine.core.expert_arena import ExpertArena
from mana_engine.core.weight_runtime import load_torch


class PolicyTests(unittest.TestCase):
    def test_snapshot_policy(self):
        from mana_engine.backends.deepseek41.execution import resolve_execution
        def resolve(value):
            return resolve_execution(dict(ram_cache_bytes=8<<30, gpu_cache_bytes=3<<30,ram_headroom_bytes=2<<30),
                    mode='auto',full_expert_bytes=24<<30,cpu_experts=0,prepared_supported=False,
                    free_ram=32<<30,environ={'MANA_ENGINE_PREFILL_SNAPSHOTS':value})['environment']
        for key in ('auto','pageable','pinned'):
            self.assertEqual(resolve(key)['MANA_ENGINE_PREFILL_SNAPSHOTS'],key)
        with self.assertRaises(ValueError):
            resolve('unknown')

    def width(self, **changes):
        args = dict(context=12288, free=22720*MIB, dense=3<<30, cache=8<<30,
                    reserve=1536*MIB, auto_gpu=True, expert_bytes=146<<30, hidden=4096,
                    layers=40, eligible=True)
        return graph_width(4096, **dict(args, **changes))

    def test_layer_floor_uses_smallest_device(self):
        from mana_engine.backends.shared.prefill_policy import layer_free_floor
        with patch('subprocess.run',return_value=SimpleNamespace(stdout='24000\n11400\n')):
            self.assertEqual(layer_free_floor(),11400*MIB)
        for data in ('', '20480\nN/A', '8192\n0'):
            with patch('subprocess.run',return_value=SimpleNamespace(stdout=data)):
                self.assertIsNone(layer_free_floor())

    def test_snapshots_leave_headroom(self):
        gib=1<<30
        plan=dict(ram_cache_bytes=28*gib,ram_headroom_bytes=12*gib)
        for context,free,expected in [(4096,48,1),(8192,48,2),(20480,48,4),
                                     (16384,41,1),(16384,42,2),(16384,34,1)]:
            self.assertEqual(checkpoint_limit(context=context,free=free*gib,plan=plan),expected*gib)

    def test_admission(self):
        self.assertEqual(self.width(),8192)
        for change in (dict(free=None),dict(free=22719*MIB),dict(context=20480),
                       dict(context=4096),dict(eligible=False),dict(hidden=0),
                       dict(auto_gpu=False,cache=20<<30)):
            self.assertEqual(self.width(**change),4096)
        self.assertEqual(self.width(expert_bytes=72<<30,context=20480,free=22816*MIB),8192)


class LoanTests(unittest.TestCase):
    def setUp(self):
        self.torch = load_torch()
        # Use the production arena and heap, redirecting only CUDA allocation
        # and the stream fence in CPU-only testing environments.
        torch = self.torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        api = torch if self.device=='cuda' else SimpleNamespace(
            empty=lambda shape,dtype,device:torch.empty(shape,dtype=dtype),
            uint8=torch.uint8,cuda=Mock())
        self.gpu = ExpertArena(api,Mock(),'gpu',4096,512,'retained')
        self.host = ExpertArena(api,Mock(),'gpu',4096,512,'retained')
        self.store = SimpleNamespace(gpu=self.gpu,host=self.host)
        self.addCleanup(self.host.close)
        self.addCleanup(self.gpu.close)

    def fill(self):
        for i in range(8):
            for arena in (self.gpu,self.host):
                arena.acquire((i,0), lambda row: row.fill_(i+1)).close()

    def test_boundary_and_gathers_share_distinct_warm_slices(self):
        t=self.torch
        self.fill()
        before=self.gpu.data.clone()
        x=t.arange(64,device=self.device,dtype=t.float32)
        with WindowLoan(self.store,0) as loan:
            h=loan.residual(t,x,x)
            temp=loan.empty(t,x.shape,x.device,x.dtype,zero=True)
            self.assertEqual(h.data_ptr()+256,temp.data_ptr())
            self.assertTrue(t.equal(h,2*x))
            self.assertEqual(self.gpu.loan_boundary_bytes,256)
            self.assertEqual(len(loan.rows),1)
        self.assertTrue(t.equal(self.gpu.data,before))
        self.assertEqual(self.gpu.loan_slots,0)

    def test_deepseek_boundary_cast_and_restore(self):
        from mana_engine.adapters.deepseek._deepseek_arch import Block
        t=self.torch
        self.fill()
        before=self.gpu.data.clone()
        x=t.ones((1,2,8),dtype=t.bfloat16,device=self.device)
        residual=x.unsqueeze(2).repeat(1,1,4,1)
        post=t.full((1,2,4),0.34,device=self.device)
        comb=t.ones((1,2,4,4),device=self.device)
        expected=Block.hc_post(None,x,residual,post,comb)
        with WindowLoan(self.store,0) as loan:
            actual=Block.hc_post(None,x,residual,post,comb,loan=loan)
            self.assertEqual(actual.dtype,x.dtype)
            self.assertTrue(t.equal(expected,actual))
            self.assertEqual(len(loan.rows),1)
        self.assertTrue(t.equal(self.gpu.data,before))

    def test_free_rows_return_on_error(self):
        with self.assertRaisesRegex(ValueError,'cancel'):
            with WindowLoan(self.store,0) as loan:
                a=loan.empty(self.torch,(200,),self.device,self.torch.bfloat16)
                self.assertEqual(a.data_ptr(),self.gpu.data[0].data_ptr())
                self.assertEqual(self.gpu.cache.cache.budget,3584)
                raise ValueError('cancel')
        self.assertEqual(self.gpu.cache.cache.budget,4096)
        self.assertEqual(len(set(self.gpu.free)),8)

    def test_restore_host_mirror_and_skip_active_layer_and_pins(self):
        self.fill()
        before=self.gpu.data.clone()
        lease=self.gpu.acquire((1,0),None)
        try:
            with WindowLoan(self.store,0) as loan:
                for _ in range(2):
                    loan.empty(self.torch,(200,),self.device,self.torch.bfloat16,zero=True)
                self.assertEqual([r[0] for r in loan.rows],[2,3])
                self.assertFalse(self.torch.equal(before,self.gpu.data))
            self.assertTrue(self.torch.equal(before,self.gpu.data))
            self.assertEqual(self.gpu.loan_restored_bytes,1024)
        finally:
            lease.close()
        self.gpu.acquire((10,0),lambda row:row.zero_()).close()
        self.assertEqual(len(self.gpu.cache.entries),8)

    def test_contiguous_payload_crosses_rows_and_restores_bytes(self):
        t = self.torch
        self.fill()
        self.store.index = SimpleNamespace(groups={0:object(),1:object()})
        self.store.expert_rows = 16
        before = self.gpu.data.clone()
        with WindowLoan(self.store,0) as loan:
            wide = loan.empty(t,(325,),self.device,t.bfloat16,zero=True)
            small = loan.empty(t,(64,),self.device,t.bfloat16)
            self.assertEqual(wide.data_ptr(), self.gpu.data[1].data_ptr())
            self.assertEqual(small.data_ptr(), self.gpu.data[2].data_ptr()+256)
            self.assertEqual(self.gpu.loan_slots,2)
            small.fill_(9)
        self.assertTrue(t.equal(before,self.gpu.data))
        self.assertEqual(self.gpu.loan_slots,0)

    def test_fragmented_rows_do_not_cross_pins(self):
        self.fill()
        pins = [self.gpu.acquire((i,0),None) for i in range(0,8,2)]
        try:
            with WindowLoan(self.store,0) as loan:
                loan.empty(self.torch,(400,),self.device,self.torch.bfloat16)
                self.assertEqual(loan.rows,[])
        finally:
            for lease in pins:
                lease.close()

    def test_gather_in_borrowed_row(self):
        from mana_engine.core.prefill_loan import routed_inputs
        t = self.torch
        x = t.arange(64,device=self.device).reshape(8,8)
        rows = t.tensor([3,1,2],device=self.device)
        self.fill()
        before = self.gpu.data.clone()
        with routed_inputs(self.store,0,x,3) as gather:
            data = gather(rows)
            self.assertTrue(t.equal(data,x[rows]))
            if x.is_cuda:
                self.assertEqual(data.data_ptr(),self.gpu.data[1].data_ptr())
            self.assertTrue(t.equal(gather(rows[:1]),x[rows[:1]]))
        self.assertTrue(t.equal(before,self.gpu.data))

    def test_scratch_respects_device_and_optional_allocation(self):
        t = self.torch
        with WindowLoan(self.store, 0) as loan:
            other = 'cpu' if self.device == 'cuda' else 'cuda:0'
            self.assertIsNone(loan.empty(t, (16,), other, t.float32, fallback=False))
            self.assertIsNone(loan.empty(t, (257,), self.device, t.float32, fallback=False))
            self.assertFalse(loan.rows)
            self.assertEqual(len(self.gpu.free), 8)

    def test_elastic_override(self):
        from mana_engine.backends.shared.native_tuning import overrides
        key='MANA_ENGINE41_ELASTIC_VICTIM_MIB'
        self.assertEqual(overrides({key:'256'}),{key:'256'})
        for value in ('-1','16385','1.5',None):
            with self.assertRaises(ValueError):
                overrides({key:value})

    def test_no_mirror_or_room(self):
        self.fill()
        self.host.cache.close()
        with WindowLoan(self.store,2) as loan:
            loan.empty(self.torch,(50,),self.device,self.torch.bfloat16)
            self.assertFalse(loan.rows)
        with patch.dict('os.environ',MANA_ENGINE_PREFILL_REUSE='0'):
            with WindowLoan(self.store,2) as loan:
                self.assertEqual(loan.limit,0)


if __name__=='__main__':
    unittest.main()
