from mana_engine.layout import native_artifact_path, project_path
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace


class DeviceCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (native_artifact_path('build/deepseek/device_cuda.dll')).exists():
            raise unittest.SkipTest('optional device cache kernels not built')
        from mana_engine.core.weight_runtime import load_torch
        cls.t = load_torch()
        if not cls.t.cuda.is_available(): raise unittest.SkipTest('CUDA unavailable')
        from mana_engine.adapters.deepseek.deepseek_ops import DeepSeekKernels
        cls.k = DeepSeekKernels()

    def fixture(self):
        from mana_engine.core.weights import Quantization, TensorLayout, WeightGroup
        from mana_engine.backends.deepseek.deepseek_device import DeviceExperts
        t = self.t
        t.manual_seed(974210)
        h, f, pos, tensors = 256, 128, 0, []
        for role in ('w2','w3','w1'):
            n, c = (h,f) if role == 'w2' else (f,h)
            for suffix, shape, size in [('weight',(n,c),n*c//2),('scale',(n,c//32),n*c//32)]:
                tensors.append(TensorLayout(role+'.'+suffix,'fixture',pos,size,size,shape,
                    Quantization('deepseek-mxfp4','uint8',32)))
                pos += size
        block = WeightGroup('fixture','expert',0,1,tuple(tensors),pos,pos,
                            'deepseek-v4-weighted-clipped-swiglu').block(0)
        source = t.randint(0,256,(24,pos),device='cuda',dtype=t.uint8)
        offset = 0
        for tensor in tensors:
            if tensor.role.endswith('.scale'): source[:,offset:offset+tensor.nbytes].random_(119,124)
            offset += tensor.nbytes
        host = t.empty(source.shape,dtype=t.uint8,pin_memory=True).copy_(source)
        arena = t.empty((6,pos),device='cuda',dtype=t.uint8)
        plan = DeviceExperts(t,arena,block,[0]*24,12,count=4,limit=1.5,trace_capacity=128)
        plan.sources.copy_(t.tensor([plan.alias(v.data_ptr()) for v in host],device='cuda',dtype=t.int64))
        x = t.randn(1,h,device='cuda').bfloat16()
        weights = t.rand(1,4,device='cuda')
        return block,source,host,plan,x,weights

    def test_graph_dynamic_routes_eviction_and_integer_types(self):
        t = self.t
        block,source,host,plan,x,weights = self.fixture()
        owners, ages, lookup, calls, hits, misses = [-1]*6, [0]*6, {}, 0, 0, 0
        try:
            for dtype in (t.int32,t.int64):
                routes = t.tensor([[0,3,7,11]],dtype=dtype,device='cuda')
                stream = t.cuda.Stream()
                stream.wait_stream(t.cuda.current_stream())
                with t.cuda.stream(stream): plan.run(1,x,weights,routes)
                t.cuda.current_stream().wait_stream(stream)
                t.cuda.synchronize()
                plan.reset()
                graph = t.cuda.CUDAGraph()
                with t.cuda.graph(graph,stream=stream): out = plan.run(1,x,weights,routes)
                plan.reset()
                owners, ages, lookup, calls, hits, misses = [-1]*6,[0]*6,{},0,0,0
                for step in range(32):
                    ids = [int(e) for e in t.randperm(12)[:4].tolist()]
                    routes.copy_(t.tensor([ids],dtype=dtype,device='cuda'))
                    graph.replay()
                    ordered = sorted(range(4),key=lambda rank:ids[rank])
                    keys = [12+ids[rank] for rank in ordered]
                    expected = self.k.experts(source,keys,block,x,weights[:,ordered].contiguous(),1.5)
                    self.assertTrue(t.equal(out,expected))
                    for key in keys:
                        if key in lookup: hits += 1
                        else:
                            misses += 1
                            slot = min((s for s in range(6) if owners[s] not in keys),key=lambda s:(ages[s],s))
                            if owners[slot] != -1: del lookup[owners[slot]]
                            owners[slot], lookup[key] = key, slot
                    for i,key in enumerate(keys): ages[lookup[key]] = calls*4+i+1
                    calls += 1
                    self.assertEqual(plan.owner.cpu().tolist(),owners)
                    self.assertEqual(plan.ages.cpu().tolist(),ages)
                    self.assertEqual(plan.lookup.cpu().tolist(),[lookup.get(i,-1) for i in range(24)])
                self.assertEqual(plan.counters(),dict(calls=calls,hits=hits,misses=misses))
                self.assertGreater(misses,6)
                del graph, out
        finally: plan.close()

    def test_invalid_routes_sticky_error_and_reset(self):
        block,source,host,plan,x,weights = self.fixture()
        t = self.t
        try:
            for ids,code in [([0,0,1,2],2),([0,1,2,12],1),([0,1,2,2**32+3],1),([-1,1,2,3],1)]:
                plan.reset()
                plan.run(0,x,weights,t.tensor([ids],device='cuda',dtype=t.int64))
                with self.assertRaisesRegex(RuntimeError,'request: '+str(code)): plan.counters()
                # A subsequent valid submission must not hide a prior failure.
                plan.run(0,x,weights,t.tensor([[0,1,2,3]],device='cuda'))
                with self.assertRaises(RuntimeError): plan.counters()
            plan.reset()
            plan.run(0,x,weights,t.tensor([[0,1,2,3]],device='cuda',dtype=t.int32))
            self.assertEqual(plan.counters()['misses'],4)
            with self.assertRaises(ValueError): plan.run(2,x,weights,t.tensor([[0,1,2,3]],device='cuda'))
            with self.assertRaises(ValueError): plan.run(0,x.float(),weights,t.tensor([[0,1,2,3]],device='cuda'))
            with self.assertRaises(ValueError): plan.run(0,x,weights.cpu(),t.tensor([[0,1,2,3]],device='cuda'))
        finally: plan.close()

    def test_request_boundary_invalidates_stale_host_metadata_and_commits_counts(self):
        from mana_engine.backends.deepseek.deepseek_device import DeviceFFN
        from mana_engine.backends.minimax.minimax_runtime import ExpertArena
        from mana_engine.core.budget import BudgetManager
        t = self.t
        block,source,host,plan,x,weights = self.fixture()
        stride = source.shape[1]
        budget = BudgetManager(0,6*stride,'test')
        arena = ExpertArena(t,budget,'gpu',6*stride,stride,'retained')
        retained = weakref.ref(arena.data)
        plan.arena = arena.data
        pipe = object.__new__(DeviceFFN)
        pipe.t, pipe.runtime = t, plan
        pipe.enabled = pipe.seeded = True
        pipe.model = SimpleNamespace(decode=SimpleNamespace(drain=lambda:None))
        pipe.store = SimpleNamespace(gpu=arena,budget=budget,gpu_hits=0,gpu_misses=0,host_hits=0,
            upload_bytes=0,uploader=SimpleNamespace(flush=lambda:None,direct_bytes=0))
        try:
            lease=arena.acquire((0,0),lambda dst:dst.copy_(source[0]));lease.close()
            plan.run(1,x,weights,t.tensor([[0,3,7,11]],device='cuda'))
            # Host metadata still says expert 0 is resident, but GPU now owns its slot.
            self.assertIn((0,0),arena.cache.entries)
            pipe.begin_request()
            self.assertFalse(arena.cache.entries)
            self.assertEqual(sorted(arena.free),list(range(arena.slots)))
            self.assertEqual(pipe.store.upload_bytes,4*stride)
            self.assertEqual(pipe.store.gpu_misses,4)
            self.assertEqual(plan.counters(),dict(calls=0,hits=0,misses=0))
            lease=arena.acquire((0,0),lambda dst:dst.copy_(source[0]))
            try:self.assertTrue(t.equal(lease.value['data'],source[0]))
            finally:lease.close()
            del lease
        finally:
            plan.close()
            arena.close()
        self.assertIsNone(retained())


if __name__ == '__main__': unittest.main()
