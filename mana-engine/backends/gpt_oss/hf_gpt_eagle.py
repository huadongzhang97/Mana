"""Native greedy EAGLE-3 loop for GPT-OSS; Python owns storage and cold SSD faults.

Once prepared, target layers, CPU/GPU experts, draft steps, accept/reject and KV
commit execute inside one C++ call. This opt-in path freezes GPU placement for
one request; it does not silently replace the ordinary native decoder.
"""
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes as C
from contextlib import ExitStack
from pathlib import Path
import time

from mana_engine.backends.gpt_oss.hf_gpt_native import ResidentEpoch
from mana_engine.backends.gpt_oss.hf_gpt_eagle_graphs import EagleGraphs


class EagleConfig(C.Structure):
    _fields_ = [(n, C.c_int32) for n in ('layers','experts','hidden','intermediate','topk','vocab','context','max_rows')]+[
        ('aux_layers', C.c_int32*3), ('threads', C.c_int32), ('limit', C.c_float)]


class EagleReport(C.Structure):
    _fields_ = [(n,C.c_int32) for n in ('status','position','emitted','rounds')]+[
        (n,C.c_uint64) for n in ('accepted','proposed','cpu_rows','gpu_rows','cpu_groups','verify_ns','draft_ns','commit_ns','cpu_ns','elapsed_ns','window_graphs','window_poll_jobs','window_faults')]


EMIT = C.CFUNCTYPE(C.c_int, C.c_int64, C.c_int64, C.c_uint64, C.c_void_p)
DEMAND = C.CFUNCTYPE(C.c_int,C.c_int,C.POINTER(C.c_int64),C.c_int,
                    C.POINTER(C.c_uint64),C.POINTER(C.c_uint64),C.c_void_p)


class NativeEagle:
    def __init__(self, model, draft, depth=3):
        if type(depth) is not int or not 1 <= depth <= 7:
            raise ValueError('EAGLE depth must be 1..7')
        if model.position or model.gpu_placement != 'fixed':
            raise ValueError('Prepare native EAGLE before prefill, with fixed per-request GPU placement')
        self.model, self.store, self.draft = model, model.store, draft
        self.t, self.depth = model.torch, depth
        self.ctx = self.epoch = self.graphs = None
        self.active = False
        self.last_report = {}
        self.demand_calls = 0
        self.callback_error = None
        self._commit_ready = None
        self.fault_committed_tokens = 0
        self.stream = self.t.cuda.current_stream(model.device)
        self.capture_stream_id = self.stream.cuda_stream
        build = project_path('build/hf')
        self.cpu = C.CDLL(str(native_artifact_path('build/hf/gpt_eagle_cpu.dll')))
        self.gpu = C.CDLL(str(native_artifact_path('build/hf/gpt_eagle_kernels.dll')))
        self.lib = C.CDLL(str(native_artifact_path('build/hf/gpt_eagle.dll')))
        P,I,U = C.c_void_p,C.c_int32,C.c_uint64
        self.lib.eagle_abi.restype=I
        if self.lib.eagle_abi()!=4:raise RuntimeError('Unknown EAGLE native ABI')
        self.lib.eagle_last_error.restype=C.c_char_p
        self.lib.eagle_create.argtypes=[P,P,P,P];self.lib.eagle_create.restype=P
        self.lib.eagle_set_graph.argtypes=[P,I,I,I,U,P,I];self.lib.eagle_set_graph.restype=I
        self.lib.eagle_prepare_windows.argtypes=[P];self.lib.eagle_prepare_windows.restype=I
        self.lib.eagle_set_window_graph.argtypes=[P,I];self.lib.eagle_set_window_graph.restype=I
        self.lib.eagle_set_tables.argtypes=[P,P,P];self.lib.eagle_set_tables.restype=I
        self.lib.eagle_verify.argtypes=[P,P,I,I,P,P,P,DEMAND,P];self.lib.eagle_verify.restype=I
        self.lib.eagle_generate.argtypes=[P,P,P,I,I,I,P,I,P,P,P,I,P,P,P,EMIT,P,DEMAND,P]
        self.lib.eagle_generate.restype=I
        self.lib.eagle_cancel.argtypes=[P];self.lib.eagle_cancel.restype=I
        self.lib.eagle_destroy.argtypes=[P];self.lib.eagle_destroy.restype=I
        c=model.config
        config=EagleConfig(c['num_hidden_layers'],c['num_local_experts'],c['hidden_size'],
            c['intermediate_size'],c['num_experts_per_tok'],c['vocab_size'],model.context,depth+1,
            (C.c_int32*3)(*draft.layers),self.store.cpu_threads,float(c.get('swiglu_limit',7.)))
        functions=(U*6)(*[C.cast(getattr(lib,name),P).value for lib,name in (
            (self.cpu,'eagle_cpu_create'),(self.cpu,'eagle_cpu_run'),(self.cpu,'eagle_cpu_destroy'),
            (self.gpu,'eagle_gpu_launch'),(self.gpu,'eagle_gpu_merge'),(self.gpu,'eagle_gpu_argmax'))])
        try:
            self.ctx=self.lib.eagle_create(C.byref(config),functions,model.embedding.data_ptr(),self.stream.cuda_stream)
            if not self.ctx:self.check(-1)
            self.graphs=EagleGraphs(model,draft)
            with self.t.inference_mode():
                self.graphs.capture(self.register,range(1,depth+2))
                self.check(self.lib.eagle_prepare_windows(self.ctx))
        except BaseException:
            self.close()
            raise

    def check(self, code):
        if code:
            detail=self.lib.eagle_last_error()
            if self.callback_error is not None:
                raise RuntimeError('Native EAGLE callback failed') from self.callback_error
            raise RuntimeError('Native EAGLE: '+(detail.decode('utf-8','replace') if detail else str(code)))

    def register(self,kind,n,layer,raw,pointers):
        self.check(self.lib.eagle_set_graph(self.ctx,kind,n,layer,raw,
                   (C.c_uint64*len(pointers))(*pointers),len(pointers)))

    def release_epoch(self):
        if self.active:raise RuntimeError('Cannot release an active EAGLE request')
        if self.epoch is not None:
            self.stream.synchronize()
            self.epoch.close()
            self.epoch=None

    def prepare_epoch(self):
        from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel
        if self.active or self.ctx is None:raise RuntimeError('EAGLE executor unavailable')
        if self.t.cuda.current_stream(self.model.device).cuda_stream != self.capture_stream_id:
            raise RuntimeError('Native EAGLE must use its original CUDA stream')
        self.release_epoch()
        GptOssModel.release_native_epoch(self.model)
        self.epoch=ResidentEpoch(self.store,self.store.get_cpu_executor())
        self.check(self.lib.eagle_set_tables(self.ctx,self.epoch.cpu_table,self.epoch.gpu_table))

    def _demand(self,layer,ids,count,cpu,gpu,user):
        # Native has drained CUDA before this callback. Acquire all needed
        # CPU experts together before publishing new pointer leases.
        try:
            self.demand_calls+=1
            if self._commit_ready is not None:
                self.fault_committed_tokens+=self._commit_ready()
                # A demand can retire CPU weights for earlier layers of this
                # verification window before we know which rows were accepted.
                # Keep only their sizes, never pointers or speculative hits.
                if getattr(self, "_prior_layers", None) is not None:
                    self._prior_layers.update(self.epoch.completed_host_sizes(layer))
            self.epoch.close();self.epoch=None
            with ExitStack() as stack:
                for i in range(count):
                    lease=self.store._acquire_host((layer,int(ids[i])))
                    stack.callback(lease.close)
                self.epoch=ResidentEpoch(self.store,self.store.get_cpu_executor())
                C.memmove(cpu,self.epoch.cpu_table,C.sizeof(self.epoch.cpu_table))
                C.memmove(gpu,self.epoch.gpu_table,C.sizeof(self.epoch.gpu_table))
            return 0
        except BaseException as exc:
            self.callback_error=exc
            return 1

    def verify(self,ids,position=None):
        ids=list(ids);m,t,c=self.model,self.t,self.model.config
        if not ids or len(ids)>self.depth+1 or any(type(i) is not int or not 0<=i<c['vocab_size'] for i in ids):
            raise ValueError('Invalid EAGLE verification IDs')
        p=m.position if position is None else position
        if type(p) is not int or p<0 or p+len(ids)>m.context:raise ValueError('Invalid verify position')
        self.prepare_epoch();self.callback_error=None
        logits=t.empty((len(ids),c['vocab_size']),device=m.device,dtype=m.dtype)
        aux=t.empty((len(ids),3*c['hidden_size']),device=m.device,dtype=m.dtype)
        report=EagleReport();demand=DEMAND(self._demand)
        self.active=True
        try:
            code=self.lib.eagle_verify(self.ctx,(C.c_int64*len(ids))(*ids),len(ids),p,
                logits.data_ptr(),aux.data_ptr(),C.byref(report),demand,None)
            self.check(code)
            return logits,aux,{name:int(getattr(report,name)) for name,_ in report._fields_}
        finally:
            self.stream.synchronize();self.active=False

    def generate(self,logits,aux,max_tokens,eos=(),on_token=None,force_reject=False):
        m,t,c=self.model,self.t,self.model.config
        if type(max_tokens) is not int or max_tokens<1 or m.position+max_tokens>m.context:
            raise ValueError('Invalid EAGLE generation budget')
        eos=tuple(eos)
        if any(type(i) is not int or not 0<=i<c['vocab_size'] for i in eos):raise ValueError('Invalid EOS')
        if tuple(aux.shape)!=(1,3*c['hidden_size']):raise ValueError('Missing final target features')
        self.prepare_epoch();self.callback_error=None
        ids=(C.c_int64*max_tokens)();times=(C.c_uint64*max_tokens)()
        routes=(C.c_int64*(max_tokens*c['num_hidden_layers']*c['num_experts_per_tok']))()
        final=t.empty((1,c['vocab_size']),device=m.device,dtype=m.dtype)
        committed=t.empty((max_tokens,3*c['hidden_size']),device=m.device,dtype=m.dtype)
        report=EagleReport();demand=DEMAND(self._demand)
        def deliver(token,ordinal,ns,user):
            try:return int(bool(on_token(int(token)))) if on_token else 0
            except BaseException as exc:self.callback_error=exc;return 1
        emit=EMIT(deliver)
        recorded=0
        self._prior_layers={}
        def traces(begin,end):
            return [[[int(routes[(step*c['num_hidden_layers']+layer)*c['num_experts_per_tok']+rank])
                      for rank in range(c['num_experts_per_tok'])] for layer in range(c['num_hidden_layers'])]
                    for step in range(begin,end)]
        def commit_ready():
            nonlocal recorded
            count=max(0,int(report.emitted)-1)
            completed=count-recorded
            if completed:
                committed_trace=traces(recorded,count)
                if self._prior_layers:
                    self.epoch.record_cross_epoch(committed_trace,self._prior_layers,self.store.retain)
                    self._prior_layers.clear()
                elif not self.epoch.record_retained_batch(committed_trace):
                    self.epoch.record_successes(committed_trace,after_token=self.store.retain)
                recorded=count
            return completed
        self._commit_ready=commit_ready
        self.fault_committed_tokens=0
        self.active=True;before_faults=self.demand_calls
        try:
            initial=logits.reshape(-1,c['vocab_size'])[-1:].contiguous()
            final_aux=aux.contiguous()
            code=self.lib.eagle_generate(self.ctx,initial.data_ptr(),final_aux.data_ptr(),
                m.position,max_tokens,self.depth,(C.c_int64*len(eos))(*eos),len(eos),ids,times,routes,
                int(force_reject),final.data_ptr(),committed.data_ptr(),C.byref(report),emit,None,demand,None)
            self.check(code)
            if self.callback_error is not None:raise self.callback_error
            n=report.emitted
            self.last_report={name:int(getattr(report,name)) for name,_ in report._fields_}
            self.last_report.update(demand_callbacks=self.demand_calls-before_faults,python_model_callbacks=0)
            trace=traces(0,max(0,n-1))
            commit_ready()
            self.last_report['fault_committed_tokens']=self.fault_committed_tokens
            m.position=int(report.position)
            if trace:m.last_routes=[dict(layer=i,experts=[v]) for i,v in enumerate(trace[-1])]
            m.last_routes_position=m.position
            return dict(token_ids=list(ids)[:n],consumed_ids=list(ids)[:max(0,n-1)],logits=final,
                        committed_aux=committed[:max(0,n-1)],times_ns=list(times)[:n],
                        native_eagle_report=dict(self.last_report),retention_committed=True)
        finally:
            self.stream.synchronize();self.active=False;self._commit_ready=None;self._prior_layers=None

    def cancel(self):
        if self.ctx:self.check(self.lib.eagle_cancel(self.ctx))

    def close(self):
        if self.active:raise RuntimeError('Cannot close an active EAGLE request')
        if self.ctx:
            self.check(self.lib.eagle_destroy(self.ctx));self.ctx=None
        self.release_epoch()
        if self.graphs is not None:self.graphs.close();self.graphs=None
