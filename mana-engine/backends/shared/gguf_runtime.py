"""Mana Engine paging and native GGUF graphs, with no weight requantization."""
from pathlib import Path
import os
import subprocess
from mana_engine.core.gguf_index import NativeGGUFIndex
from mana_engine.backends.deepseek41.runtime import DeepSeek41Model


def _qwen_resident_experts_fit(index, options):
    """Select the tested small IQ2 GPU path only for automatic Qwen placement."""
    config = index.config
    if (index.meta.get('tokenizer.ggml.pre') != 'qwen4' or config.get('expert_used_count') != 8
            or config.get('expert_count') != 256 or config.get('embedding_length') != 2048
            or config.get('block_count', 0) - config.get('nextn_predict_layers', 0) != 40):
        return False
    defaults = dict(managed=True, optimization='auto', expert_execution='gpu', policy='retained',
                    expert_preload='auto', prefill_schedule='auto', adaptive_ram=False)
    if any(options.get(k, v) != v for k, v in defaults.items()):
        return False
    manual = ('gpu_gib','ram_gib','cpu_experts','gpu_reserve_gib','pinned_ram_gib','mtp_model','dspark_model',
              'process_working_set_gib','process_commit_gib','cpu_cache_mib','cpu_prepare_ms','execution_overrides')
    if any(options.get(k) is not None for k in manual) or options.get('fixed_ram_budget'):
        return False
    if any(k.startswith(('MANA_ENGINE_EXPERT_', 'MANA_ENGINE41_', 'MANA_ENGINE_QWEN_')) for k in os.environ):
        return False
    if options.get('context',1024) > 4096:
        return False
    types = {t.qtype for t in index.experts}
    if 16 not in types or not types.issubset({16,17,18,22}):
        return False
    size = index.summary()
    try:
        mem = subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10, check=True,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        free_bytes = int(mem.stdout.strip()) * 2**20
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    # Allow space for the KV cache, compute buffers and the runtime's reserve.
    return free_bytes >= size['dense_encoded_bytes'] + size['expert_bytes'] + 6 * 2**30

class NativeGGUFModel(DeepSeek41Model):
    index_type=NativeGGUFIndex
    def __init__(self,model,**kwargs):
        self.prepared_import=None
        if (Path(model)/'model.safetensors.index.json').is_file():
            from .native_import import resolve_import
            self.prepared_import=resolve_import(model)
            if self.prepared_import is None:raise ValueError('Prepare local weights with the model-family native import command first')
            model=self.prepared_import['output']
        index=self.index_type(model)
        architecture=index.meta['general.architecture']
        if architecture=='qwen4exp':kwargs.setdefault('adaptive_ram',False)
        if kwargs.get('dspark_model') and architecture!='deepseek41':
            raise ValueError('DSpark is specific to the deepseek41 architecture')
        direct = kwargs.get('gpu_mode','single')=='single' and architecture == 'qwen4exp' and _qwen_resident_experts_fit(index, kwargs)
        if direct:
            placement = dict(kwargs, ram_gib=0, cpu_experts=0, prefill_schedule='none',
                             execution_overrides={'MANA_ENGINE_EXPERT_FIXED_CPU_LAYERS':'0'})
            try:
                super().__init__(model, _loaded_index=index, **placement)
                if self.gpu_cache_plan['free_after_context_bytes'] < self.plan['gpu_reserve_bytes']:
                    self.close()
                    direct = False
                else:
                    self.plan['expert_placement'] = 'fully-gpu-resident'
                    self.plan['gpu_resident_expert_bytes'] = index.summary()['expert_bytes']
                    # The internal zero-byte host expert pool leaves the caller's automatic
                    # host budget available to conversation checkpoints.
                    if getattr(self,'context_cache',None):
                        from .context_cache import ContextCache
                        self.context_cache.close()
                        self.context_cache=ContextCache.for_model(self,kwargs.get('ram_gib'))
                        self.plan['context_snapshot_ram_limit_bytes']=self.context_cache.ram_limit
            except RuntimeError as err:
                message = str(err).lower()
                if not any(term in message for term in ('model load failed','context allocation failed','out of memory')):
                    raise
                direct = False
        if not direct:
            super().__init__(model,_loaded_index=index,**kwargs)
        self.capacity_plan=self.plan

    def generate(self,*args,**kwargs):
        result=super().generate(*args,**kwargs)
        from .native_tuning import delivery_regime
        before=result.get('after_prefill') or {}
        after=result.get('after') or {}
        result['delivery_regime']=delivery_regime(
            decode_seconds=result.get('decode_ms',0)/1000,
            read_bytes=result.get('decode_expert_read_bytes',0),
            io_wait_seconds=max(0,after.get('partial_route',{}).get('io_wait_ms',0)-before.get('partial_route',{}).get('io_wait_ms',0))/1000,
            cpu_work_seconds=result.get('decode_cpu_ffn_ms',0)/1000,
            intervals=max(0,result.get('generated_tokens',0)-1))
        if getattr(self,'configuration_selection',None):
            result['configuration_selection']=self.configuration_selection
        if getattr(self,'prepared_import',None):
            result['weight_import']={k:self.prepared_import[k] for k in ('source','output','metadata_sha256')}
        return result

    def _default_chunk(self,context,expert_execution,dspark_model,dspark_gpu_gib):
        # Same-worker 4K ABBA: MiniMax IQ2's 1024-token batches halve prefill
        # transfers while preserving all tested output IDs. Other families keep
        # their validated 512-token setting until separately measured.
        if self.index.meta['general.architecture']=='qwen4exp':return min(4096,context)
        if self.index.meta['general.architecture']=='deepseek41':return super()._default_chunk(context,expert_execution,dspark_model,dspark_gpu_gib)
        return min(1024 if self.index.meta['general.architecture']=='minimax-m2' else 512,context)
