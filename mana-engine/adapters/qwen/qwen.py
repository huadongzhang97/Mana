"""Public Qwen API over Mana Engine's independent native GGUF executor."""
from pathlib import Path
import time
from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel

class QwenExecutor:
    def __init__(self,model,ram_cache_gib=None,gpu_cache_gib=None,context=4096,cpu_workers=16,
                 prefill=None,timeout=900,io_workers=8,mtp=False,prompt_cache=0,
                 ram_headroom_gib=12,optimization='auto',reproducible=False,
                 cpu_experts=None,prefill_schedule='auto',adaptive_ram=False,log=None,mtp_model=None,draft_tokens=1,storage_adaptation=None,activation_gib=None,**options):
        if mtp and not mtp_model:raise ValueError('MTP requires an independently prepared mtp_model GGUF')
        if mtp_model and not mtp:raise ValueError('set mtp=True when supplying mtp_model')
        if reproducible:raise ValueError('Independent Qwen reproducible placement is not yet qualified')
        if options.get('backend','mana_engine') != 'mana_engine' or options.get('engine'):
            raise ValueError('Qwen uses the project build receipt; external engine overrides are not supported')
        unknown=set(options)-{'backend','engine'}
        if unknown:raise ValueError('Unsupported Qwen options: '+', '.join(sorted(unknown)))
        if type(prompt_cache) is not int or prompt_cache not in (0,1):
            raise ValueError('Independent Qwen retains one active prefix; prompt_cache must be 0 or 1')
        self.context=context;self.prompt_cache=prompt_cache
        self.model=NativeGGUFModel(model,context=context,chunk=None if prefill in (None,'auto') else prefill,
            ram_gib=ram_cache_gib,gpu_gib=gpu_cache_gib,cpu_threads=cpu_workers,io_threads=io_workers,
            timeout=timeout,ram_headroom_gib=ram_headroom_gib,optimization=optimization,cpu_experts=cpu_experts,
            prefill_schedule=prefill_schedule or 'auto',activation_gib=activation_gib,
            adaptive_ram=adaptive_ram,mtp_model=mtp_model,draft_tokens=draft_tokens,
            output_dir=Path(log).parent if log else None,storage_adaptation=storage_adaptation)
        if self.model.index.meta['general.architecture']!='qwen4exp':
            self.model.close();raise ValueError('Qwen command requires qwen4exp weights')
        self.provenance=self.model.build;self.plan=self.model.plan
    @property
    def reasoning_efforts(self):
        from mana_engine.serving.reasoning import gguf_efforts
        return gguf_efforts(self.model.index)

    def protocol_prefix(self,messages,**options):
        from mana_engine.backends.deepseek41.runtime import render_prompt
        prompt = render_prompt(self.model.index, '', messages=messages, **options)
        return '<think>' if prompt.rstrip().endswith('<think>') else ''

    def generate(self,prompt,tokens=64,reuse_cache=None,on_token=None,tools=None,**kwargs):
        messages=prompt if isinstance(prompt,list) else None
        start=time.perf_counter()
        r=self.model.generate('' if messages else prompt,tokens,messages=messages,
            prefix_cache=bool(self.prompt_cache) if reuse_cache is None else reuse_cache,
            on_token=on_token,tools=tools,**kwargs)
        ids=r['generated_ids'];eos=self.model.index.meta.get('tokenizer.ggml.eos_token_id')
        r.update(decode_tokens_per_second=r['decode_toks_per_s'],generated_token_ids=ids,
            output_tokens=len(ids),prompt_tokens=r['input_tokens'],
            expert_read_bytes=r['decode_expert_read_bytes'],request_wall_ms=(time.perf_counter()-start)*1000,
            request_expert_read_bytes=r['after']['expert_ram']['direct_read_bytes']-r['before']['expert_ram']['direct_read_bytes'],
            output_includes_eos=r.get('output_includes_eos',bool(ids and ids[-1]==eos)),finish_reason=r.get('finish_reason','stop' if ids and ids[-1]==eos else 'length'),
            enabled_policies=(['gpu-resident-experts'] if self.plan.get('expert_placement') == 'fully-gpu-resident'
                              else ['bounded-cache','native-supply','device-routing','phase-residency']),
            mtp=r.get('mtp_enabled',False),reused_prompt_tokens=r.get('reused_prefix_tokens',0),prefix_cache=bool(self.prompt_cache),
            ram_cache_budget_bytes=self.plan['ram_cache_bytes'],gpu_cache_budget_bytes=self.plan['gpu_cache_bytes'])
        return r
    def inspect_prompt(self,prompt='',**kwargs):return self.model.inspect_prompt(prompt,**kwargs)
    def clear_prompt_cache(self):return self.model.clear()
    def close(self):return self.model.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
