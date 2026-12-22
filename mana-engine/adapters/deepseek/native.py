"""Original DeepSeek weights over the shared native product loop.

The source tokenizer is retained. A validated local import preserves MXFP4
expert codes and original dense weight values; arithmetic is the native GGML
architecture, not the optional Torch QAT reference.
"""
from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel
from .deepseek import DeepSeekTokenizer

class DeepSeekNativeModel:
 def __init__(self,root,ram_gib=None,vram_gib=None,context=1024,chunk=None,policy='retained',direct=True,reference=False,progress=None,trace=False,thinking=False,execution='optimized',pinned_ram_gib=None,gpu_policy=None,decode_schedule='compact',decode_graphs=True,cpu_threads=16,mtp_model=None,draft_tokens=1,draft_gpu_gib=1):
  if reference or execution!='optimized' or not direct or not decode_graphs:raise ValueError('native adapter requires optimized direct-I/O graph execution; use the explicit reference adapter for reference controls')
  if policy!='retained' or gpu_policy not in (None,'retained','reuse'):raise ValueError('native adapter uses the shared retained cache policy')
  if trace:raise ValueError('Python layer-route traces are not available in the native loop')
  self.context=context;self.thinking=thinking;self.tokenizer=DeepSeekTokenizer(root,thinking)
  self.native=NativeGGUFModel(root,context=context,chunk=chunk,ram_gib=ram_gib,gpu_gib=vram_gib,cpu_threads=cpu_threads,pinned_ram_gib=pinned_ram_gib,timeout=7200,mtp_model=mtp_model,draft_tokens=draft_tokens,draft_gpu_gib=draft_gpu_gib if mtp_model else None)
  self.index=self.native.index;self.capacity_plan=self.native.plan;self.job=self.native.job;self.build=self.native.build
 def generate(self,prompt,tokens=64,raw=False,on_token=None,messages=None,tools=None,reuse_prefix=True,reasoning_effort=None):
  ids,text=self.tokenizer.encode(prompt,raw,messages,tools=tools,reasoning_effort=reasoning_effort)
  result=self.native.generate(text,tokens,raw=True,input_ids=ids,on_token_ids=on_token,prefix_cache=reuse_prefix)
  output=result['generated_ids'];eos=self.tokenizer.eos
  result.update(decode_tokens_per_second=result['decode_toks_per_s'],prompt_tokens=result['input_tokens'],output_tokens=len(output),finish_reason=result.get('finish_reason','stop' if output and output[-1]==eos else 'length'),decode_stats=dict(expert_read_bytes=result['decode_expert_read_bytes']),thinking=self.thinking if reasoning_effort is None else reasoning_effort!='off',prepared_import=self.native.prepared_import,quantization='original MXFP4 expert codes; original FP8 dense values expanded to BF16',arithmetic='native GGML graph; separate from the explicit Torch QAT reference')
  return result
 def clear_prefix_cache(self):return self.native.clear()
 def close(self):return self.native.close()

def load_deepseek(root,*args,**kwargs):
 from mana_engine.backends.shared.native_import import resolve_import
 from .deepseek import DeepSeekModel
 # Explicit reference switches keep the diagnostic implementation accessible.
 reference=kwargs.get('reference',args[6] if len(args)>6 else False)
 if not reference and resolve_import(root) is not None:return DeepSeekNativeModel(root,*args,**kwargs)
 if kwargs.get('mtp_model'):raise ValueError('MTP requires a prepared independent native target and optimized execution')
 kwargs.pop('mtp_model',None);kwargs.pop('draft_tokens',None);kwargs.pop('draft_gpu_gib',None)
 args=list(args)
 if len(args)>3 and args[3] is None:args[3]=64
 if kwargs.get('chunk',64) is None:kwargs['chunk']=64
 return DeepSeekModel(root,*args,**kwargs)
