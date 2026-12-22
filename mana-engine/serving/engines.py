"""Persistent chat adapters over the same optimized CLI execution defaults."""
import argparse
import time
from pathlib import Path
from .reasoning import DEEPSEEK_LEVELS, gguf_efforts, template_efforts

def count_prompt(engine, messages, **options):
    if hasattr(engine, 'c'):
        from mana_engine.adapters.hf.hf_cli import render_prompt
        return len(render_prompt(engine.c['args'].model, '', messages=messages, **options)[1])
    model = engine.model
    if getattr(engine,'family',None) == 'reference':
        return len(model.tokenizer.encode('\n'.join(m['content'] for m in messages)).ids)
    if hasattr(model, 'inspect_prompt'):
        return model.inspect_prompt('', messages=messages, **options)['input_tokens']
    return len(model.tokenizer.encode('', False, messages, **options)[0])

class ChatEngine:
    def __init__(self,model,family,settings,tool_family=None):
        self.model,self.family,self.settings=model,family,settings
        self.supports_prefill_progress=family in ('gguf','deepseek41')
        self.tool_family=tool_family or family
        self.capacity_plan=getattr(model,'capacity_plan',getattr(model,'plan',{}))

    @property
    def reasoning_efforts(self):
        if self.family == 'deepseek':
            return DEEPSEEK_LEVELS
        if self.family == 'qwen':
            return self.model.reasoning_efforts
        index = getattr(self.model, 'index', None)
        return gguf_efforts(index) if index is not None else ()

    def protocol_prefix(self,messages,tools=None,**options):
        rendered=''
        if self.family=='qwen':
            return self.model.protocol_prefix(messages,tools=tools,**options)
        if self.family=='deepseek':
            _,rendered=self.model.tokenizer.encode('',False,messages,tools=tools,**options)
        elif self.family=='minimax':
            _,rendered=self.model.tokenizer.encode('',False,messages,tools=tools)
        elif hasattr(getattr(self.model,'index',None),'meta'):
            from mana_engine.backends.deepseek41.runtime import render_prompt
            rendered=render_prompt(self.model.index,'',messages=messages,tools=tools,**options)
        return '<think>' if rendered.rstrip().endswith('<think>') else ''

    def generate(self,messages,tokens,emit,tools=None,on_prefill=None,**options):
        m=self.model;prefix=self.settings.get('prefix_cache',True)
        if self.family=='qwen':
            return m.generate(messages,tokens,reuse_cache=prefix,on_token=emit,tools=tools,**options)
        if self.family in ('deepseek','minimax'):
            emitted=['']
            def output(ids,text):
                if text.startswith(emitted[0]) and not text.endswith('\ufffd'):
                    emit(text[len(emitted[0]):]);emitted[0]=text
            if self.family=='deepseek':
                if hasattr(m,'native'):options['reuse_prefix']=prefix
                return m.generate('',tokens,messages=messages,on_token=output,tools=tools,**options)
            if self.settings.get("speculative"):
                result=m.generate('',tokens,messages=messages,on_token=output,reuse_prefix=False,
                                  speculative_tokens=3,tools=tools)
                result["backend"]="mana_engine-minimax-dflash"
                result["input_tokens"]=result["prompt_tokens"]
                result["output_includes_eos"]=result["finish_reason"]=="stop"
                if result["text"].startswith(emitted[0]) and result["text"]!=emitted[0]:
                    emit(result["text"][len(emitted[0]):])
                return result
            return m.generate('',tokens,messages=messages,on_token=output,reuse_prefix=prefix,tools=tools)
        info=m.inspect_prompt('',messages=messages,tools=tools,**options)
        if info['input_tokens']+tokens>m.job['context']:
            raise ValueError('输入与输出预算超过上下文容量，请缩短会话或重新加载更大上下文。')
        if on_prefill is not None:
            options['on_progress']=on_prefill
        return m.generate('',tokens,messages=messages,on_token=emit,prefix_cache=prefix,tools=tools,**options)

class HFChat:
    def __init__(self,context,settings):
        self.c,self.settings=context,settings
        self.capacity_plan=context.get('capacity_plan',{})
    @property
    def reasoning_efforts(self):
        from mana_engine.adapters.hf.hf_cli import prompt_template
        source,special=prompt_template(self.c['args'].model)
        return template_efforts(source,self.c['args'].command.removesuffix('-run'),special)

    def protocol_prefix(self,messages,tools=None,**options):
        from mana_engine.adapters.hf.hf_cli import render_prompt
        rendered=render_prompt(self.c['args'].model,'',messages=messages,tools=tools,**options)[2]
        return '<think>' if rendered.rstrip().endswith('<think>') else ''

    def generate(self,messages,tokens,emit,tools=None,**options):
        from mana_engine.adapters.hf.hf_cli import render_prompt
        c=self.c;args=c['args'];session=c['session'];store=c['store'];torch=c['torch']
        tokenizer,ids,_=render_prompt(args.model,'',messages=messages,tools=tools,**options)
        if len(ids)+tokens>args.context:raise ValueError('输入与输出预算超过上下文容量，请缩短会话或重新加载更大上下文。')
        if not self.settings.get('prefix_cache',True):session.reset()
        start=time.perf_counter();times=[];output=[];emitted=''
        before=store.stats()
        with torch.inference_mode():
            logits,reused=session.prefill(ids,c['chunk'])
            prefill=store.stats()
            def deliver(token):
                nonlocal emitted
                times.append(time.perf_counter());output.append(token)
                text=tokenizer.decode(output,skip_special_tokens=False)
                if text.startswith(emitted) and not text.endswith('\ufffd'):
                    emit(text[len(emitted):]);emitted=text
            session.generate(logits,tokens,c['eos'],deliver)
        torch.cuda.synchronize();store.uploader.flush()
        end=time.perf_counter();text=tokenizer.decode(output,skip_special_tokens=False)
        if text.startswith(emitted):emit(text[len(emitted):])
        after=store.stats()
        return dict(text=text,input_tokens=len(ids),output_tokens=len(output),generated_ids=output,
            output_includes_eos=bool(output and output[-1] in c['eos']),
            finish_reason='stop' if output and output[-1] in c['eos'] else 'length',
            ttft_ms=(times[0]-start)*1000 if times else None,
            decode_tokens_per_second=(len(output)-1)/(end-times[0]) if len(output)>1 else None,
            request_wall_ms=(end-start)*1000,reused_prefix_tokens=reused,
            decode_expert_read_bytes=after['expert_read_bytes']-prefill['expert_read_bytes'],
            prefill_expert_read_bytes=prefill['expert_read_bytes']-before['expert_read_bytes'],
            before=before,after_prefill=prefill,after=after,capacity_plan=self.capacity_plan,
            managed_budget=store.budget.snapshot(),backend='mana_engine-'+args.command.removesuffix('-run')+
            ('-eagle3' if getattr(args,'eagle_draft',None) else '-native'),
            **({'speculative':dict(c['model'].eagle.last_report)} if getattr(args,'eagle_draft',None) else {}))

class ReferenceChat:
    family = 'reference'
    def __init__(self, model, settings):
        self.model, self.settings = model, settings
    def protocol_prefix(self, messages):
        return ''
    def generate(self, messages, tokens, emit):
        result = self.model.generate('\n'.join(m['content'] for m in messages), tokens, spec=1)
        emit(result['text'])
        # This reference reports total I/O, not separated decode I/O.
        result['request_expert_read_bytes'] = result.pop('expert_read_bytes', None)
        return result


def with_engine(spec, handler, *, chat_class=ChatEngine):
    """Run handler(session) once and release the model, including on failure."""
    from mana_engine.core.runtime_spec import resolve_spec
    spec=resolve_spec(spec)
    family=spec['family'];path=spec['path'];s=spec['settings']
    run_dir=Path(spec['ownership_path']).parent if spec.get('ownership_path') else None
    context=s.get('context',8192);threads=s.get('cpu_threads',16)
    ram,gpu=s.get('ram_gib'),s.get('gpu_gib')
    if family=='reference':
        from mana_engine.reference.model import MixtralModel
        from mana_engine.core.planner import Strategies
        model=MixtralModel(path,Strategies.named('cache'),int((ram or 1)*2**30),0,maximum=16,context=context,cpu_workers=threads,io_workers=2)
        try:return handler(ReferenceChat(model,s))
        finally:model.close()
    if family in ('gpt-oss','mimo','glm','minimax') and spec['format']=='safetensors':
        from mana_engine.adapters.hf.hf_cli import add_commands,run_command
        p=argparse.ArgumentParser();add_commands(p.add_subparsers(dest='command',required=True))
        extra=['--prefix-reuse'] if s["prefix_cache"] else []
        if s['speculative'] and family=='gpt-oss':
            extra.extend(['--eagle-draft',spec['draft_path'],'--eagle-depth','3',
                          '--decode-execution','native','--gpu-placement','fixed','--attention-backend','efficient'])
        args=p.parse_args([('minimax-fp8' if family=='minimax' else family)+'-run','--model',path,'--context',str(context),'--tokens','1','--prompt','Hello',*extra,
            '--cpu-threads',str(threads)]+(['--ram-gib',str(ram)] if ram else [])+(['--gpu-gib',str(gpu)] if gpu else []))
        return run_command(args,session_handler=lambda c:handler(HFChat(c,s)))
    if family=='qwen':
        from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel
        from .qwen_workspace import load_model
        model=load_model(NativeGGUFModel,path,context=context,ram_gib=ram,gpu_gib=gpu,gpu_mode=s['gpu_mode'],cpu_threads=threads,timeout=7200,
                              mtp_model=spec.get('draft_path') if s['speculative'] else None,output_dir=run_dir,
                              reserve_context_cache=s.get('prefix_cache',True),
                              context_cache_scope=str(run_dir.parent.resolve()) if run_dir else None)
        family='gguf'
    elif family=='deepseek' and spec['format']=='safetensors':
        from mana_engine.adapters.deepseek.native import load_deepseek as DeepSeekModel
        model=DeepSeekModel(path,context=context,chunk=None,ram_gib=ram,vram_gib=gpu,
            execution='optimized',decode_graphs=True,pinned_ram_gib=None,cpu_threads=threads,
            mtp_model=spec.get('draft_path') if s.get('speculative') else None)
    elif family=='deepseek41':
        from mana_engine.backends.deepseek41.runtime import DeepSeek41Model
        model=DeepSeek41Model(path,context=context,ram_gib=ram,gpu_gib=gpu,gpu_mode=s['gpu_mode'],cpu_threads=threads,timeout=7200,
            dspark_model=spec.get('draft_path') if s.get('speculative') else None,output_dir=run_dir)
    elif family=='minimax' and spec['format']=='gguf' and s['speculative']:
        from mana_engine.adapters.minimax.minimax import MiniMaxModel
        from mana_engine.adapters.deepseek41.weights import locate_shards
        root,_=locate_shards(path)
        model=MiniMaxModel(root,ram_gib=ram,vram_gib=gpu,context=context,chunk=64,
                           draft_model=spec['draft_path'],cpu_threads=threads,decode_execution='python')
    elif spec['format']=='gguf':
        from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel
        model=NativeGGUFModel(path,context=context,ram_gib=ram,gpu_gib=gpu,gpu_mode=s['gpu_mode'],cpu_threads=threads,timeout=7200,output_dir=run_dir,
                              mtp_model=spec.get('draft_path') if s.get('speculative') else None,
                              draft_gpu_gib=1 if s['speculative'] and family in ('deepseek','glm') else None)
        family='gguf'
    else:
        raise ValueError('这个权重版本尚未完成执行适配。')
    if run_dir and family in ('gguf','deepseek41'):
        model.cancel_marker=run_dir/'generation.cancel'
    try:return handler(chat_class(model,family,s,tool_family=spec['family']))
    finally:model.close()
