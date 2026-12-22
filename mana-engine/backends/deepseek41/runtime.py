"""Persistent native V4.1 worker; Python handles requests, never model layers."""
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import codecs
import hashlib
import json
import os
import sys
from pathlib import Path
import queue
import subprocess
import threading
import time
import uuid

from mana_engine.core.memory import available_memory
from .execution import resolve_execution
from mana_engine.layout import PROJECT_ROOT
from mana_engine.adapters.deepseek41.weights import DeepSeek41Index


def expert_transport(before, after):
    """Native primary-fill counters also include local secondary-bank restores.

    Correct the per-decode delta, since secondary counters restart each phase
    whereas primary counters persist across requests. Raw native counters stay
    available for audit; local GPU exchanges must not be reported as PCIe I/O.
    """
    planned=after.get('device_route',{}).get('pcie_read_bytes',0)-before.get('device_route',{}).get('pcie_read_bytes',0)
    restored=after.get('victim_cache',{}).get('hit_bytes',0)-before.get('victim_cache',{}).get('hit_bytes',0)
    h2d=after.get('expert_h2d_bytes',0)-before.get('expert_h2d_bytes',0)
    if min(planned,restored,h2d)<0 or restored>planned:
        raise RuntimeError('invalid decode transport counters')
    return dict(decode_expert_primary_fill_bytes=planned,decode_expert_gpu_restore_bytes=restored,
                decode_expert_h2d_bytes=h2d,decode_expert_mapped_pcie_bytes=planned-restored,
                decode_expert_transport_bytes=h2d+planned-restored,
                decode_expert_transport_scope='H2D and mapped host fills; excludes local secondary-GPU restores')


def overlay_fingerprint():
    from mana_engine.backends.shared.native_build import source_fingerprint
    return source_fingerprint('shared')


def capacity(index,ram_gib,gpu_gib,expert_execution,ram_headroom_gib=12,fixed_ram_budget=False,gpu_mode='single'):
    """Explicit cache capacities; runtime/driver overhead is separately reported."""
    import math
    for v in (ram_gib,gpu_gib,ram_headroom_gib):
        if v is not None and (not math.isfinite(v) or v<0):
            raise ValueError('cache capacities must be finite and nonnegative')
    if type(fixed_ram_budget) is not bool or (fixed_ram_budget and ram_gib is None):
        raise ValueError("fixed RAM budget requires an explicit cache capacity")
    s=index.summary()
    free=min(available_memory().values())
    headroom=int(ram_headroom_gib*2**30)
    model_limit=s['expert_ram_full_bytes']
    ceiling=model_limit if ram_gib is None else min(model_limit,int(ram_gib*2**30))
    host=ceiling if fixed_ram_budget else min(ceiling,max(0,free-headroom))
    free_gpu = None
    if gpu_gib is None and gpu_mode=='layer':
        # The native worker sizes the banks after placing layers and measuring each GPU.
        gpu=512*2**20
    elif gpu_gib is None:
        result=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0'],
            capture_output=True,text=True,timeout=10,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        free_gpu=int(result.stdout.strip())*2**20
        # Compatibility estimate for older workers. Current workers measure the
        # real context before selecting capacity; do not reject using this estimate.
        gpu=max(0,free_gpu-s['dense_encoded_bytes']-6*2**30)
        gpu=max(256*2**20,gpu//(256*2**20)*(256*2**20))
    else:
        gpu=int(gpu_gib*2**30)
    if expert_execution=='cpu':gpu=0
    elif gpu<256*2**20:
        raise MemoryError('insufficient VRAM for GPU expert cache; use --expert-execution cpu')
    # The Windows DeepSeek-4 MXFP4 graph needs more post-allocation headroom.
    # A real 4K control avoided sustained bidirectional PCIe traffic and reduced
    # prefill from 1090 s to 64 s. Keep this measured profile narrowly scoped;
    # it is not a claim that every architecture benefits from a smaller cache.
    wide_mxfp4=(os.name=='nt' and getattr(index,'meta',{}).get('general.architecture')=='deepseek4'
                and s.get('encodings_bytes',{}).get('MXFP4',0)>.75*model_limit)
    reserve=3*2**30 if wide_mxfp4 else 1536*2**20
    return dict(ram_cache_bytes=host,ram_cache_limit_bytes=ceiling,ram_headroom_bytes=headroom,
                ram_adaptive=not fixed_ram_budget,ram_budget_fixed=fixed_ram_budget,gpu_cache_bytes=gpu,gpu_cache_auto=gpu_gib is None and expert_execution=="gpu",
                gpu_initial_free_bytes=free_gpu,gpu_reserve_bytes=reserve,
                gpu_reserve_policy='windows-deepseek4-mxfp4' if wide_mxfp4 else 'standard',
                gpu_draft_reserve_bytes=0,engram_cache_bytes=64*2**20)


def validate_dspark(path,index):
    from mana_engine.adapters.minimax.gguf_weights import read_header
    from mana_engine.adapters.deepseek41.weights import FORMATS
    path=Path(path).resolve()
    meta,tensors,digest=read_header(path,{**FORMATS,39:(32,17,'MXFP4')})
    if meta.get('general.architecture')!='dflash' or not {'markov_w1.weight','markov_w2.weight'}<={t.name for t in tensors}:
        raise ValueError('expected a DSpark block drafter with Markov heads')
    if meta.get('dflash.embedding_length')!=index.config['embedding_length']:
        raise ValueError('DSpark and target embedding dimensions differ')
    layers=meta.get('dflash.target_layers',[])
    if not layers or any(type(x) is not int or not 0<=x<index.config['block_count'] for x in layers):
        raise ValueError('invalid DSpark target layers')
    for key in ('general.basename','general.version'):
        if key in index.meta and meta.get(key)!=index.meta[key]:
            raise ValueError('DSpark checkpoint does not match target '+key)
    experts=[t for t in tensors if '_exps.weight' in t.name]
    spans=[dict(name='dspark.'+t.name,file=str(path),offset=t.offset,bytes=t.nbytes,shape=t.shape,qtype=t.qtype) for t in experts]
    ram=sum(((t.offset+(e+1)*(t.nbytes//t.shape[0])+4095)//4096-(t.offset+e*(t.nbytes//t.shape[0]))//4096)*4096 for t in experts for e in range(t.shape[0]))
    return dict(path=str(path),bytes=path.stat().st_size,metadata_sha256=digest,block_size=meta['dflash.block_size'],
        expert_tensors=spans,expert_ram_full_bytes=ram,dense_bytes=sum(t.nbytes for t in tensors if '_exps.weight' not in t.name))

def validate_mtp(path,index):
    from mana_engine.adapters.minimax.gguf_weights import read_header
    from mana_engine.core.gguf_index import FORMATS
    path=Path(path).resolve();meta,tensors,digest=read_header(path,FORMATS)
    arch=index.meta['general.architecture']
    if meta.get('general.architecture')!=arch or meta.get(arch+'.nextn_predict_layers',0)<1:
        raise ValueError('MTP draft architecture or trained head is incompatible')
    for key in ('embedding_length','expert_count','expert_used_count','hyper_connection.count'):
        if meta.get(arch+'.'+key)!=index.meta.get(arch+'.'+key):raise ValueError('MTP geometry mismatch: '+key)
    if meta.get('tokenizer.ggml.tokens')!=index.meta.get('tokenizer.ggml.tokens'):
        raise ValueError('MTP draft vocabulary differs from target')
    names={t.name for t in tensors}
    if not any('.nextn.' in n for n in names) or not any('_exps.weight' in n for n in names):
        raise ValueError('MTP draft lacks prediction/expert weights')
    experts=[t for t in tensors if '_exps.weight' in t.name]
    spans=[dict(name='dspark.'+t.name,file=str(path),offset=t.offset,bytes=t.nbytes,shape=t.shape,qtype=t.qtype) for t in experts]
    ram=sum(((t.offset+(e+1)*(t.nbytes//t.shape[0])+4095)//4096-(t.offset+e*(t.nbytes//t.shape[0]))//4096)*4096 for t in experts for e in range(t.shape[0]))
    return dict(kind='mtp',path=str(path),bytes=path.stat().st_size,metadata_sha256=digest,
        nextn_layers=meta[arch+'.nextn_predict_layers'],
        expert_tensors=spans,expert_ram_full_bytes=ram,dense_bytes=sum(t.nbytes for t in tensors if '_exps.weight' not in t.name),block_size=5,
        precision='draft checkpoint encoding; target checkpoint unchanged')


def render_prompt(index,prompt,thinking=False,messages=None,raw=False,tools=None,reasoning_effort=None):
    if raw:return prompt
    if index.meta.get('tokenizer.ggml.pre')=='qwen4':
        return ''.join(seg.text for seg in _qwen4_segments(prompt,thinking,messages,tools,reasoning_effort))
    from mana_engine.serving.reasoning import compiled_template, gguf_special, template_controls
    template=compiled_template(index.meta['tokenizer.chat_template'])
    return template.render(messages=messages or [{'role':'user','content':prompt}],add_generation_prompt=True,
                           tools=tools,**gguf_special(index.meta),**template_controls(reasoning_effort,thinking))


def _qwen4_segments(prompt,thinking,messages,tools,reasoning_effort=None):
    from mana_engine.adapters.qwen.qwen4_chat import Qwen4ChatEncoder
    rows=messages if messages is not None else [{'role':'user','content':prompt}]
    effort = reasoning_effort if reasoning_effort is not None else ('high' if thinking else 'off')
    return Qwen4ChatEncoder(None).encode(rows,tools,add_generation_prompt=True,reasoning_effort=effort)


def prompt_payload(index,prompt,thinking=False,messages=None,raw=False,tools=None,reasoning_effort=None):
    if not raw and index.meta.get('tokenizer.ggml.pre')=='qwen4':
        segments=_qwen4_segments(prompt,thinking,messages,tools,reasoning_effort)
        return {'segments':[{'text':s.text,'allow_special':s.allow_special} for s in segments]}
    return {'prompt':render_prompt(index,prompt,thinking,messages,raw,tools,reasoning_effort)}

class GenerationCancelled(ValueError):
    """The persistent native worker acknowledged the end of this request."""


class DeepSeek41Model:
    index_type = DeepSeek41Index
    def __init__(self,model,context=1024,chunk=None,ram_gib=None,gpu_gib=None,expert_execution='gpu',
                 policy='retained',cpu_threads=16,io_threads=8,timeout=600,managed=True,output_dir=None,
                 ram_headroom_gib=None,pinned_ram_gib=None,profile_decode=False,expert_preload='auto',cpu_experts=None,dspark_model=None,draft_tokens=1,dspark_gpu_gib=1,
                 optimization='auto',cpu_cache_mib=None,cpu_prepare_ms=None,gpu_reserve_gib=None,
                 prefill_schedule='auto',activation_gib=None,adaptive_ram=True,mtp_model=None,draft_gpu_gib=None,
                 process_working_set_gib=None,process_commit_gib=None,fixed_ram_budget=False,storage_adaptation=None,execution_overrides=None,
                 _loaded_index=None,gpu_mode='single',reserve_context_cache=False,context_cache_scope=None):
        from mana_engine.backends.shared.native_tuning import overrides
        local_environment=dict(os.environ)
        local_environment.update(overrides(execution_overrides))
        auto_prefill=optimization=='auto'
        if gpu_mode not in ('single','layer'):raise ValueError('GPU mode must be single or layer.')
        if gpu_mode=='layer':
            if (not managed or expert_execution!='gpu' or mtp_model or dspark_model or
                    cpu_experts not in (None,0) or prefill_schedule not in ('auto','none','capacity','reuse')):
                raise ValueError('Layer splitting requires managed GPU experts, auto/none/capacity/reuse prefill and a target-only model.')
            cpu_experts, optimization = 0, 'manual'
        if storage_adaptation not in (None,"off","auto"):raise ValueError("storage_adaptation must be off or auto")
        process_quota=None
        if process_working_set_gib is not None or process_commit_gib is not None:
            import math
            if os.name != 'nt' and not sys.platform.startswith('linux'):
                raise ValueError('process quotas require Windows jobs or Linux cgroup v2')
            for value in (process_working_set_gib,process_commit_gib):
                if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                    raise ValueError('both process quotas must be finite positive GiB values')
            process_quota=(int(process_commit_gib*2**30),int(process_working_set_gib*2**30))
        if ram_headroom_gib is None:
            ram_headroom_gib=6 if process_quota and ram_gib is None else 12
        if type(fixed_ram_budget) is not bool:
            raise ValueError("fixed_ram_budget must be boolean")
        if fixed_ram_budget:
            # Explicit admission mode for reproducible bounded execution. Keep
            # process limits mandatory; allocations may fail, never silently shrink.
            if adaptive_ram or ram_gib is None or process_quota is None:
                raise ValueError("fixed RAM budget requires explicit RAM, both process quotas, and adaptive_ram=False")
            if not 0 <= ram_gib < min(process_working_set_gib,process_commit_gib):
                raise ValueError("fixed RAM cache must fit below both process quotas")
            if mtp_model or dspark_model:
                raise ValueError("fixed RAM budget does not yet support draft models")
        self.index=self.index_type(model) if _loaded_index is None else _loaded_index
        arch=self.index.meta['general.architecture']
        from mana_engine.backends.shared.native_build import model_profile
        self.native_profile=model_profile(self.index,local_environment)
        maximum_cpu=int(self.index.config.get('expert_used_count',6))
        if prefill_schedule not in ('auto','none','fixed-safe','fixed-none','fixed-joint','capacity','layer','joint','warm','reuse'):
            raise ValueError('invalid prefill schedule')
        automatic_activation = activation_gib is None
        if automatic_activation:
            activation_gib = 1
        if type(adaptive_ram) is not bool or type(activation_gib) not in (int,float) or not 0<activation_gib<=64:
            raise ValueError('invalid adaptive RAM / activation budget')
        self.prefill_schedule=prefill_schedule;self.activation_bytes=int(activation_gib*2**30)
        automatic_width=chunk is None
        if chunk is None:chunk=self._default_chunk(context,expert_execution,dspark_model,dspark_gpu_gib)
        if not (64<=context<=self.index.config['context_length'] and 1<=chunk<=8192 and 1<=cpu_threads<=256
                and 1<=io_threads<=32 and timeout>0 and policy in ('retained','lru') and expert_execution in ('cpu','gpu')):
            raise ValueError('invalid V4.1 runtime configuration')
        import math
        if pinned_ram_gib is not None and (not math.isfinite(pinned_ram_gib) or pinned_ram_gib<0):raise ValueError('invalid pinned RAM budget')
        if expert_preload not in ('auto','off'):raise ValueError('invalid expert preload policy')
        if cpu_experts is not None and (type(cpu_experts) is not int or not 0<=cpu_experts<=maximum_cpu):raise ValueError('CPU expert quota outside supported architecture range')
        if expert_execution=='cpu' and cpu_experts not in (None,0):raise ValueError('CPU expert quota only applies to GPU/hybrid execution')
        if type(draft_tokens) is not int or not 1<=draft_tokens<=5:raise ValueError('draft tokens must be in 1..5')
        if dspark_model is not None:
            dspark_model=Path(dspark_model).resolve()
            if not dspark_model.is_file():raise FileNotFoundError(dspark_model)
        if not math.isfinite(dspark_gpu_gib) or dspark_gpu_gib<0:raise ValueError('invalid DSpark GPU cache')
        if draft_gpu_gib is not None and (isinstance(draft_gpu_gib,bool) or not math.isfinite(draft_gpu_gib) or draft_gpu_gib<0):raise ValueError('invalid draft expert GPU cache')
        if draft_gpu_gib is not None and not mtp_model:raise ValueError('draft_gpu_gib requires an MTP draft')
        if mtp_model and dspark_model:raise ValueError('select MTP or DSpark, not both')
        if mtp_model and arch not in ('qwen4exp','deepseek4','mimo2','glm5-next'):raise ValueError('MTP graph is not supported for this architecture')
        self.draft_info=validate_mtp(mtp_model,self.index) if mtp_model else validate_dspark(dspark_model,self.index) if dspark_model is not None else None
        if self.draft_info and draft_tokens>self.draft_info['block_size']:raise ValueError('draft size exceeds trained block')
        if self.draft_info and chunk<draft_tokens+1:raise ValueError('prefill chunk must accommodate the verification batch')
        if expert_execution=='cpu':cpu_experts=0
        self.timeout=timeout
        checkpointable_draft = not self.draft_info or (
            mtp_model and self.draft_info['nextn_layers'] == 1)
        snapshots_supported=(arch=='qwen4exp' and self.index.meta.get('tokenizer.ggml.pre')=='qwen4'
                             and checkpointable_draft and not process_quota and gpu_mode=='single')
        expert_ram_gib=ram_gib
        if snapshots_supported and reserve_context_cache and ram_gib is not None and not fixed_ram_budget:
            from mana_engine.backends.shared.context_cache import host_reservation
            expert_ram_gib=ram_gib-host_reservation(ram_gib)/2**30
        self.plan=capacity(self.index,expert_ram_gib,gpu_gib,expert_execution,ram_headroom_gib,fixed_ram_budget,gpu_mode)
        if (automatic_activation and context>4096 and not process_quota and managed
                and expert_execution=='gpu' and not self.draft_info
                and prefill_schedule in ('auto','reuse') and auto_prefill
                and local_environment.get('MANA_ENGINE_PREFILL_REUSE','1')!='0'):
            from mana_engine.backends.shared.prefill_policy import checkpoint_limit
            self.activation_bytes=checkpoint_limit(context=context,free=min(available_memory().values()),plan=self.plan)
        self.plan['activation_budget_bytes']=self.activation_bytes
        if gpu_reserve_gib is not None:
            if type(gpu_reserve_gib) not in (int,float) or not math.isfinite(gpu_reserve_gib) or gpu_reserve_gib<0:
                raise ValueError('invalid GPU workspace reserve')
            self.plan['gpu_reserve_bytes']=int(gpu_reserve_gib*2**30)
            self.plan['gpu_reserve_policy']='explicit'
        draft_gpu_bytes=int((draft_gpu_gib or 0)*2**30) if mtp_model else int(dspark_gpu_gib*2**30) if self.draft_info else 0
        adaptive_width=False
        if (automatic_width and chunk==4096 and context>=8192 and managed
                and prefill_schedule=='auto' and auto_prefill and expert_execution=='gpu'
                and local_environment.get('MANA_ENGINE_PREFILL_REUSE','1')!='0'
                and 'MANA_ENGINE_EXPERT_FIXED_CPU_LAYERS' not in local_environment):
            from mana_engine.backends.shared.prefill_policy import graph_width, layer_free_floor
            from mana_engine.serving.qwen_workspace import free_device_bytes
            geometry=self.index.summary()
            free=(layer_free_floor() if gpu_mode=='layer' else
                  self.plan.get('gpu_initial_free_bytes') or free_device_bytes())
            # The draft's weights and context coexist with the target graph.
            # DSpark already selects a narrower base graph and stays there.
            draft_reserve=0
            if self.draft_info:
                draft_reserve=(draft_gpu_bytes+self.draft_info['dense_bytes'] if draft_gpu_bytes
                               else self.draft_info['bytes'])+512*2**20
            grown=graph_width(chunk,context=context,free=free,dense=geometry.get('dense_encoded_bytes',0),
                cache=self.plan['gpu_cache_bytes'],reserve=self.plan['gpu_reserve_bytes']+draft_reserve,
                auto_gpu=gpu_gib is None,expert_bytes=geometry.get('expert_bytes',0),
                hidden=self.index.config.get('embedding_length',0),layers=self.index.config.get('block_count',0),
                eligible=True)
            adaptive_width=grown>chunk
            base_width=chunk
            chunk=grown
        if self.draft_info and draft_gpu_bytes:
            total=self.index.summary()['expert_ram_full_bytes']+self.draft_info['expert_ram_full_bytes']
            ceiling=total if ram_gib is None else min(total,int(ram_gib*2**30))
            self.plan['ram_cache_limit_bytes']=ceiling
            self.plan['ram_cache_bytes']=min(ceiling,max(0,min(available_memory().values())-self.plan['ram_headroom_bytes']))
        if self.draft_info and gpu_gib is None:
            draft_cost=(draft_gpu_bytes+self.draft_info['dense_bytes']) if draft_gpu_bytes else self.draft_info['bytes']
            self.plan['gpu_draft_reserve_bytes']=draft_cost+512*2**20
            self.plan['gpu_cache_bytes']=max(256*2**20,self.plan['gpu_cache_bytes']-self.plan['gpu_draft_reserve_bytes'])
        # Automatic host admission is resolved inside the native process after
        # the real model/KV/graph footprint exists. Explicit capacities retain
        # their reproducible admission contract.
        self.plan['ram_cache_auto']=managed and ram_gib is None
        qwen_flags = {}
        qwen_pager = self.native_profile in ('qwen', 'qwen8')
        if qwen_pager:
            from mana_engine.backends.deepseek41.execution import qwen_arena_slack, qwen_auto_ram_ceiling, qwen_environment
            budget = self.plan['ram_cache_limit_bytes'] if self.plan['ram_cache_auto'] else self.plan['ram_cache_bytes']
            qwen_flags = qwen_environment(automatic=optimization=='auto', adaptive_ram=adaptive_ram,
                ram_bytes=budget, cpu_experts=cpu_experts, expert_execution=expert_execution, environ=local_environment)
            if self.plan['ram_cache_auto']:
                ceiling = qwen_auto_ram_ceiling(budget, qwen_flags)
                usable = max(0, min(available_memory().values()) - self.plan['ram_headroom_bytes'])
                self.plan.update(ram_cache_limit_bytes=ceiling, ram_cache_bytes=min(ceiling, usable))
        if process_quota and sys.platform.startswith('linux'):
            self.plan['process_limit_backend'] = 'cgroup-v2'
            self.plan['cgroup_memory_max_bytes'] = process_quota[1]
            self.plan['cgroup_swap_max_bytes'] = process_quota[0] - process_quota[1]
        self.plan['process_ws_limit_bytes']=process_quota[1] if process_quota else 0
        self.plan['process_commit_limit_bytes']=process_quota[0] if process_quota else 0
        self.plan['ram_runtime_reserve_bytes']=8*2**30
        self.plan['ram_initial_estimate_bytes']=self.plan['ram_cache_bytes']
        if self.plan['ram_cache_auto']:
            self.plan['ram_cache_bytes']=min(self.plan['ram_cache_bytes'],256*2**20)
        from mana_engine.backends.shared.native_build import native_build
        self.build=native_build(self.native_profile)
        self.plan['ram_adaptive']=adaptive_ram
        full_expert_bytes=self.index.summary()['expert_ram_full_bytes']+(self.draft_info['expert_ram_full_bytes'] if self.draft_info and draft_gpu_bytes else 0)
        expert_encodings=[t.qtype for t in self.index.tensors.values() if '_exps.weight' in t.name]
        policy_plan=dict(self.plan)
        if self.plan['ram_cache_auto'] and process_quota is None:
            policy_plan['ram_cache_bytes']=self.plan['ram_initial_estimate_bytes']
            if qwen_pager:
                quantum = 64 * 2**20
                gross = policy_plan['ram_cache_bytes'] // quantum * quantum
                policy_plan['ram_cache_bytes'] = gross - qwen_arena_slack(gross, qwen_flags)
        self.execution=resolve_execution(policy_plan,mode=optimization,full_expert_bytes=full_expert_bytes,
            cpu_experts=cpu_experts,prepared_supported=self.build.get('prepared_isa') in ('avx2','avx512-vnni') and self.index.summary()['encodings_bytes'].get('IQ1_S',0)>0,
            free_ram=min(available_memory().values()),environ=local_environment,cpu_cache_mib=cpu_cache_mib,prepare_ms=cpu_prepare_ms,
            short_prefix_supported=expert_encodings.count(19)*2>len(expert_encodings),max_cpu_experts=maximum_cpu,architecture=arch,
            shared_qwen_pager=(arch=='qwen4exp' and self.native_profile=='route8'))
        self.execution['environment'].update(qwen_flags)
        if optimization=='manual':
            self.execution['environment'].setdefault('MANA_ENGINE_PREFILL_REUSE',local_environment.get('MANA_ENGINE_PREFILL_REUSE','0'))
        if gpu_mode=='layer':
            if auto_prefill:
                for key in ('MANA_ENGINE_PREFILL_REUSE','MANA_ENGINE_PREFILL_PIPELINE','MANA_ENGINE_PREFILL_GPU_FILTER'):
                    self.execution['environment'][key]=local_environment.get(key,'1')
            self.execution['environment'].update(MANA_ENGINE41_GRAPH_ROUTE='0',MANA_ENGINE41_DEVICE_ROUTE='0',
                MANA_ENGINE41_ELASTIC_VICTIM_MIB='0',MANA_ENGINE41_PREFILL_HANDOFF='0',MANA_ENGINE41_PROGRESSIVE_GATHER='0')
        self.directory=Path(output_dir or project_path('runs/native-worker'))/uuid.uuid4().hex[:12]
        self.directory.mkdir(parents=True,exist_ok=False)
        manifest=self.directory/'weights.json'
        manifest_data=self.index.runtime_manifest()
        if self.draft_info and draft_gpu_bytes:manifest_data['tensors']+=self.draft_info['expert_tensors']
        manifest.write_text(json.dumps(manifest_data),encoding='utf-8')
        pinned_bytes=self.plan['ram_cache_limit_bytes'] if pinned_ram_gib is None else min(int(pinned_ram_gib*2**30),self.plan['ram_cache_limit_bytes'])
        if expert_execution=='cpu':pinned_bytes=0
        self.job=dict(architecture=self.index.meta['general.architecture'],pager_profile=self.native_profile,manifest=str(manifest.resolve()),model=str(self.index.first_shard),context=context,chunk=chunk,adaptive_width=adaptive_width,
            cpu_threads=cpu_threads,io_threads=io_threads,expert_execution=expert_execution,cpu_experts=-1 if cpu_experts is None else cpu_experts,
            policy=policy,managed=managed,gpu_mode=gpu_mode,prefill_schedule=prefill_schedule,pinned_ram_bytes=pinned_bytes,profile_decode=profile_decode,expert_preload=expert_preload,
            dspark_model=str(dspark_model) if dspark_model else '',mtp_model=str(Path(mtp_model).resolve()) if mtp_model else '',draft_tokens=draft_tokens,draft_gpu_cache_bytes=draft_gpu_bytes,dspark_gpu_cache_bytes=draft_gpu_bytes,weight_metadata_sha256=self.index.metadata_sha256,**self.plan)
        self.context_cache = None
        self.context_cache_scope = context_cache_scope
        if snapshots_supported:
            from mana_engine.backends.shared.context_cache import ContextCache
            self.context_cache = ContextCache.for_model(self, ram_gib)
            self.plan['context_snapshot_ram_limit_bytes']=self.context_cache.ram_limit
            self.plan['context_snapshot_ssd_limit_bytes']=self.context_cache.disk_limit
        try:
            self._start_native(local_environment,storage_adaptation,process_quota,gpu_mode)
        except RuntimeError as error:
            # Only retry an automatically widened graph, before the worker
            # accepts any requests. Preserve the originally selected budgets.
            reason=str(error).lower()
            if not adaptive_width or not any(text in reason for text in (
                    'context allocation failed','no expert cache fits','out of memory',
                    'insufficient vram','gpu reserve','failed to allocate',
                    'runtime/draft headroom','exceeds per-device headroom')):
                raise
            self.directory=self.directory/'narrow'
            self.directory.mkdir(exist_ok=False)
            self.job.update(chunk=base_width,adaptive_width=False)
            self.plan['width_fallback']='workspace'
            if snapshots_supported:
                self.context_cache=ContextCache.for_model(self, ram_gib)
            self._start_native(local_environment,storage_adaptation,process_quota,gpu_mode)

    def _start_native(self,local_environment,storage_adaptation,process_quota,gpu_mode):
        job=self.directory/'job.json';job.write_text(json.dumps(self.job),encoding='utf-8')
        env=local_environment.copy();env.update(self.execution['environment'])
        if storage_adaptation is not None:env['MANA_ENGINE_STORAGE_ADAPTIVE']=storage_adaptation
        (self.directory/'execution.json').write_text(json.dumps(dict(build=self.build,environment=self.execution['environment'],job=self.job),indent=2),encoding='utf8')
        if process_quota:
            if sys.platform.startswith("linux"):
                from mana_engine.core.linux_bounded_process import LinuxBoundedProcess as BoundedNativeProcess
            else:
                from mana_engine.core.bounded_process import BoundedNativeProcess
            self.process=BoundedNativeProcess([self.build['engine'],str(job.resolve())],env,PROJECT_ROOT,
                self.directory/'native.log',*process_quota)
            self.stderr=self.process.stderr
        else:
            self.stderr=(self.directory/'native.log').open('w',encoding='utf-8')
            self.process=subprocess.Popen([self.build['engine'],str(job.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=self.stderr,encoding='utf-8',errors='strict',bufsize=1,env=env,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.events=queue.Queue()
        def receive():
            try:
                for line in self.process.stdout:
                    if line.strip():self.events.put(json.loads(line))
            except Exception as exc:self.events.put(dict(event='error',message=str(exc)))
            finally:self.events.put(None)
        self.reader=threading.Thread(target=receive,daemon=True);self.reader.start()
        self.gpu_cache_plan = None
        self.ram_capacity_plan = None
        try:
            for event in self._events():
                if event['event']=='cache_plan':
                    self.gpu_cache_plan=event['gpu']
                    self.plan['gpu_cache_bytes']=event['gpu']['selected_budget_bytes']
                    if gpu_mode=='layer':
                        if not event['gpu'].get('devices'):raise RuntimeError('Worker did not confirm layer placement.')
                        self.plan['gpu_devices']=event['gpu']['devices']
                if event['event']=='ram_plan':
                    self.ram_capacity_plan=event['ram']
                    self.plan['ram_cache_bytes']=event['ram']['selected_budget_bytes']
                    print('native host admission: %.2f GiB payload, %.2f GiB budget' % (event['ram']['actual_cache_capacity_bytes']/2**30,event['ram']['selected_budget_bytes']/2**30),flush=True)
                if event['event']=='ready':self.ready=event;break
                if event['event']=='stage':print(self.index.meta.get('general.architecture','deepseek41')+': '+event['stage'],flush=True)
        except Exception:
            self.close(force=True);raise

    def _default_chunk(self,context,expert_execution,dspark_model,dspark_gpu_gib):
        # Corrected 4K forward/reverse controls cut TTFT about 20% at 4096.
        # Draft and CPU-only configurations retain their separately qualified
        # workspace sizes; an explicit chunk always takes precedence.
        target=4096 if expert_execution=="gpu" and dspark_model is None else 1024
        if expert_execution=="gpu" and dspark_model is not None and dspark_gpu_gib==0:target=512
        return min(target,context)

    def _events(self):
        deadline=time.monotonic()+self.timeout
        marker=getattr(self,'cancel_marker',None)
        expired=False
        completed=0
        while True:
            if marker and not expired and time.monotonic()>=deadline:
                expired=True
                if getattr(self,'_generating',False):
                    try:marker.touch()
                    except OSError:pass  # Keep draining; never destroy a resident engine on a clock.
            try:event=self.events.get(timeout=5 if expired else max(0,deadline-time.monotonic()))
            except queue.Empty:
                if marker:continue
                self.close(force=True)
                raise TimeoutError('V4.1 request timed out; see '+str(self.directory/'native.log'))
            if expired and getattr(self,'_generating',False) and event and event.get('event') in ('cancelled','result'):
                event={'event':'cancelled','message':'Generation time limit reached. The model is still loaded.'}
            if event is None:
                raise RuntimeError('V4.1 native worker exited; see '+str(self.directory/'native.log'))
            if event['event']=='error':raise RuntimeError(event['message']+'; log: '+str(self.directory/'native.log'))
            if marker and not expired and getattr(self,'_generating',False):
                count=event.get('completed_tokens',0) if event['event']=='progress' else 0
                if event['event']=='token' or count>completed or event['event'] in ('context_captured','context_restored'):
                    completed=max(completed,count)
                    deadline=time.monotonic()+self.timeout
            yield event

    def generate(self,prompt,tokens=16,thinking=False,raw=False,messages=None,prefix_cache=True,on_token=None,on_progress=None,verify_expert_copies=False,audit_logits=False,prefill_chunk=None,tools=None,
                 prefill_schedule=None,force_tokens=False,audit_rows=8,teacher_ids=None,input_ids=None,on_token_ids=None,reasoning_effort=None):
        if type(tokens) is not int or not 1<=tokens<=4096:raise ValueError('tokens must be in 1..4096')
        if prefill_chunk is not None and (type(prefill_chunk) is not int or not 1<=prefill_chunk<=self.job['chunk']):raise ValueError('prefill chunk exceeds allocated batch capacity')
        if type(audit_rows) is not int or not 1<=audit_rows<=4096:raise ValueError('audit_rows must be in 1..4096')
        if force_tokens and getattr(self,'draft_info',None):raise ValueError('force_tokens is not supported with speculative generation')
        if teacher_ids is not None and getattr(self,'draft_info',None):
            raise ValueError('teacher-forced generation requires speculative decoding to be disabled')
        if teacher_ids is not None and len(teacher_ids)<tokens-1:raise ValueError('teacher history is shorter than the decode request')
        vocab=len(self.index.meta['tokenizer.ggml.tokens'])
        for name,ids in (('input_ids',input_ids),('teacher_ids',teacher_ids)):
            if ids is not None and (not isinstance(ids,list) or not ids or any(type(x) is not int or not 0<=x<vocab for x in ids)):
                raise ValueError(name+' must contain valid vocabulary IDs')
        schedule=prefill_schedule or self.prefill_schedule
        if schedule not in ('auto','none','layer','joint','capacity','fixed-none','fixed-safe','fixed-joint','warm','reuse'):
            raise ValueError('invalid prefill schedule')
        if input_ids is not None and len(input_ids)+tokens>self.job['context']:raise ValueError('input plus output exceeds context')
        request=dict(tokens=tokens,prefix_cache=prefix_cache,progress=on_progress is not None or bool(getattr(self,'cancel_marker',None)),
            verify_expert_copies=bool(verify_expert_copies),audit_logits=bool(audit_logits),
            prefill_schedule=prefill_schedule or self.prefill_schedule,activation_budget_bytes=self.activation_bytes,
            force_tokens=bool(force_tokens),audit_rows=audit_rows)
        if getattr(self,'cancel_marker',None):
            request['cancel_marker']=str(self.cancel_marker)
        if input_ids is not None:request['input_ids']=input_ids
        else:request.update(prompt_payload(self.index,prompt,thinking,messages,raw,tools,reasoning_effort))
        if teacher_ids is not None:request['teacher_ids']=teacher_ids
        if prefill_chunk is not None:request['prefill_chunk']=prefill_chunk
        cache = getattr(self, 'context_cache', None)
        snapshots = bool(cache and cache.ram_limit and prefix_cache and messages and not raw
                         and input_ids is None and teacher_ids is None and schedule in ('auto','none'))
        if snapshots:
            request['context_snapshots'] = True
            cache.stats = {}
        transfer_started = 0
        self._generating=True
        try:
            self.process.stdin.write(json.dumps(request)+'\n');self.process.stdin.flush()
            decoder=codecs.getincrementaldecoder('utf-8')('replace');parts=[];output_ids=[]
            for event in self._events():
                kind = event['event']
                if kind=='cancelled':
                    if snapshots:cache.submit()
                    raise GenerationCancelled(event.get('message','Generation stopped.'))
                if kind in ('context_offer','context_lookup'):
                    transfer_started = time.perf_counter()
                    try:
                        reply = cache.offer(event['ids'],event['size']) if kind=='context_offer' else cache.lookup(event['ids'])
                    except (OSError, MemoryError) as exc:
                        cache.stats['unavailable'] = str(exc)
                        reply = {}
                    self.process.stdin.write(json.dumps(reply)+'\n')
                    self.process.stdin.flush()
                elif kind in ('context_captured','context_restored'):
                    captured = kind=='context_captured'
                    cache.transferred(captured,event['ok'])
                    cache.stats['capture_ms' if captured else 'restore_ms'] = (time.perf_counter()-transfer_started)*1000
                elif kind=='progress':
                    if on_progress:on_progress(event)
                elif event['event']=='token':
                    part=decoder.decode(bytes(event['bytes']));parts.append(part);output_ids.append(event['id'])
                    if snapshots and len(output_ids)==1:
                        cache.submit()
                    if on_token_ids:on_token_ids(list(output_ids),''.join(parts))
                    if on_token and part:on_token(part)
                elif event['event']=='result':
                    tail=decoder.decode(b'',final=True);parts.append(tail)
                    if on_token and tail:on_token(tail)
                    event.pop('event');event['text']=''.join(parts)
                    if snapshots:
                        event['context_cache'] = {**cache.status(),**cache.stats}
                    event.update(model=str(self.index.root),execution_policy=self.execution,gpu_cache_plan=self.gpu_cache_plan,plan=dict(self.plan),context=self.job['context'],chunk=self.job['chunk'],
                        cpu_experts_requested='auto' if self.job['cpu_experts']<0 else self.job['cpu_experts'],
                        draft_weights={k:v for k,v in self.draft_info.items() if k!='expert_tensors'} if self.draft_info else None,load_ms=self.ready['load_ms'],expert_preload=self.ready.get('expert_preload'),model_load_ms=self.ready.get('model_load_ms'),source_revision=self.build['source_revision'],
                        overlay_sha256=self.build['overlay_sha256'],engine_sha256=self.build['engine_sha256'],engine_profile=self.native_profile,weight_metadata_sha256=self.index.metadata_sha256,
                        native_log=str(self.directory/'native.log'),scope='native generation; use actual input and output counts and the benchmark protocol for interpretation')
                    before,after=event['after_prefill'],event['after']
                    if before and after:
                        event['decode_expert_read_bytes']=after['expert_ram']['direct_read_bytes']-before['expert_ram']['direct_read_bytes']
                        event['decode_engram_read_bytes']=after['engram_ram']['direct_read_bytes']-before['engram_ram']['direct_read_bytes']
                        event.update(expert_transport(before,after))
                        event['decode_cpu_experts']=after.get('hybrid',{}).get('cpu_experts',0)-before.get('hybrid',{}).get('cpu_experts',0)
                        event['decode_cpu_ffn_ms']=after.get('hybrid',{}).get('cpu_ffn_ms',0)-before.get('hybrid',{}).get('cpu_ffn_ms',0)
                    return event
            raise RuntimeError('incomplete V4.1 generation')
        except GenerationCancelled:
            raise
        except BaseException:
            # Once submitted, an interrupted stream cannot be reused: unread
            # token/result events otherwise belong to the next caller's request.
            self.close(force=True)
            raise
        finally:
            self._generating=False


    def inspect_prompt(self,prompt,thinking=False,raw=False,messages=None,tools=None,include_ids=False,reasoning_effort=None):
        payload=prompt_payload(self.index,prompt,thinking,messages,raw,tools,reasoning_effort)
        self.process.stdin.write(json.dumps(dict(command='inspect_prompt',include_ids=include_ids,**payload),ensure_ascii=False)+'\n');self.process.stdin.flush()
        for event in self._events():
            if event['event']=='prompt_info':return event

    def set_ram_cache_limit(self,gib):
        import math
        if not math.isfinite(gib) or gib<0:raise ValueError('expected finite nonnegative GiB')
        full=self.index.summary()['expert_ram_full_bytes']+(self.draft_info['expert_ram_full_bytes'] if self.draft_info and self.job['dspark_gpu_cache_bytes'] else 0)
        amount=min(int(gib*2**30),full)
        self.process.stdin.write(json.dumps(dict(command='ram_limit',bytes=amount))+'\n');self.process.stdin.flush()
        for event in self._events():
            if event['event']=='ram_limit':
                self.plan['ram_cache_limit_bytes']=amount
                self.plan['ram_cache_bytes']=event['stats']['expert_ram']['capacity_bytes']
                return event['stats']

    def status(self):
        self.process.stdin.write('{"command":"status"}\n');self.process.stdin.flush()
        for event in self._events():
            if event['event']=='status':
                if getattr(self,'context_cache',None):
                    event['stats']['context_cache']=self.context_cache.status()
                return event['stats']

    def clear(self):
        self.process.stdin.write('{"command":"clear"}\n');self.process.stdin.flush()
        for event in self._events():
            if event['event']=='cleared':
                if getattr(self,'context_cache',None):
                    self.context_cache.reset(delete_disk=True)
                return

    def close(self,force=False):
        if getattr(self,'context_cache',None):
            self.context_cache.close()
            self.context_cache=None
        process=getattr(self,'process',None)
        if process and process.poll() is None:
            try:
                if force:process.terminate()
                else:process.stdin.write('{"command":"close"}\n');process.stdin.flush()
                # Releasing tens of thousands of registered blocks can exceed 15 s on WDDM.
                resident=max(getattr(self,'ready',{}).get('expert_preload',{}).get('resident_bytes',0),
                    getattr(self,'plan',{}).get('ram_cache_bytes',0))
                # Demand-loaded caches can grow large even if startup preload skipped.
                process.wait(timeout=120 if resident>32*2**30 else 15)
            except (OSError,subprocess.TimeoutExpired):process.kill();process.wait(timeout=10)
        reader=getattr(self,'reader',None)
        if reader and reader is not threading.current_thread():reader.join(timeout=5)
        if process:
            for pipe in (process.stdin,process.stdout):
                if pipe and not pipe.closed:
                    try:pipe.close()
                    except OSError:pass
        stream=getattr(self,'stderr',None)
        if stream:stream.close()
        if process and hasattr(process,"query_limits"):process.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

