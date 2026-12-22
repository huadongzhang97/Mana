"""Resolve CLI execution defaults without importing Torch or loading weights.

None means unspecified for these CLI switches. Explicit compatibility modes
keep their original pipeline; contradictory explicit switches still fail the
normal preflight rather than being silently discarded.
"""
import os


def _fill(args, name, value):
    if getattr(args, name, None) is None:
        setattr(args, name, value)


def _window(chunk, context):
    limit = min(512, context)
    if not 2 <= chunk <= 1024:
        return 0
    return max(chunk, (limit // chunk) * chunk)


def resolve_minimax(args):
    _fill(args, 'chunk', 64)
    compatible = (not args.reference and args.execution == 'optimized'
                  and not args.draft_model)
    _fill(args, 'decode_execution', 'native' if compatible else 'python')
    native = compatible and args.decode_execution == 'native'
    _fill(args, 'cpu_experts', 6 if native else 0)
    _fill(args, 'native_cpu_handoff', 'persistent' if native else 'worker')
    persistent = native and args.native_cpu_handoff == 'persistent'
    _fill(args, 'native_expert_graph', persistent)
    _fill(args, 'native_deferred_faults', persistent)
    _fill(args, 'native_fault_group', 8 if persistent and args.native_deferred_faults else 0)
    _fill(args, 'native_copy_engine', persistent)
    _fill(args, 'prefill_window', _window(args.chunk, args.context) if native else 0)
    _fill(args, 'native_gqa_broadcast', native)
    _fill(args, 'native_attention', native)
    _fill(args, 'gpu_policy', 'reuse' if native else None)
    _fill(args, 'gpu_placement', 'fixed')
    return args


def resolve_hf(args):
    family = args.command.removesuffix('-run')
    if family=='gpt-oss':
        compatible=(not args.reference_kernels and getattr(args,'attention_backend','auto')!='eager'
            and getattr(args,'expert_backend',None) in (None,'hybrid')
            and getattr(args,'expert_execution',None) in (None,'native')
            and getattr(args,'decode_execution',None) in (None,'native') and getattr(args,'cpu_experts',-1)==-1)
        _fill(args,'decode_execution','native' if compatible else 'eager')
        native=compatible and args.decode_execution=='native'
        _fill(args,'expert_backend','hybrid' if native else 'grouped')
        _fill(args,'expert_execution','native' if native else 'baseline')
        _fill(args,'cpu_execution','team' if native else 'openmp')
        _fill(args,'host_register_gib',None if native else 0)
        _fill(args,'native_cpu_handoff','persistent' if native else 'worker')
        # Local short-request A/B showed no benefit from GPT window migration.
        # Keep the controller available explicitly; default native residency is fixed.
        _fill(args,'gpu_placement','fixed')
        _fill(args,'native_token_graph',native and not getattr(args,'eagle_draft',None))
        _fill(args,'prefill_execution','native-gpu' if native else 'gpu')
        _fill(args,'prefill_batch_experts',1 if native else 4)
        _fill(args,'prefill_residency','tail' if native else 'existing')
        _fill(args,'prefill_reuse',args.prefill_execution=='native-gpu'
              and args.prefill_residency=='tail' and os.environ.get('MANA_ENGINE_PREFILL_REUSE')!='0')
        # Keep GEMMs at 128 rows even when four blocks share the expert lease.
        _fill(args,'chunk',_window(128,args.context) if args.prefill_reuse else 128)
        return args
    if family not in ('mimo', 'glm', 'minimax-fp8'):
        return args
    compatible = (not args.reference_kernels
                  and getattr(args, 'expert_backend', None) in (None, 'hybrid')
                  and getattr(args, 'expert_execution', None) in (None, 'optimized')
                  and getattr(args, 'decode_execution', None) in (None, 'native')
                  and not (family in ('mimo','minimax-fp8') and args.attention_backend == 'eager'))
    _fill(args, 'decode_execution', 'native' if compatible else 'eager')
    native = compatible and args.decode_execution == 'native'
    _fill(args, 'expert_backend', 'hybrid' if native else 'grouped')
    _fill(args, 'expert_execution', 'optimized' if native else 'baseline')
    _fill(args, 'cpu_experts', (7 if family == 'mimo' else 6) if native else -1)
    _fill(args, 'cpu_execution', 'team' if native else 'openmp')
    _fill(args, 'host_register_gib', None if native else 0)
    _fill(args, 'native_cpu_handoff', 'persistent' if native else 'worker')
    persistent = native and args.native_cpu_handoff == 'persistent'
    _fill(args, 'native_expert_graph', persistent)
    _fill(args, 'native_deferred_faults', persistent)
    _fill(args, 'native_copy_engine', persistent)
    _fill(args, 'native_fault_group', 8 if persistent and args.native_deferred_faults else 0)
    if family == 'glm':
        _fill(args, 'native_wide_graphs', native)
    _fill(args, 'compact_dense', family == 'glm' and native)
    # Original-format GEMV changes reduction order and can change generated IDs.
    # Keep it explicit until broader numerical/quality validation is available.
    _fill(args, 'compact_dense_gemv', False)
    _fill(args, 'prefill_window', _window(args.chunk, args.context) if native else 0)
    if family=='glm' and getattr(args,'glm_gpu_placement',None) is not None:
        if args.gpu_placement is not None and args.gpu_placement!=args.glm_gpu_placement:
            raise ValueError('conflicting GLM GPU placement options')
        args.gpu_placement=args.glm_gpu_placement
        args.gpu_placement_interval=args.glm_gpu_interval
        args.gpu_placement_copy_mib=args.glm_gpu_copy_mib
    _fill(args,'gpu_placement','fixed')
    if args.gpu_placement=='online' and not native:
        raise ValueError('online placement requires native optimized hybrid decode')
    if args.gpu_placement_copy_mib<0: raise ValueError('GPU copy budget must be nonnegative')
    return args
