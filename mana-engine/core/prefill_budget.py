"""Additional live-window storage, separate from each microblock's workspace.

The ordinary operator allowance still owns attention, dequantization and GEMM
temporaries. This envelope owns the frames retained across those operators.
It is admission accounting, not a measured CUDA peak or a process hard cap.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class PrefillWindowBudget:
    gpu_bytes: int = 0
    host_bytes: int = 0


def window_budget(config, family, tokens, all_logits=False):
    if type(tokens) is not int or not 0 <= tokens <= 4096:
        raise ValueError('prefill window budget requires 0..4096 tokens')
    if family not in (1, 2):
        raise ValueError('large prefill windows require a supported HF adapter')
    if tokens <= 1024:
        return PrefillWindowBudget()
    c=config.get('text_config',config)
    h=int(c['hidden_size']);k=int(c['num_experts_per_tok'])
    streams=int(c['hc_mult']) if family==2 else 1
    vocab=int(c['vocab_size'])
    if min(h,k,streams,vocab) <= 0:
        raise ValueError('invalid prefill window geometry')
    # FP32-sized accounting deliberately covers the BF16 implementation too.
    # Three residual sets (input, frame, next output), normalized/accumulation
    # rows, routing metadata, and both HC post/combine maps can coexist.
    gpu=tokens*(4*h*(3*streams+4)+64*k+16*streams*(streams+1))
    if all_logits:
        # Retained FP32 microblock logits and their final concatenation coexist.
        gpu+=8*tokens*vocab
    gpu+=8*2**20  # allocation granularity and small window metadata
    host=tokens*(512*k+64)  # Python route/group/tuple metadata plus input IDs
    align=lambda value,unit:(value+unit-1)//unit*unit
    return PrefillWindowBudget(align(gpu,2*2**20),align(host,2**20))


def validate_window_budget(model, family, tokens, all_logits=False):
    if tokens <= 1024:
        return
    required=window_budget(model.config,family,tokens,all_logits)
    if (getattr(model.store,'prefill_gpu_bytes',0)<required.gpu_bytes or
            getattr(model.store,'prefill_host_bytes',0)<required.host_bytes):
        raise ValueError('large prefill window exceeds its reserved GPU/host workspace')
