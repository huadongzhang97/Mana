"""Greedy target verification for the external MiniMax DFlash drafter.

Only the target chooses delivered tokens. The target KV arena is append-only;
rewinding its logical length makes rejected speculative rows inaccessible.
"""
import time


def accepted_prefix(candidates, predictions, remaining, eos):
    """Return delivered tokens and accepted draft count for one verification.

    Predictions[i] is the target's next token after verification input i.
    Input zero is the already delivered anchor, followed by the candidates.
    """
    if remaining < 1 or len(predictions) != len(candidates) + 1:
        raise ValueError('invalid speculative verification lengths')
    emitted=[]
    accepted=0
    for i, token in enumerate(candidates):
        if token != predictions[i]:break
        emitted.append(token)
        accepted+=1
        if token == eos or len(emitted) == remaining:return emitted,accepted
    if len(emitted)<remaining:emitted.append(predictions[accepted])
    return emitted,accepted


def generate_tail(model,generated,limit,stats,on_token):
    """Continue after a first token, accounting all draft/verify/repair work."""
    torch=model.torch
    while len(generated)<limit and generated[-1]!=model.tokenizer.eos:
        position=model.used_context
        remaining=limit-len(generated)
        count=min(stats['draft_tokens'],remaining-1)
        started=time.perf_counter()
        # Even a full draft block's head avoids materializing the full FP32
        # vocabulary matrix. This context also covers the target verification.
        with model.kernels.verification_rows(16):
            candidates=model.draft.propose(generated[-1],position,count) if count else []
            torch.cuda.synchronize()
            stats['draft_seconds']+=time.perf_counter()-started
            started=time.perf_counter()
            model._invalidate_prefix()
            predictions=model._forward([generated[-1]]+candidates,all_logits=True).argmax(-1).tolist()
            stats['verify_seconds']+=time.perf_counter()-started
        emitted,accepted=accepted_prefix(candidates,predictions,remaining,model.tokenizer.eos)
        # An emitted correction/bonus has not been executed yet. Its preceding
        # input occupies the last committed row, so committed rows == outputs.
        model.used_context=position+len(emitted)
        observed=time.perf_counter()
        model.draft.observe(model.last_features[:len(emitted)],position)
        torch.cuda.synchronize()
        stats['observe_seconds']+=time.perf_counter()-observed
        stats['rounds']+=1
        stats['proposed_tokens']+=len(candidates)
        stats['accepted_tokens']+=accepted
        generated.extend(emitted)
        if on_token:on_token(generated,model.tokenizer.decode(generated))
