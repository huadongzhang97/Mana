"""Evaluation hooks over production engines; probability hooks are explicit."""
import copy
import math
import numpy as np


from mana_engine.api import ReferenceChat


def count_input(engine, messages):
    if hasattr(engine, 'c'):
        from mana_engine.api import render_prompt
        return len(render_prompt(engine.c['args'].model, '', messages=messages)[1])
    model = engine.model
    if engine.family == 'qwen':
        return model.inspect_prompt('',messages=messages)['input_tokens']
    if engine.family in ('deepseek','minimax'):
        return len(model.tokenizer.encode('',False,messages)[0])
    if engine.family == 'reference':
        return len(model.tokenizer.encode('\n'.join(m['content'] for m in messages)).ids)
    return model.inspect_prompt('',messages=messages)['input_tokens']


def fit_messages(engine, case):
    messages = copy.deepcopy(case['messages'])
    target = case.get('target_input_tokens')
    if target is None:
        return messages, count_input(engine,messages)
    original = messages[-1]['content']
    seed = case['padding_text']
    def at(chars):
        messages[-1]['content'] = (seed*((chars+len(seed)-1)//len(seed)))[:chars]+'\n'+original
        return count_input(engine,messages)
    if at(0)>target:
        raise ValueError('un-padded prompt exceeds target_input_tokens')
    hi=256
    while at(hi)<target and hi<target*32:hi*=2
    lo,best=0,0
    while lo<=hi:
        mid=(lo+hi)//2
        if at(mid)<=target:best=mid;lo=mid+1
        else:hi=mid-1
    count=at(best)
    if count<target-8:
        raise ValueError('could not fit token target within eight tokens')
    return messages,count


def likelihood(engine, text):
    """P(raw token[1:] | predecessors), no BOS insertion or document truncation."""
    if hasattr(engine,'c'):
        from tokenizers import Tokenizer
        from pathlib import Path
        c=engine.c
        tokenizer=Tokenizer.from_file(str(Path(c['args'].model)/'tokenizer.json'))
        ids=tokenizer.encode(text,add_special_tokens=False).ids
        context=c['args'].context
        if not 2<=len(ids)<=context:
            raise ValueError('likelihood document requires 2..context tokens; split it explicitly')
        session,torch=c['session'],c['torch']
        session.reset()
        losses=[]
        try:
            with torch.inference_mode():
                for previous,target in zip(ids,ids[1:]):
                    logits=session.forward([previous])
                    row=logits.reshape(-1,logits.shape[-1])[-1].float()
                    if not bool(torch.isfinite(row).all()):raise ValueError('non-finite likelihood logits')
                    losses.append(float((torch.logsumexp(row,dim=0)-row[target]).item()))
            torch.cuda.synchronize()
        finally:
            session.reset()
    elif engine.family=='reference':
        model=engine.model
        ids=model.tokenizer.encode(text,add_special_tokens=False).ids
        if not 2<=len(ids)<=model.context:raise ValueError('likelihood document outside context')
        model.position=0
        losses=[]
        try:
            for previous,target in zip(ids,ids[1:]):
                row=np.asarray(model.forward([previous])[-1],dtype=np.float64)
                model.commit(1)
                if not np.isfinite(row).all():raise ValueError('non-finite likelihood logits')
                peak=float(row.max())
                losses.append(peak+math.log(float(np.exp(row-peak).sum()))-float(row[target]))
        finally:
            model.position=0
    else:
        raise NotImplementedError('this backend does not expose teacher-forced logits')
    total=sum(losses)
    return dict(nll_sum=total,token_count=len(losses),token_ids=ids,token_nll=losses,
                perplexity=math.exp(total/len(losses)) if total/len(losses)<709 else None,
                protocol='raw text, no added BOS; first token excluded; no truncation',
                execution='teacher-forced one-token forward, not generation throughput')


def actual_execution(engine):
    if hasattr(engine,'c'):
        c=engine.c
        return dict(backend='hf-native',resolved_cli={k:v for k,v in vars(c['args']).items()
                    if isinstance(v,(str,int,float,bool,type(None)))})
    model=engine.model
    result=dict(family=engine.family)
    for key in ('plan','job','flags','provenance','ram_budget','gpu_budget','ram_cache_gib','gpu_cache_gib'):
        if hasattr(model,key):result[key]=getattr(model,key)
    return result
