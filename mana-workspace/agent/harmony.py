"""GPT-OSS tool messages are allowed on commentary, separate from chat display parsing."""
import json
import re
from .protocol import _unique


def tool_text(raw, definitions, allow_final=False):
    # The native prompt ends in <|start|>assistant. A direct call may begin
    # with only its recipient; restore that known prefix before parsing.
    if not raw.startswith('<|start|>'):raw='<|start|>assistant'+raw
    candidates=[]
    names={t['function']['name'] for t in definitions}
    # Only explicitly framed non-analysis messages; never interpret reasoning as an action.
    parts=raw.split('<|channel|>')
    for index,part in enumerate(parts[1:],1):
        if '<|message|>' not in part:continue
        header,body=part.split('<|message|>',1)
        channel=header.strip().split()[0]
        channel=channel.split('<|')[0]
        if channel not in ('final','commentary'):continue
        prefix=parts[index-1].rsplit('<|start|>',1)[-1]
        if prefix.startswith('assistant ') and '<|message|>' not in prefix:header=prefix+' '+header
        body=re.split(r'<\|(?:start|end|return|call|fim_suffix|endoftext)\|>',body)[0].strip()
        if not body:continue
        recipient=re.search(r'\bto=([A-Za-z_][A-Za-z_0-9.]*)',header)
        if recipient:
            name=recipient[1]
            if name.startswith('functions.'):name=name[len('functions.'):]
            if name not in names:
                # Return an invalid envelope to the normal protocol correction loop.
                candidates.append(json.dumps(dict(tool_calls=[dict(name=name,arguments={})])))
                continue
            try:arguments=json.loads(body,object_pairs_hook=_unique)
            except ValueError:
                candidates.append(body);continue
            candidates.append(json.dumps(dict(tool_calls=[dict(name=name,arguments=arguments)])))
        else:
            if allow_final and channel=='final':candidates.append(json.dumps(dict(final=body)))
            elif body.startswith('{'):candidates.append(body)
    for candidate in candidates:
        try:value=json.loads(candidate)
        except ValueError:continue
        if isinstance(value,dict) and value.get('tool_calls'):return candidate
    if len(candidates)!=1:
        return ''  # Empty/ambiguous output goes through the bounded correction loop.
    return candidates[0]
