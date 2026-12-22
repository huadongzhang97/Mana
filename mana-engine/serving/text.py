"""Display protocol decoding; token IDs and model computation stay unchanged."""
import re

class ToolCompletionStream:
    """Emit ordinary prose immediately and let the native parser finish tagged output."""
    def __init__(self, send):
        self.send = send
        self.length = 0
        self.held = False

    def feed(self, text):
        if self.held:
            return
        prose, tag, _ = text.partition('<')
        self.held = bool(tag)
        if not self.length:
            prose = prose.lstrip()
        if prose:
            self.send(dict(event='delta', text=prose))
            self.length += len(prose)

def harmony_text(raw,final=False):
    """Split generated GPT-OSS analysis/final channels, including partial headers."""
    parts=raw.split('<|channel|>')
    if len(parts)==1:
        # A partial protocol header must not leak to the user as ordinary text.
        value=re.sub(r'<\|[^>]*$' if final else r'<(?:\|[^>]*)?$','',raw)
        value=re.split(r'<\|(?:start|end|return|fim_suffix|endoftext)\|>',value)[0]
        return dict(content=value,reasoning_content='')
    answer=[];reasoning=[]
    for part in parts[1:]:
        if '<|message|>' not in part:continue
        channel,body=part.split('<|message|>',1)
        body=re.split(r'<\|(?:start|end|return|fim_suffix|endoftext)\|>',body)[0]
        body=re.sub(r'<\|[^>]*$' if final else r'<(?:\|[^>]*)?$','',body)
        if channel.strip()=='analysis':reasoning.append(body)
        elif channel.strip()=='final':answer.append(body)
    return dict(content=''.join(answer),reasoning_content=''.join(reasoning))

def plain_text(raw,final=False):
    text=raw
    if not final and '</think>'.startswith(text):return dict(content='',reasoning_content='')
    if text.startswith('</think>'):text=text[len('</think>'):].lstrip('\n')
    markers=('<|im_end|>','<|endoftext|>','<|eot_id|>','[e~[','<|user|>','<|observation|>','<｜end▁of▁sentence｜>')
    for marker in markers:
        if text.endswith(marker):text=text[:-len(marker)]
    if not final:
        for marker in (*markers,'</think>','<think>'):
            for n in range(len(marker)-1,0,-1):
                if text.endswith(marker[:n]):
                    return dict(content=text[:-n],reasoning_content='')
    return dict(content=text,reasoning_content='')

class HarmonyStream:
    parse=staticmethod(harmony_text)
    def __init__(self,send):
        self.send=send;self.prefix='';self.raw='';self.visible=dict(content='',reasoning_content='')
    def feed(self,delta):
        self.raw+=delta
        value=self.parse(self.raw)
        for key,kind in [('content','delta'),('reasoning_content','reasoning')]:
            if value[key].startswith(self.visible[key]):
                tail=value[key][len(self.visible[key]):]
                if tail:self.send(dict(event=kind,text=tail))
                self.visible[key]=value[key]
    def finish(self,result):
        parsed=self.parse(self.prefix+result['text'],final=True)
        for key,kind in [('content','delta'),('reasoning_content','reasoning')]:
            if parsed[key].startswith(self.visible[key]):
                tail=parsed[key][len(self.visible[key]):]
                if tail:self.send(dict(event=kind,text=tail))
        return {**result,'raw_text':result['text'],'text':parsed['content'],
                'reasoning_content':parsed['reasoning_content']}

class PlainStream(HarmonyStream):
    parse=staticmethod(plain_text)

def think_text(raw,final=False):
    if not raw.startswith('<think>'):return plain_text(raw,final)
    body=raw[len('<think>'):]
    reason,separator,answer=body.partition('</think>')
    if not separator:
        return dict(content='',reasoning_content=plain_text(reason,final)['content'])
    return dict(content=plain_text(answer,final)['content'],reasoning_content=reason)

class ThinkStream(HarmonyStream):
    parse=staticmethod(think_text)
    def __init__(self,send,prefix=''):
        super().__init__(send)
        self.prefix=prefix;self.raw=prefix
