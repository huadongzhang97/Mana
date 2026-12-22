"""Translate workspace messages and streaming events at the provider boundary."""
import json
import re
from uuid import uuid4

from .provider_catalog import headers


def _parts(content, gemini):
    if isinstance(content,str):
        return [dict(text=content)] if gemini else [dict(type="text",text=content)]
    parts=[]
    for item in content or []:
        if item.get("type")=="text":
            parts.extend(_parts(item["text"],gemini))
        elif item.get("type")=="image_url":
            match=re.fullmatch(r"data:(image/(?:jpeg|png|webp|gif));base64,([A-Za-z0-9+/=]+)",
                               item["image_url"]["url"])
            if not match:
                raise ValueError("Expected an inline image.")
            mime,data=match.groups()
            parts.append(dict(inlineData=dict(mimeType=mime,data=data)) if gemini else
                         dict(type="image",source=dict(type="base64",media_type=mime,data=data)))
        else:
            raise ValueError("Unsupported message part.")
    return parts


def _messages(messages, gemini):
    system,rows,names=[],[],{}
    key="parts" if gemini else "content"
    for m in messages:
        role=m["role"]
        text=m.get("content") or ""
        if role in ("system","developer"):
            system.append(text)
            continue
        if role=="tool":
            cid=m["tool_call_id"]
            role="user"
            if gemini:
                parts=[dict(functionResponse=dict(name=names[cid],response={"result":text}))]
            else:
                parts=[dict(type="tool_result",tool_use_id=cid,content=text)]
        elif role in ("assistant","user"):
            if role=="assistant" and gemini:
                role="model"
            parts=_parts(text,gemini) if text else []
            if not gemini and role=="assistant":
                parts=m.get("_thinking",[])+parts
            for call in m.get("tool_calls",[]):
                fn=call["function"]
                name=names[call["id"]]=fn["name"]
                args=json.loads(fn["arguments"]) if isinstance(fn["arguments"],str) else fn["arguments"]
                if gemini:
                    part=dict(functionCall=dict(name=name,args=args))
                    if call.get("signature"):
                        part["thoughtSignature"]=call["signature"]
                    parts.append(part)
                else:
                    parts.append(dict(type="tool_use",id=call["id"],name=name,input=args))
        else:
            raise ValueError("Unsupported message role.")
        if not parts:
            continue
        if rows and rows[-1]["role"]==role:
            rows[-1][key].extend(parts)
        else:
            rows.append({"role":role,key:parts})
    return "\n\n".join(system),rows


def request(cfg,payload,stream=False):
    protocol=cfg.get("protocol","openai")
    url=cfg["url"]
    model=cfg["model"]
    effort=payload.get("reasoning_effort")
    if effort and "reasoning_efforts" in cfg and effort not in cfg["reasoning_efforts"]:
        raise ValueError("Unsupported reasoning effort for this API model.")
    if protocol=="openai":
        body=dict(payload,model=model)
        if stream:
            body["stream"]=True
            if cfg.get("provider") in ("api.openai.com","api.deepseek.com"):
                body["stream_options"]={"include_usage":True}
        if cfg.get("provider")=="api.deepseek.com" and effort:
            body["thinking"]={"type":"disabled" if effort=="off" else "enabled"}
            if effort=="off":
                body.pop("reasoning_effort")
        if cfg.get("provider")=="openrouter.ai" and effort:
            body["reasoning"]={"effort":body.pop("reasoning_effort")}
        if cfg.get("provider")=="api.openai.com" and model.startswith(("gpt-5","o1","o3","o4")) and "max_tokens" in body:
            body["max_completion_tokens"]=body.pop("max_tokens")
        return url,headers(cfg),body
    gemini=protocol=="gemini"
    system,rows=_messages(payload["messages"],gemini)
    tools=[t["function"] for t in payload.get("tools") or []]
    limit=payload["max_tokens"]
    if gemini:
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+",model) or model in (".",".."):
            raise ValueError("Invalid Gemini model ID.")
        url+="/models/"+model+(":streamGenerateContent?alt=sse" if stream else ":generateContent")
        generation={"maxOutputTokens":limit}
        body=dict(contents=rows,generationConfig=generation)
        if effort and model.startswith("gemini-2.5"):
            generation["thinkingConfig"]={"thinkingBudget":{"low":1024,"medium":4096,"high":8192}[effort]}
        elif effort:
            generation["thinkingConfig"]={"thinkingLevel":effort.upper()}
        if system:
            body["systemInstruction"]={"parts":[{"text":system}]}
        if tools:
            body["tools"]=[dict(functionDeclarations=[
                dict(name=t["name"],description=t.get("description",""),parametersJsonSchema=t["parameters"])
                for t in tools])]
    else:
        body=dict(model=model,messages=rows,max_tokens=limit)
        if stream:
            body["stream"]=True
        if system:
            body["system"]=system
        if effort:
            body["output_config"]={"effort":effort}
        if tools:
            body["tools"]=[dict(name=t["name"],description=t.get("description",""),input_schema=t["parameters"])
                           for t in tools]
    return url,headers(cfg),body


class Reply:
    """Accumulate tool calls internally. Only text deltas are shown in chat."""
    def __init__(self,cfg):
        self.protocol=cfg.get("protocol","openai")
        self.model=cfg["model"]
        self.calls={}
        self.content=[]
        self.reasoning=[]
        self.thoughts=[]
        self.usage={}
        self.reason=None
        self.done=False

    def call(self,index,ident="",name="",args=""):
        call=self.calls.setdefault(index,dict(type="function",id="",function=dict(name="",arguments="")))
        call["id"]+=ident or ""
        call["function"]["name"]+=name or ""
        call["function"]["arguments"]+=args or ""
        return call

    def feed(self,event):
        if not isinstance(event,dict) or event.get("error") or event.get("type")=="error":
            raise ValueError("Model API returned an invalid response.")
        start=len(self.content)
        if self.protocol=="anthropic":
            self.anthropic(event)
        elif self.protocol=="gemini":
            self.gemini(event)
        else:
            self.openai(event)
        return "".join(self.content[start:])

    def openai(self,event):
        self.usage.update(event.get("usage") or {})
        self.model=event.get("model") or self.model
        for choice in event.get("choices") or []:
            if choice.get("index",0)!=0:
                continue
            delta=choice.get("delta") or choice.get("message") or {}
            if delta.get("content"):
                self.content.append(delta["content"])
            if delta.get("reasoning_content"):
                self.reasoning.append(delta["reasoning_content"])
            for i,item in enumerate(delta.get("tool_calls") or []):
                fn=item.get("function") or {}
                self.call(item.get("index",i),item.get("id"),fn.get("name"),fn.get("arguments"))
            self.reason=choice.get("finish_reason") or self.reason

    def anthropic(self,event):
        kind=event.get("type")
        msg=event.get("message") if kind=="message_start" else event
        usage=msg.get("usage") or {}
        if "input_tokens" in usage:
            self.usage["prompt_tokens"]=sum(usage.get(k) or 0 for k in
                  ("input_tokens","cache_read_input_tokens","cache_creation_input_tokens"))
        if "output_tokens" in usage:
            self.usage["completion_tokens"]=usage["output_tokens"]
        delta=event.get("delta") or {}
        reason=delta.get("stop_reason") or msg.get("stop_reason")
        if reason:
            self.reason={"end_turn":"stop","stop_sequence":"stop","tool_use":"tool_calls",
                         "max_tokens":"length"}.get(reason,reason)
        if kind=="message_stop":
            self.done=True
        for i,part in enumerate(msg.get("content") or []):
            self.block(i,part,False)
        if kind=="content_block_start":
            self.block(event["index"],event["content_block"],True)
        if kind=="content_block_delta":
            if delta.get("text"):
                self.content.append(delta["text"])
            if "partial_json" in delta:
                self.call(event["index"],args=delta["partial_json"])
            if delta.get("type") in ("thinking_delta","signature_delta"):
                key="thinking" if delta["type"]=="thinking_delta" else "signature"
                self.thoughts[-1][key]=self.thoughts[-1].get(key,"")+delta[key]

    def block(self,index,part,stream):
        if part["type"]=="text":
            self.content.append(part["text"])
        elif part["type"]=="tool_use":
            args=part.get("input",{})
            self.call(index,part["id"],part["name"],"" if stream and not args else json.dumps(args))
        elif part["type"] in ("thinking","redacted_thinking"):
            self.thoughts.append(dict(part))

    def gemini(self,event):
        usage=event.get("usageMetadata") or {}
        if usage:
            self.usage=dict(prompt_tokens=usage.get("promptTokenCount",0),
                            completion_tokens=usage.get("candidatesTokenCount",0)+usage.get("thoughtsTokenCount",0))
        for candidate in event.get("candidates") or []:
            if candidate.get("index",0)!=0:
                continue
            for part in candidate.get("content",{}).get("parts",[]):
                if "text" in part and not part.get("thought"):
                    self.content.append(part["text"])
                if "functionCall" in part:
                    fn=part["functionCall"]
                    call=self.call(len(self.calls),fn.get("id") or "call_"+uuid4().hex,
                                   fn["name"],json.dumps(fn.get("args",{})))
                    if part.get("thoughtSignature"):
                        call["signature"]=part["thoughtSignature"]
            reason=candidate.get("finishReason")
            if reason:
                self.reason={"STOP":"stop","MAX_TOKENS":"length"}.get(reason,reason)

    def finish(self):
        if not self.content and not self.calls:
            raise ValueError("API endpoint returned no chat completion.")
        message={"role":"assistant","content":"".join(self.content)}
        if self.reasoning:
            message["reasoning_content"]="".join(self.reasoning)
        if self.thoughts:
            message["_thinking"]=self.thoughts
        if self.calls:
            message["tool_calls"]=list(self.calls.values())
            for call in message["tool_calls"]:
                if not call["function"]["arguments"]:
                    call["function"]["arguments"]="{}"
            if self.reason=="stop":
                self.reason="tool_calls"
        return dict(model=self.model,choices=[dict(message=message,finish_reason=self.reason)],
                    usage=self.usage)
