"""Personal outbound API profiles and bounded, cancellation-aware transport."""
import json
from hashlib import sha256
from threading import RLock
from typing import Literal, Optional
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, SecretStr

from mana.agent.advanced_config import secure_url
from mana.agent.credentials import CredentialStore
from .provider_catalog import discover, endpoint, hints, levels
from .provider_wire import Reply, request


class CatalogHint(BaseModel, extra="forbid"):
    """Display-only metadata from the last fetch, never a permission grant."""
    id: str = Field(max_length=200)
    context: Optional[int] = None
    tools: Optional[bool] = None
    vision: Optional[bool] = None
    efforts_known: bool = False
    efforts: list[str] = Field(default_factory=list, max_length=10)


class ConnectionSettings(BaseModel, extra="forbid"):
    source: Literal["local", "external"]
    protocol: Literal["auto","openai","anthropic","gemini"] = "auto"
    url: str = Field("", max_length=2048)
    model: str = Field("", max_length=200)
    api_key: Optional[SecretStr] = None
    tools: bool = False
    image_inputs: bool = False
    context: int = Field(32768, ge=4096, le=2097152)
    reasoning_efforts: Optional[list[str]] = Field(None, max_length=10)
    stream: bool = True
    catalog_hint: Optional[CatalogHint] = None


def _public(profile):
    return {**{k:v for k,v in profile.items() if k!="api_key"},
            "has_key":bool(profile.get("api_key"))}


class Connection:
    def __init__(self, directory):
        self.store = CredentialStore(directory)
        self.spec = {"url": "mana:workspace-model-connection"}
        self.lock = RLock()
        record=self.store.read(self.spec) or {}
        self.profiles=record.get("profiles",{})
        self.selected=record.get("id")
        self.source=record.get("source","local")
        if self.selected and "profiles" not in record:
            # Legacy connections always used Chat Completions, even behind a proxy.
            spec=endpoint(record["url"],"openai")
            self.profiles[self.selected]=dict(record,**spec,stream=True,
                reasoning_efforts=hints(spec,record["model"])["efforts"])

    def public(self):
        with self.lock:
            result=_public(self.profiles.get(self.selected,{}))
            result["source"]=self.source
            if self.profiles:
                result["profiles"]=[_public(v) for v in self.profiles.values()]
            return result

    def _commit(self, profiles, selected, source):
        if profiles:
            snapshot=dict(profiles=profiles,id=selected,source=source)
            if len(json.dumps(snapshot).encode())>950000:
                raise ValueError("Too many saved API connections.")
            self.store.write(self.spec,snapshot)
        else:
            self.store.delete(self.spec)
        self.profiles,self.selected,self.source=profiles,selected,source
        return self.public()

    def draft(self, body, require_model=True):
        spec=endpoint(body.url,body.protocol)
        model=body.model.strip()
        if spec["protocol"]=="gemini":
            model=model.removeprefix("models/")
        if require_model and not model:
            raise ValueError("Enter a model ID.")
        # A saved key is usable only at the exact same endpoint and protocol.
        with self.lock:
            token=next((v["api_key"] for v in self.profiles.values()
                        if v["url"]==spec["url"] and v["protocol"]==spec["protocol"]),"")
        if body.api_key is not None:
            token=body.api_key.get_secret_value()
        if len(token)>16384 or any(ord(c)<32 or ord(c)>126 for c in token):
            raise ValueError("Invalid API key.")
        choices=body.reasoning_efforts
        if choices is None:
            choices=hints(spec,model)["efforts"]
        if not set(choices).issubset(levels(spec)):
            raise ValueError("Invalid reasoning levels for this protocol.")
        if spec["protocol"]=="gemini" and model.startswith("gemini-2.5"):
            choices=[value for value in choices if value in ("low","medium","high")]
        identity=spec["url"]+"\n"+model
        if spec["protocol"]!="openai":
            identity=spec["protocol"]+"\n"+identity
        ident="mana-api-"+sha256(identity.encode()).hexdigest()[:24]
        return dict(spec,id=ident,model=model,context=body.context,stream=body.stream,
                    tools=body.tools,image_inputs=body.tools and body.image_inputs,
                    api_key=token,reasoning_efforts=list(dict.fromkeys(choices)))

    def save(self, body):
        with self.lock:
            if body.source=="local":
                return self._commit(self.profiles,self.selected,"local")
            entry=self.draft(body)
            if body.catalog_hint and body.catalog_hint.id==entry["model"]:
                hint=body.catalog_hint.model_dump()
                hint["efforts"]=[k for k in levels(entry) if k in hint["efforts"]]
                entry["catalog_hint"]=hint
            updated={key:dict(v,api_key=entry["api_key"]) if v["url"]==entry["url"]
                     and v["protocol"]==entry["protocol"] else v for key,v in self.profiles.items()}
            updated[entry["id"]]=entry
            return self._commit(updated,entry["id"],"external")

    def select(self, ident):
        with self.lock:
            if ident not in self.profiles:
                raise ValueError("Unknown API connection.")
            return self._commit(self.profiles,ident,"external")

    def forget(self, ident=None):
        with self.lock:
            if ident is not None and ident not in self.profiles:
                raise ValueError("Unknown API connection.")
            remaining={k:v for k,v in self.profiles.items() if ident and k!=ident}
            if self.selected in remaining:
                return self._commit(remaining,self.selected,self.source)
            return self._commit(remaining,next(iter(remaining),None),"local")

    def scheduled(self, ident):
        """Only the scheduler may address an inactive saved profile."""
        with self.lock:
            if ident not in self.profiles:
                raise ValueError("Scheduled API connection is missing. Recreate the schedule.")
            return dict(self.profiles[ident])

    def resolve(self, ident):
        with self.lock:
            if ident and ident==self.selected and self.source=="external":
                return dict(self.profiles[ident])
        if isinstance(ident,str) and ident.startswith("mana-api-"):
            raise ValueError("The selected API connection has changed. Select the current model.")
        return None

    def inspect(self, body, action):
        cfg=self.draft(body,require_model=action=="test")
        with self.lock:
            saved_key=any(v["url"]==cfg["url"] and v["protocol"]==cfg["protocol"]
                          and v["api_key"] for v in self.profiles.values())
        result=dict(protocol=cfg["protocol"],provider=cfg["provider"],levels=levels(cfg),
                    model=hints(cfg,cfg["model"]),has_key=saved_key)
        if cfg["protocol"]=="gemini" and cfg["model"].startswith("gemini-2.5"):
            result["levels"]=("low","medium","high")
        try:
            if action=="models":
                result["models"]=discover(cfg)
            if action=="test":
                reply=complete(cfg,dict(messages=[dict(role="user",content="Reply with OK.")],max_tokens=64))
                message=reply["choices"][0]["message"]
                if not (message.get("content") or message.get("reasoning_content")):
                    raise ValueError("API endpoint returned no chat completion.")
                result["ok"]=True
        except httpx.HTTPError:
            raise ValueError("Could not reach the model API.") from None
        except (KeyError,TypeError,AttributeError,json.JSONDecodeError,UnicodeError):
            raise ValueError("Invalid model API response.") from None
        return result


def _retry(status,raw,body):
    if status!=400 or "max_tokens" not in body:
        return False
    try:
        error=json.loads(raw).get("error") or {}
        if error.get("param")=="max_tokens" and "max_completion_tokens" in str(error.get("message","")):
            body["max_completion_tokens"]=body.pop("max_tokens")
            return True
    except (ValueError,AttributeError):
        pass
    return False


def checked_completion(connection, result):
    choices = result.get("choices")
    if not isinstance(choices,list) or not choices or not isinstance(choices[0],dict) or not isinstance(choices[0].get("message"),dict):
        raise ValueError("API endpoint returned no chat completion.")
    result.setdefault("model",connection["model"])
    usage = result.get("usage") or {}
    result["usage"] = {**usage, "prompt_tokens":usage.get("prompt_tokens") or 0,
                      "completion_tokens":usage.get("completion_tokens") or 0}
    return result


def _decode(cfg,raw):
    result=json.loads(raw)
    if cfg.get("protocol","openai")!="openai":
        reply=Reply(cfg)
        reply.feed(result)
        result=reply.finish()
    return checked_completion(cfg,result)


def _append(raw,chunk):
    if len(raw)+len(chunk)>2*1024**2:
        raise ValueError("HTTP response exceeds size limit")
    raw.extend(chunk)


def complete(connection,payload):
    url,auth,body=request(connection,payload)
    secure_url(url,allow_lan_http=True)
    try:
        with httpx.Client(timeout=120,follow_redirects=False,trust_env=url.startswith("https:")) as client:
            for attempt in range(2):
                with client.stream("POST",url,json=body,headers=auth) as response:
                    raw=bytearray()
                    for chunk in response.iter_bytes():
                        _append(raw,chunk)
                    if response.is_success:
                        return _decode(connection,raw)
                    if attempt or not _retry(response.status_code,raw,body):
                        raise ValueError("Model API returned HTTP "+str(response.status_code))
    except httpx.HTTPError:
        raise ValueError("Could not reach the model API.") from None


async def _events(response,on_received):
    # Incremental line framing also handles a multibyte character split across reads.
    buffer=bytearray()
    count=0
    async for chunk in response.aiter_bytes():
        count+=len(chunk)
        if count>16*1024**2:
            raise ValueError("Model stream exceeds size limit.")
        if on_received and chunk:
            on_received(count)
        buffer.extend(chunk)
        while b"\n" in buffer:
            line,_,buffer=buffer.partition(b"\n")
            if line.startswith(b"data:"):
                yield line[5:].strip()
        if len(buffer)>2*1024**2:
            raise ValueError("Model event exceeds size limit.")
    if buffer.startswith(b"data:"):
        yield buffer[5:].strip()


async def stream_completion(connection,payload,*,personal=True,on_received=None,stream=True):
    """Yield incremental visible text and one final normalized completion."""
    stream=stream and connection.get("stream",True)
    url,auth,body=request(connection,payload,stream)
    secure_url(url,allow_lan_http=personal)
    timeout=httpx.Timeout(120 if personal else 30)
    if on_received is not None:
        timeout.read=None
    async with httpx.AsyncClient(timeout=timeout,follow_redirects=False,
                                 trust_env=urlsplit(url).scheme=="https") as client:
        for attempt in range(2):
            async with client.stream("POST",url,json=body,headers=auth) as response:
                if response.is_success and "text/event-stream" in response.headers.get("content-type","").lower():
                    reply=Reply(connection)
                    async for line in _events(response,on_received):
                        if not line:
                            continue
                        if line==b"[DONE]":
                            reply.done=True
                            break
                        text=reply.feed(json.loads(line))
                        if text:
                            yield {"delta":text}
                        if reply.done:
                            break
                    if not reply.done and not reply.reason:
                        raise ValueError("The reply ended before completion.")
                    result=reply.finish()
                else:
                    data=bytearray()
                    async for chunk in response.aiter_bytes():
                        _append(data,chunk)
                        if chunk and on_received:
                            on_received(len(data))
                    if not response.is_success:
                        if personal and not attempt and _retry(response.status_code,data,body):
                            continue
                        raise ValueError("Model API returned HTTP "+str(response.status_code))
                    result=_decode(connection,data)
                yield {"result":checked_completion(connection,result)}
                return


async def async_complete(connection,payload,*,personal=True,on_received=None):
    async for packet in stream_completion(connection,payload,personal=personal,on_received=on_received,
                                           stream=connection.get("stream",False)):
        if "result" in packet:
            return packet["result"]
