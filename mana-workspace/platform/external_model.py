"""Personal outbound model connection. Secrets stay in the OS user's credential store."""
import json
from hashlib import sha256
from threading import RLock
from urllib.parse import urlsplit
from typing import Literal, Optional

from pydantic import BaseModel, Field, SecretStr

from mana.agent.advanced_config import secure_url
from mana.agent.credentials import CredentialStore
from mana.agent.http_support import open_http, read_json


class ConnectionSettings(BaseModel, extra="forbid"):
    source: Literal["local", "external"]
    url: str = Field("", max_length=2048)
    model: str = Field("", max_length=200)
    api_key: Optional[SecretStr] = None
    tools: bool = False
    image_inputs: bool = False
    context: int = Field(32768, ge=4096, le=2097152)


class Connection:
    def __init__(self, directory):
        self.store = CredentialStore(directory)
        self.spec = {"url": "mana:workspace-model-connection"}
        self.lock = RLock()
        self.value = self.store.read(self.spec) or {"source": "local"}

    def public(self):
        with self.lock:
            return {**{k:v for k,v in self.value.items() if k != "api_key"},
                    "has_key": bool(self.value.get("api_key"))}

    def save(self, body):
        with self.lock:
            if body.source == "local":
                value = dict(self.value, source="local")
            else:
                url = secure_url(body.url.strip().rstrip("/"), allow_lan_http=True)
                if urlsplit(url).query or not body.model.strip():
                    raise ValueError("Enter an API base URL without a query and a model ID.")
                if not url.endswith("/chat/completions"):
                    url += "/chat/completions"
                model = body.model.strip()
                token = body.api_key.get_secret_value() if body.api_key is not None else (
                    self.value.get("api_key","") if url == self.value.get("url") else "")
                if len(token)>16384 or any(ord(c)<32 or ord(c)>126 for c in token):
                    raise ValueError("Invalid API key.")
                ident = "mana-api-" + sha256((url+"\n"+model).encode()).hexdigest()[:24]
                value = dict(source="external", id=ident, url=url, model=model, context=body.context,
                             tools=body.tools, image_inputs=body.tools and body.image_inputs, api_key=token)
            self.store.write(self.spec,value)
            self.value = value
            return self.public()

    def forget(self):
        with self.lock:
            self.store.delete(self.spec)
            self.value = {"source":"local"}
            return self.public()

    def resolve(self, ident):
        with self.lock:
            v = self.value
            if ident and v.get("id") == ident and v["source"] == "external":
                return dict(v, provider=urlsplit(v["url"]).hostname)
        if isinstance(ident,str) and ident.startswith("mana-api-"):
            raise ValueError("The selected API connection has changed. Select the current model.")
        return None


def complete(connection, payload):
    token = connection.get("api_key")
    headers = {"Content-Type":"application/json"}
    if token: headers["Authorization"] = "Bearer " + token
    body = dict(payload, model=connection["model"])
    for attempt in range(2):
        with open_http(connection["url"], "POST", json.dumps(body).encode(), headers,
                       timeout=120, allow_lan_http=True) as response:
            if 200 <= response.status < 300:
                result = read_json(response)
                break
            if attempt == 0 and response.status == 400 and "max_tokens" in body:
                try:
                    error = read_json(response).get("error", {})
                except ValueError:
                    error = {}
                if retry_token_parameter(error):
                    body["max_completion_tokens"] = body.pop("max_tokens")
                    continue
            raise ValueError("Model API returned HTTP " + str(response.status))
    return checked_completion(connection, result)


def retry_token_parameter(error):
    return isinstance(error,dict) and error.get("param")=="max_tokens" and "max_completion_tokens" in str(error.get("message",""))


def checked_completion(connection, result):
    choices = result.get("choices")
    if not isinstance(choices,list) or not choices or not isinstance(choices[0],dict) or not isinstance(choices[0].get("message"),dict):
        raise ValueError("API endpoint returned no chat completion.")
    result.setdefault("model",connection["model"])
    usage = result.get("usage") or {}
    result["usage"] = {**usage, "prompt_tokens":usage.get("prompt_tokens") or 0,
                      "completion_tokens":usage.get("completion_tokens") or 0}
    return result


async def async_complete(connection, payload, *, personal=True, on_received=None):
    """Close the provider connection immediately when the workspace turn is stopped."""
    import httpx
    url = secure_url(connection["url"], allow_lan_http=personal)
    headers = {"Authorization":"Bearer "+connection["api_key"]} if connection.get("api_key") else {}
    body = dict(payload, model=connection["model"])
    timeout=httpx.Timeout(120 if personal else 30)
    if on_received is not None:
        # The agent supervises inactivity and cancels this coroutine. Keep bounded
        # connection/write timeouts without imposing a second model-read deadline.
        timeout.read=None
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False,
                                 trust_env=urlsplit(url).scheme=="https") as client:
        for attempt in range(2):
            async with client.stream("POST",url,json=body,headers=headers) as response:
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(data)+len(chunk)>2*1024*1024:
                        raise ValueError("HTTP response exceeds size limit")
                    data.extend(chunk)
                    if chunk and on_received:on_received(len(data))
                try:
                    result=json.loads(data)
                except (ValueError,UnicodeError):
                    result=None
                if response.is_success and isinstance(result,dict):
                    return checked_completion(connection,result)
                if personal and attempt==0 and response.status_code==400 and "max_tokens" in body and isinstance(result,dict) and retry_token_parameter(result.get("error")):
                    body["max_completion_tokens"]=body.pop("max_tokens")
                    continue
                raise ValueError("Invalid model API response (HTTP "+str(response.status_code)+")")
