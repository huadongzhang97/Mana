"""Model discovery and conservative hints for personal outbound connections."""
import re
from urllib.parse import urlsplit, urlunsplit, urlencode

import httpx

from mana.agent.advanced_config import secure_url

PRESETS = {
    "OpenAI": ("https://api.openai.com/v1", "openai"),
    "Anthropic": ("https://api.anthropic.com/v1", "anthropic"),
    "Google Gemini": ("https://generativelanguage.googleapis.com/v1beta", "gemini"),
    "DeepSeek": ("https://api.deepseek.com/v1", "openai"),
    "OpenRouter": ("https://openrouter.ai/api/v1", "openai"),
    "Qwen (international)": ("https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "openai"),
    "Qwen (China)": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "openai"),
    "Ollama": ("http://127.0.0.1:11434/v1", "openai"),
    "LM Studio": ("http://127.0.0.1:1234/v1", "openai"),
}
LEVELS = {
    "openai": ("none","off","on","minimal","low","medium","high","xhigh","max"),
    "anthropic": ("low","medium","high","xhigh","max"),
    "gemini": ("minimal","low","medium","high"),
}


def endpoint(raw, protocol):
    url = secure_url(raw.strip().rstrip("/"), allow_lan_http=True)
    parts = urlsplit(url)
    if parts.scheme not in ("http","https") or not parts.hostname or parts.query or "\\" in url or "?" in url:
        raise ValueError("Enter an API base URL without a query.")
    if protocol == "auto":
        protocol = {"api.anthropic.com":"anthropic",
                    "generativelanguage.googleapis.com":"gemini"}.get(parts.hostname,"openai")
        if parts.path.endswith(("/openai","/chat/completions")):
            protocol = "openai"
    path = parts.path
    suffix = {"openai":"/chat/completions","anthropic":"/messages","gemini":""}[protocol]
    if suffix and path.endswith(suffix):
        path = path[:-len(suffix)]
    if not path and parts.hostname in ("api.anthropic.com","api.openai.com","generativelanguage.googleapis.com"):
        path = "/v1beta" if protocol == "gemini" else "/v1"
    base = urlunsplit((parts.scheme,parts.netloc,path,"",""))
    return {"url": base+suffix, "base_url":base, "protocol":protocol, "provider":parts.hostname}


def headers(cfg):
    protocol = cfg.get("protocol","openai")
    values = {"Content-Type":"application/json"}
    token = cfg.get("api_key")
    if protocol == "anthropic":
        values["anthropic-version"]="2023-06-01"
    if token:
        key = {"anthropic":"x-api-key","gemini":"x-goog-api-key"}.get(protocol,"Authorization")
        values[key] = ("Bearer " if key=="Authorization" else "")+token
    return values


def levels(cfg):
    if cfg["protocol"] == "openai" and cfg["provider"] == "api.deepseek.com":
        return ("off","low","high","max")
    return LEVELS[cfg["protocol"]]


def hints(cfg, model, data=None):
    """Use explicit provider metadata first. Unknown capabilities remain unset."""
    data=data or {}
    protocol,host=cfg["protocol"],cfg["provider"]
    name=model.lower()
    tools=vision=context=None
    effort=[]
    if protocol=="anthropic" and name.startswith("claude-"):
        tools=vision=True
        if re.search(r"-(?:4-[6789]|[5-9])(?:-|$)",name):
            effort=["low","medium","high","max"]
            if "-4-6" not in name:
                effort.insert(3,"xhigh")
        elif "opus-4-5" in name:
            effort=["low","medium","high"]
    elif protocol=="gemini" and re.match(r"gemini-(?:2[.-]|3[.-])",name) and not re.search("image|audio|tts|robotics",name):
        tools=vision=True
        if name.startswith("gemini-2.5"):
            effort=["low","medium","high"]
        if name.startswith("gemini-3"):
            effort=["low","high"]
            if "flash" in name:
                effort=["minimal","low","medium","high"]
            elif "3.1-pro" in name:
                effort=["low","medium","high"]
    elif host=="api.openai.com" and re.match(r"(gpt-5|gpt-4o|gpt-4\.1|o[134])",name):
        tools=vision=True
        if re.fullmatch(r"gpt-5(?:\.(?:1|2|4|5))?(?:-mini|-nano)?(?:-\d{4}-\d\d-\d\d)?",name):
            effort=["none","low","medium","high","xhigh"]
            if name.startswith("gpt-5.1"):
                effort.pop()
            elif not name.startswith("gpt-5."):
                effort=["minimal","low","medium","high"]
            context=400000 if not name.startswith(("gpt-5.4","gpt-5.5")) else None
        elif name.startswith(("o3","o4-mini")):
            effort=["low","medium","high"]
    elif host=="api.deepseek.com" and name.startswith("deepseek-v4"):
        context=1000000
        tools=True
        effort=list(levels(cfg))
    cap=data.get("capabilities") or {}
    if not isinstance(cap,dict):
        cap={}
    for key in ("max_input_tokens","inputTokenLimit","context_length","context_window","max_context_length"):
        value=data.get(key)
        if type(value) is int and value>0:
            context=value
            break
    def flag(value):
        if isinstance(value,dict):
            value=value.get("supported")
        return value if type(value) is bool else None
    params=data.get("supported_parameters")
    if isinstance(params,list):
        tools="tools" in params
    arch=data.get("architecture") or {}
    modalities=(arch.get("input_modalities") if isinstance(arch,dict) else None) or data.get("input_modalities")
    if isinstance(modalities,list):
        vision="image" in modalities
    for key in ("tools","tool_use","function_calling"):
        value=flag(cap.get(key, data.get("supports_tools")))
        if value is not None:
            tools=value
    for key in ("vision","image_input"):
        value=flag(cap.get(key, data.get("supports_vision")))
        if value is not None:
            vision=value
    declared=bool(effort) or (host=="api.openai.com" and name.startswith(("gpt-4o","gpt-4.1")))
    for obj,key in ((data,"reasoning_efforts"),(data.get("reasoning"),"supported_efforts"),
                    (data.get("mana"),"reasoning_efforts"),(data.get("mana_engine"),"reasoning_efforts")):
        if isinstance(obj,dict) and isinstance(obj.get(key),list):
            effort=obj[key]
            declared=True
    if isinstance(cap.get("effort"),dict):
        effort=[k for k,v in cap["effort"].items() if flag(v) is True]
        declared=True
    return dict(id=model,context=context,tools=tools,vision=vision,efforts_known=declared,
                efforts=[level for level in levels(cfg) if level in effort])


def discover(cfg):
    protocol=cfg["protocol"]
    base=cfg["base_url"]+"/models"
    result={}
    query={}
    with httpx.Client(timeout=15,follow_redirects=False,trust_env=base.startswith("https:")) as client:
        for _ in range(20):
            url=base+("?"+urlencode(query) if query else "")
            with client.stream("GET",url,headers=headers(cfg)) as response:
                if not response.is_success:
                    raise ValueError("Model list unavailable (HTTP %s)." % response.status_code)
                raw=bytearray()
                for chunk in response.iter_bytes():
                    if len(raw)+len(chunk)>8*1024**2:
                        raise ValueError("Model list is too large.")
                    raw.extend(chunk)
            import json
            page=json.loads(raw)
            rows=page.get("models" if protocol=="gemini" else "data") if isinstance(page,dict) else None
            if not isinstance(rows,list):
                raise ValueError("Invalid model list.")
            for row in rows:
                if not isinstance(row,dict):
                    continue
                if protocol=="gemini" and "generateContent" not in row.get("supportedGenerationMethods",["generateContent"]):
                    continue
                model=row.get("name" if protocol=="gemini" else "id")
                if not isinstance(model,str) or not model or len(model)>200:
                    continue
                if protocol=="gemini":
                    model=model.removeprefix("models/")
                result[model]=hints(cfg,model,row)
            if protocol=="gemini" and page.get("nextPageToken"):
                query={"pageToken":page["nextPageToken"]}
            elif protocol=="anthropic" and page.get("has_more") and page.get("last_id"):
                query={"after_id":page["last_id"]}
            else:
                break
    return list(result.values())
