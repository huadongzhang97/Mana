"""Per-request reasoning controls, derived from the prompt renderer in use."""
from functools import lru_cache
import json

LEVELS = ("off", "on", "low", "medium", "high", "xhigh", "max")
DEEPSEEK_LEVELS = ("off", "high", "max")


def advertised_efforts(engine):
    levels = getattr(engine, "reasoning_efforts", ())
    return list(levels) if isinstance(levels, (list, tuple)) else []


def effort_options(value, supported):
    if value is None:
        return {}
    if not isinstance(value, str) or value not in supported:
        allowed = ", ".join(supported) or "model default only"
        raise ValueError(f"Unsupported reasoning_effort. Available: {allowed}")
    return {"reasoning_effort": value}


def template_controls(effort, thinking=False):
    if effort is None:
        return dict(enable_thinking=thinking, reasoning_effort="low")
    enabled = effort != "off"
    level = {"off": "low", "on": "high"}.get(effort, effort)
    return dict(enable_thinking=enabled, reasoning_effort=level,
                thinking=enabled, thinking_mode="thinking" if enabled else "chat")


@lru_cache(maxsize=24)
def compiled_template(source):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    import time
    def fail(message):
        raise ValueError(message)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals.update(raise_exception=fail, strftime_now=lambda fmt: time.strftime(fmt))
    env.filters["tojson"] = lambda value, ensure_ascii=False, **kw: json.dumps(value, ensure_ascii=ensure_ascii, **kw)
    return env.from_string(source)


def template_efforts(source, family, special):
    """Only publish settings that produce different valid generation prompts."""
    if not source or not any(k in source for k in ("thinking", "reasoning_effort")):
        return ()
    from jinja2 import TemplateError
    template = compiled_template(source)
    def probe(level, enabled):
        try:
            return template.render(messages=[dict(role="user", content="2+2?")], tools=None,
                                   add_generation_prompt=True, **special, enable_thinking=enabled,
                                   thinking=enabled, thinking_mode="thinking" if enabled else "chat",
                                   reasoning_effort=level, strftime_now=lambda fmt: "2000-01-01")
        except (ValueError, TypeError, TemplateError):
            return None
    disabled = probe("low", False)
    high = probe("high", True)
    toggle = disabled is not None and high is not None and disabled != probe("low", True) and disabled != high
    # Qwen templates may alias high to xhigh; keep the canonical spelling.
    candidates = ["low", "medium", "high"]
    if "xhigh" in source:
        candidates.insert(2, "xhigh")
    if family in ("deepseek", "deepseek41", "deepseek4") and "max" in source:
        candidates.append("max")
    outputs = {}
    for level in candidates:
        rendered = probe(level, True)
        if rendered is not None:
            outputs.setdefault(rendered, level)
    if len(outputs) < 2:
        return ("off", "on") if toggle else ()
    choices = set(outputs.values())
    if toggle:
        choices.add("off")
    return tuple(level for level in LEVELS if level in choices)


def gguf_efforts(index):
    meta = index.meta
    if meta.get("tokenizer.ggml.pre") == "qwen4":
        from mana_engine.adapters.qwen.qwen4_chat import Qwen4ChatEncoder
        return tuple(value for value in LEVELS if value in Qwen4ChatEncoder.SUPPORTED_REASONING_EFFORTS)
    return template_efforts(meta.get("tokenizer.chat_template"), meta.get("general.architecture"),
                            gguf_special(meta))


def gguf_special(meta):
    vocab = meta.get("tokenizer.ggml.tokens")
    return {"bos_token": vocab[meta.get("tokenizer.ggml.bos_token_id", 0)] if vocab else ""}
