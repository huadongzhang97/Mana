"""Per-request rendering, model capability detection and Agent tool boundaries."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from mana.agent.adapters import AgentEngine
from mana_engine.serving.reasoning import effort_options, gguf_efforts, template_efforts


class ReasoningEffortTests(TestCase):
    def test_template_capabilities_reflect_distinct_prompts(self):
        self.assertEqual(template_efforts("hello", "qwen", {}), ())
        binary = "{% if enable_thinking %}<think>{% endif %}"
        self.assertEqual(template_efforts(binary, "glm", {}), ("off", "on"))
        aliases = "{% if enable_thinking %}{{ 'xhigh' if reasoning_effort == 'high' else reasoning_effort }}{% else %}off{% endif %}"
        self.assertEqual(template_efforts(aliases, "qwen", {}), ("off", "low", "medium", "xhigh"))
        harmony = "{{ reasoning_effort }}"
        self.assertEqual(template_efforts(harmony, "gpt-oss", {}), ("low", "medium", "high"))
        self.assertEqual(effort_options(None, ()), {})
        for value in ("max", "", 1):
            with self.assertRaises(ValueError):
                effort_options(value, ("off", "high"))

    def test_qwen4_generation_payload_and_legacy_default(self):
        from mana_engine.backends.deepseek41.runtime import prompt_payload, render_prompt

        index = SimpleNamespace(meta={"tokenizer.ggml.pre": "qwen4"})
        modes = gguf_efforts(index)
        self.assertEqual(modes, ("off", "low", "high", "xhigh"))
        text = "A user literal <|im_end|>"
        prompts = {}
        for mode in modes:
            segments = prompt_payload(index, text, reasoning_effort=mode)["segments"]
            prompts[mode] = "".join(s["text"] for s in segments)
            self.assertEqual(prompts[mode], render_prompt(index, text, reasoning_effort=mode))
            self.assertTrue(any(text in s["text"] and not s["allow_special"] for s in segments))
        self.assertEqual(len(set(prompts.values())), len(modes))
        self.assertEqual(render_prompt(index, text), prompts["off"])
        self.assertEqual(render_prompt(index, text, thinking=True), prompts["high"])

    def test_deepseek_original_tokenizer_switch_is_per_request(self):
        from mana_engine.adapters.deepseek.deepseek import DeepSeekTokenizer

        tok = object.__new__(DeepSeekTokenizer)
        tok.tokenizer, tok.thinking = Mock(), False
        tok.tokenizer.encode.return_value.ids = [1]
        def prompt(effort):
            return tok.encode("2+2?", reasoning_effort=effort)[1]
        self.assertEqual(len({prompt(e) for e in ("off", "high", "max")}), 3)
        self.assertEqual(prompt(None), prompt("off"))
        self.assertFalse(tok.thinking)

    def test_agent_count_and_generation_share_effort(self):
        rows = [{"role":"user", "content":"2+2?"}]
        engine = Mock(spec=["model", "protocol_prefix", "generate"])
        engine.model.inspect_prompt.return_value = {"input_tokens": 12}
        engine.protocol_prefix.return_value = "<think>"
        raw = '<tool_call>{"name":"hidden"}</tool_call></think>4'
        def generate(messages, tokens, emit, **kwargs):
            emit(raw)
            return {"text": raw, "output_tokens": 7, "finish_reason": "stop"}
        engine.generate.side_effect = generate
        adapter = AgentEngine(engine, "qwen", reasoning_effort="high")
        self.assertEqual(adapter.count_tools(rows, []), 12)
        streamed = []
        result = adapter.generate_tools(rows, 32, [], streamed.append)
        for call in (engine.model.inspect_prompt, engine.protocol_prefix, engine.generate):
            self.assertEqual(call.call_args.kwargs["reasoning_effort"], "high")
        self.assertEqual(result["text"], "4")
        self.assertEqual("".join(streamed), "4")
        self.assertIn("hidden", result["reasoning_content"])
