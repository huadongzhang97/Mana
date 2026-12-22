"""Use the GGUF's complete BPE vocabulary, merges and sandboxed chat template."""
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer, Regex, AddedToken, models, pre_tokenizers, decoders

# MiniMax's published GPT-4o-style regex; no external tokenizer files required.
PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
           r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
           r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


class MiniMaxTokenizer:
    def __init__(self, meta):
        if meta.get('tokenizer.ggml.pre') != 'minimax-m2' or meta.get('tokenizer.ggml.add_bos_token'):
            raise ValueError('unsupported MiniMax tokenizer')
        tokens=meta['tokenizer.ggml.tokens']
        vocab={token:i for i,token in enumerate(tokens)}
        if len(vocab)!=len(tokens):
            raise ValueError('duplicate BPE vocabulary entries')
        merges=[tuple(m.split(' ')) for m in meta['tokenizer.ggml.merges']]
        self.backend=Tokenizer(models.BPE(vocab=vocab, merges=merges))
        self.backend.pre_tokenizer=pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(PATTERN),behavior='isolated'),
            pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)])
        self.backend.decoder=decoders.ByteLevel()
        special=[AddedToken(t,special=True,normalized=False,lstrip=False,rstrip=False)
                 for t,typ in zip(tokens,meta['tokenizer.ggml.token_type']) if typ in (3,4)]
        self.backend.add_special_tokens(special)
        if self.backend.get_vocab_size()!=len(tokens):
            raise ValueError('special token IDs changed')
        self.eos=meta['tokenizer.ggml.eos_token_id']
        env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
        def fail(message):
            raise ValueError(message)
        env.globals['raise_exception']=fail
        import json
        env.filters['tojson']=lambda value,ensure_ascii=False,**kw:json.dumps(value,ensure_ascii=ensure_ascii,**kw)
        self.template=env.from_string(meta['tokenizer.chat_template'])

    def encode(self, prompt, raw=False, messages=None, tools=None):
        rendered=prompt if raw else self.template.render(messages=messages or [dict(role='user',content=prompt)],
                                                         tools=tools or [],add_generation_prompt=True)
        return self.backend.encode(rendered,add_special_tokens=False).ids,rendered

    def decode(self, ids):
        return self.backend.decode(ids,skip_special_tokens=False)
