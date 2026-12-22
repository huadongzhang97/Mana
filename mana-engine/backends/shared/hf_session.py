"""Prefix reuse over native adapters' existing attention/recurrent state.

Only successfully consumed tokens are recorded. A sampled output token is not
part of the reusable prefix until it has actually been passed to ``forward``.
Expert caches remain owned by the store and survive attention-state resets.
"""
import copy
import operator
from dataclasses import dataclass


@dataclass(frozen=True)
class _PrefixCheckpoint:
    tokens: tuple
    state: object
    logits: object

    @property
    def position(self):
        return len(self.tokens)


@dataclass(frozen=True)
class _RewindablePrefix:
    # The adapter already retains every historical KV row. HFSession checks
    # the token prefix before using this marker; no duplicate KV is needed.
    position: int


def _tokens(ids):
    if hasattr(ids, 'tolist'):
        ids = ids.tolist()
    if not isinstance(ids, (list, tuple)) or not ids:
        raise ValueError('expected a nonempty, flat token sequence')
    result = []
    for token in ids:
        if isinstance(token, bool):
            raise ValueError('token IDs must be nonnegative integers')
        try:
            value = operator.index(token)
        except TypeError:
            raise ValueError('token IDs must be nonnegative integers') from None
        if value < 0:
            raise ValueError('token IDs must be nonnegative integers')
        result.append(value)
    return result


def _cache_final_logits(logits):
    # A view of the last row would retain a complete prefill logits allocation.
    if hasattr(logits, 'shape') and len(logits.shape) > 1:
        logits = logits.reshape(-1, logits.shape[-1])[-1]
    if hasattr(logits, 'detach'):
        return logits.detach().clone()
    return copy.deepcopy(logits)


class HFSession:
    """One model sequence, with explicit safe prefix reuse and reset fallback.

    ``truncate`` is an adapter capability, not an assumption about attention.
    GPT-OSS stores full historical KV for every layer and implements it. MiMo
    sliding KV and GLM recurrent state cannot rewind arbitrarily. Optional
    adapter checkpoints preserve one specific prefill boundary for those
    models; otherwise reuse is append-only. This wrapper is not concurrency-safe.
    """

    def __init__(self, model, store, checkpoint_prefix=False):
        self.model, self.store = model, store
        self.consumed = []
        self.last_logits = None
        self.checkpoint_prefix = bool(checkpoint_prefix)
        self._checkpoint = None
        self.reset()

    @property
    def checkpoint_position(self):
        return self._checkpoint.position if self._checkpoint is not None else 0

    def reset(self):
        try:
            self.model.reset()
        finally:
            self.consumed.clear()
            self.last_logits = None
            self._checkpoint = None

    def _check_position(self):
        if self.model.position != len(self.consumed):
            self.reset()
            raise RuntimeError('model state changed outside HFSession; session was reset')

    def _discard_after_error(self):
        # Preserve the original computation/I/O exception even if cleanup fails.
        try:
            self.reset()
        except BaseException:
            self.consumed.clear()
            self.last_logits = None
            self._checkpoint = None

    def _save_checkpoint(self):
        if not self.checkpoint_prefix:
            return
        tokens = tuple(self.consumed)
        if self._checkpoint is not None and self._checkpoint.tokens == tokens:
            return
        if (callable(getattr(self.model, 'save_prefix', None))
                and callable(getattr(self.model, 'restore_prefix', None))):
            state = self.model.save_prefix()
        elif callable(getattr(self.model, 'truncate', None)):
            # Preserve the original prefill logits as well as its KV boundary.
            # Replaying the last prompt token through a single-token kernel
            # can introduce a different rounding boundary from batch prefill.
            state = _RewindablePrefix(self.model.position)
        else:
            return
        self._checkpoint = _PrefixCheckpoint(tokens, state, _cache_final_logits(self.last_logits))

    def _restore_checkpoint(self):
        checkpoint = self._checkpoint
        if isinstance(checkpoint.state, _RewindablePrefix):
            self.model.truncate(checkpoint.state.position)
        else:
            self.model.restore_prefix(checkpoint.state)
        self.consumed[:] = checkpoint.tokens
        self.last_logits = _cache_final_logits(checkpoint.logits)
        self._check_position()

    def forward(self, ids):
        ids = _tokens(ids)
        self._check_position()
        try:
            logits = self.model.forward(ids)
            if self.model.position != len(self.consumed)+len(ids):
                raise RuntimeError('adapter did not commit the expected token count')
            self.store.retain()
            cached = _cache_final_logits(logits)
            self.consumed.extend(ids)
            self.last_logits = cached
            return logits
        except BaseException:
            self._discard_after_error()
            raise

    def generate(self, logits, max_tokens, eos=(), on_token=None):
        """Deliver greedy tokens while recording only inputs actually consumed.

        A full native decoder owns its token loop. The callback delivers tokens
        but performs no model computation; timestamps belong at this boundary.
        On error the partial history is discarded, just as for ``forward``.
        """
        if type(max_tokens) is not int or max_tokens < 0:
            raise ValueError('generation token count must be a nonnegative integer')
        if on_token is not None and not callable(on_token):
            raise ValueError('token callback must be callable')
        eos = set(eos)
        if any(type(token) is not int or token < 0 for token in eos):
            raise ValueError('EOS token IDs must be nonnegative integers')
        self._check_position()
        if max_tokens == 0:
            return dict(token_ids=[], consumed_ids=[], logits=logits)
        position = self.model.position
        delivered = []

        def emit(token):
            if type(token) is not int or token < 0:
                raise RuntimeError('decoder emitted an invalid token')
            delivered.append(token)
            if on_token is not None:
                return on_token(token)

        try:
            budget_prepare = getattr(self.model, 'prepare_generation_budget', None)
            if callable(budget_prepare):
                budget_prepare(max_tokens)
            prepare = getattr(self.model, 'prepare_generation', None)
            if callable(prepare):
                prepare()
            if getattr(self.model, 'native_decoder', False):
                result = self.model.generate_native(logits, max_tokens, eos, emit)
                generated = result['token_ids']
                consumed = result['consumed_ids']
                if (generated != delivered or len(generated) > max_tokens
                        or consumed != generated[:len(consumed)]
                        or len(consumed) != max(0, len(generated)-1)
                        or self.model.position != position+len(consumed)):
                    raise RuntimeError('native decoder returned inconsistent output/history')
                if not result.get('retention_committed', False):
                    self.store.retain()
                cached = _cache_final_logits(result['logits'])
                self.consumed.extend(consumed)
                self.last_logits = cached
                return result
            generated, consumed = [], []
            for index in range(max_tokens):
                token = int(logits.reshape(-1, logits.shape[-1])[-1].argmax().item())
                generated.append(token)
                stop = emit(token)
                if stop or token in eos or index+1 == max_tokens:
                    break
                logits = self.forward([token])
                consumed.append(token)
            return dict(token_ids=generated, consumed_ids=consumed, logits=logits)
        except BaseException:
            self._discard_after_error()
            raise

    def prefill(self, full_prompt_ids, chunk=128, progress=None):
        """Return final-row logits and the number of tokens whose KV was reused.

        For a shorter or branching prompt on a rewindable adapter, keep its
        common prefix. If the new prompt ends in that prefix, replay one token
        because only the last *current* logits are cached. No unconsumed sampled
        token or discarded recurrent state is counted as reused.
        """
        prompt = _tokens(full_prompt_ids)
        if type(chunk) is not int or chunk <= 0:
            raise ValueError('prefill chunk must be a positive integer')
        if getattr(self.model,'prefill_window',0):
            chunk=self.model.prefill_window
        elif hasattr(self.model, 'max_chunk'):
            chunk = min(chunk, self.model.max_chunk)
        self._check_position()
        try:
            common = 0
            for old, new in zip(self.consumed, prompt):
                if old != new:
                    break
                common += 1
            if common == len(self.consumed):
                reused = common
                if len(prompt) == common:
                    if self.last_logits is None:
                        raise RuntimeError('consumed prefix has no cached logits')
                    self._save_checkpoint()
                    return _cache_final_logits(self.last_logits), reused
            elif (self._checkpoint is not None and common >= self._checkpoint.position
                  and tuple(prompt[:self._checkpoint.position]) == self._checkpoint.tokens):
                self._restore_checkpoint()
                reused = self._checkpoint.position
            elif callable(getattr(self.model, 'truncate', None)):
                # Last-token replay also handles requests for a shorter prefix.
                reused = min(common, len(prompt)-1)
                if reused:
                    self.model.truncate(reused)
                    self.consumed[:] = self.consumed[:reused]
                    self.last_logits = None
                    self._check_position()
                else:
                    self.reset()
            else:
                reused = 0
                self.reset()
            for offset in range(reused, len(prompt), chunk):
                self.forward(prompt[offset:offset+chunk])
                if progress is not None:
                    progress(min(offset+chunk,len(prompt)),len(prompt))
            self._save_checkpoint()
            return _cache_final_logits(self.last_logits), reused
        except BaseException:
            self._discard_after_error()
            raise
