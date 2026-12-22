"""Reuse expert leases across128-row prefill blocks without changing their arithmetic."""
from mana_engine.core.prefill_loan import WindowLoan
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
import json
from pathlib import Path
from contextlib import ExitStack, nullcontext
from mana_engine.backends.gpt_oss.hf_gpt_prefill_pipeline import GptPrefillPipeline, NativeExpert, ordered_groups, batch_capacity
from mana_engine.backends.gpt_oss.hf_gpt_prefill_prior import CreditResidency

MICRO = 128

class CreditPipeline(GptPrefillPipeline):

    def __init__(self, *args, credit_variant=0, **kwargs):
        if type(credit_variant) is not int or credit_variant not in (0, 1, 2):
            raise ValueError('Credit variant must be0,1,2')
        super().__init__(*args, **kwargs)
        self.credit_variant = credit_variant

    def _run(self, hidden, layer, routes, probabilities, ordered_uses, planner):
        if self.credit_variant == 0:
            return super()._run(hidden, layer, routes, probabilities, ordered_uses, planner)
        if planner is None or getattr(planner, 'credit_variant', None) != self.credit_variant:
            raise RuntimeError('Matching explicit credit planner required')
        return self._credit_run(hidden, layer, routes, probabilities, ordered_uses, planner)

    def stats(self):
        return dict(super().stats(), prefill_credit_pipeline_variant=self.credit_variant)

    def _credit_run(self, hidden, layer, routes, probabilities, ordered_uses, planner):
        if self.closed:
            raise RuntimeError('native GPT prefill executor is closed')
        (t, c, store) = (self.torch, self.model.config, self.store)
        if hidden.ndim != 2 or not 1 < hidden.shape[0] <= 1024 or hidden.shape[1] != c['hidden_size'] or (hidden.device != self.device) or (hidden.dtype != t.bfloat16) or (not hidden.is_contiguous()) or (probabilities.device != self.device) or (probabilities.dtype != t.bfloat16) or (tuple(probabilities.shape) != (hidden.shape[0], c['num_experts_per_tok'])) or (len(routes) != hidden.shape[0]):
            raise ValueError('invalid native GPT prefill hidden/probability/route shapes')
        groups = ordered_groups(routes, c['num_local_experts'], ordered_uses)
        if any(((layer, expert) not in store.index.groups for (expert, _) in groups)):
            raise ValueError('unknown GPT prefill expert')
        loan_limit = int(planner is None or planner.scratch > 1)
        with t.cuda.device(self.device), WindowLoan(store,layer,limit=loan_limit) as scratch:
            stream = t.cuda.current_stream()
            if self._done is not None:
                stream.wait_event(self._done)
            workspace = self._buffers(hidden.shape[0])
            output = scratch.empty(t, (hidden.shape[0], c['num_experts_per_tok'], c['hidden_size']),
                                   self.device, t.bfloat16)
            begin = 0
            try:
                while begin < len(groups):
                    protected = len(planner.pins) if planner is not None else 0
                    borrowed = getattr(store.gpu, 'loan_slots', 0)
                    size = batch_capacity(self.batch_experts, store.gpu.slots-borrowed, protected,
                                          planner.scratch-borrowed if planner is not None else None)
                    batch = groups[begin:begin + size]
                    planner.ensure_capacity(len(batch))
                    with ExitStack() as stack:
                        payloads = []
                        for (expert, _) in batch:
                            if planner is not None:
                                planner.before_acquire()
                            payloads.append(stack.enter_context(store.expert(layer, expert)))
                        if self.mode == 'control':
                            self._control_batch(hidden, payloads, batch, output)
                        else:
                            descriptions = [self._descriptor(payload, positions, c['num_experts_per_tok']) for (payload, (_, positions)) in zip(payloads, batch)]
                            table = (NativeExpert * len(descriptions))(*(item[0] for item in descriptions))
                            self._check(self.dll.hf_gpt_prefill_submit(self.context, hidden.data_ptr(), output.data_ptr(), table, len(batch), hidden.shape[0], c['num_experts_per_tok'], c['hidden_size'], c['intermediate_size'], c.get('swiglu_limit', 7.0), workspace.data_ptr(), workspace.numel(), stream.cuda_stream))
                            self.submissions += 1
                        if planner is not None:
                            for (expert, _) in batch:
                                planner.hold(layer, expert)
                    self.peak_batch = max(self.peak_batch, len(batch))
                    self.expert_calls += len(batch)
                    self.routed_rows += sum((len(positions) for (_, positions) in batch))
                    begin += len(batch)
                self.calls += 1
                return t.bmm(probabilities[:, None, :], output).squeeze(1)
            finally:
                if self._done is None:
                    self._done = t.cuda.Event()
                self._done.record(stream)

def block_slices(length):
    if type(length) is not int or not 1 < length <= 1024:
        raise ValueError('Macroblock length must be2..1024')
    result = [(start, min(length, start + MICRO)) for start in range(0, length, MICRO)]
    if any((end - start == 1 for (start, end) in result)):
        raise ValueError('A singleton tail requires the original native decode path; this experiment does not cover it')
    return result

def group_blocks(routes, experts):
    if not routes:
        raise ValueError('No microblocks')
    individual = [dict(ordered_groups(block, experts)) for block in routes]
    flattened = [row for block in routes for row in block]
    union = dict(ordered_groups(flattened, experts))
    return (individual, flattened, union)

class GptReusePipeline(CreditPipeline):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_live_bound = 0
        self.block_peak_bound = 0
        self.block_layers = self.block_micro_layers = self.block_acquires = self.block_reused_acquires = 0
        self.block_native_submissions = 0

    def _buffers(self, rows):
        workspace = super()._buffers(rows)
        owners = dict(self.shared_workspace_owners)
        owners['microblock_activations_conservative'] = self.block_live_bound
        bound = sum(owners.values())
        if bound > self.shared_workspace_reserved_bytes:
            raise MemoryError('Microblock activation/workspace bound exceeds existing reservation: %r' % owners)
        self.shared_workspace_owners = owners
        self.shared_workspace_peak_bound_bytes = max(self.shared_workspace_peak_bound_bytes, bound)
        return workspace

    def reserve_blocks(self, rows, all_logits):
        if self.block_live_bound:
            raise RuntimeError('Nested macroblock reservation')
        self.block_live_bound = 64 * rows * self.model.config['hidden_size']
        if all_logits:
            self.block_live_bound += 8 * rows * self.model.config['vocab_size']
        try:
            self._buffers(min(MICRO, rows))
        except BaseException:
            self.block_live_bound = 0
            raise
        self.block_peak_bound = max(self.block_peak_bound, self.block_live_bound)

    def release_blocks(self):
        self.block_live_bound = 0

    def run_blocks(self, hidden, layer, routes, probabilities, planner, *, loan=None):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Concurrent microblock prefill')
        try:
            return self._run_blocks(hidden, layer, routes, probabilities, planner, loan)
        finally:
            self._lock.release()

    def _run_blocks(self, hidden, layer, routes, probabilities, planner, loan=None):
        (t, c, store) = (self.torch, self.model.config, self.store)
        if self.closed or self.mode != 'submit' or (not self.block_live_bound):
            raise RuntimeError('Live native submit reservation required')
        if not len(hidden) == len(routes) == len(probabilities) > 1:
            raise ValueError('Multiple matching microblocks required')
        if getattr(planner, 'credit_variant', None) != 2:
            raise ValueError('Frozen FIFO credit planner required')
        for (x, r, p) in zip(hidden, routes, probabilities):
            if x.ndim != 2 or not 1 < x.shape[0] <= MICRO or x.shape[1] != c['hidden_size'] or (x.device != self.device) or (x.dtype != t.bfloat16) or (not x.is_contiguous()) or (len(r) != x.shape[0]) or (p.device != self.device) or (p.dtype != t.bfloat16) or (tuple(p.shape) != (x.shape[0], c['num_experts_per_tok'])):
                raise ValueError('Original microblock shape/device/encoding changed')
        (groups, flat, union) = group_blocks(routes, c['num_local_experts'])
        ordered = planner.plan(layer, flat, union)
        ordered_groups(flat, c['num_local_experts'], ordered)
        if any(((layer, e) not in store.index.groups for (e, _) in ordered)):
            raise ValueError('Unknown original expert')
        owner = nullcontext(loan) if loan is not None else WindowLoan(store,layer,limit=planner.scratch-1)
        with t.cuda.device(self.device), owner as scratch:
            stream = t.cuda.current_stream()
            if self._done is not None:
                stream.wait_event(self._done)
            workspace = self._buffers(max((x.shape[0] for x in hidden)))
            outputs = [scratch.empty(t, (x.shape[0], c['num_experts_per_tok'], c['hidden_size']), device=self.device, dtype=t.bfloat16) for x in hidden]
            try:
                for (expert, _) in ordered:
                    planner.ensure_capacity(1)
                    planner.before_acquire()
                    consumers = 0
                    with store.expert(layer, expert) as payload:
                        for (x, output, uses) in zip(hidden, outputs, groups):
                            positions = uses.get(expert)
                            if positions is None:
                                continue
                            (descriptor, indices) = self._descriptor(payload, positions, c['num_experts_per_tok'])
                            table = (NativeExpert * 1)(descriptor)
                            self._check(self.dll.hf_gpt_prefill_submit(self.context, x.data_ptr(), output.data_ptr(), table, 1, x.shape[0], c['num_experts_per_tok'], c['hidden_size'], c['intermediate_size'], c.get('swiglu_limit', 7.0), workspace.data_ptr(), workspace.numel(), stream.cuda_stream))
                            consumers += 1
                            self.block_native_submissions += 1
                            self.submissions += 1
                            self.expert_calls += 1
                            self.routed_rows += len(positions)
                        planner.hold(layer, expert)
                    self.block_acquires += 1
                    self.block_reused_acquires += max(0, consumers - 1)
                self.block_layers += 1
                self.block_micro_layers += len(hidden)
                self.peak_batch = max(self.peak_batch, 1)
                return [t.bmm(p[:, None, :], output).squeeze(1) for (p, output) in zip(probabilities, outputs)]
            finally:
                if self._done is None:
                    self._done = t.cuda.Event()
                self._done.record(stream)

    def stats(self):
        return dict(super().stats(), microblock_size=MICRO, microblock_layers=self.block_layers, microblock_arithmetic_layers=self.block_micro_layers, microblock_expert_acquires=self.block_acquires, microblock_reused_acquires=self.block_reused_acquires, microblock_native_submissions=self.block_native_submissions, microblock_live_activation_bound=self.block_live_bound, microblock_peak_activation_bound=self.block_peak_bound)

def attention_and_routes(self, x, layer, pos, loan):
    (t, c) = (self.torch, self.config)
    n = x.shape[0]
    end = pos + n
    base = 'model.layers.%d.' % layer
    normalized = self._norm(x, self.store.tensor(base + 'input_layernorm.weight'))
    q = self.store.linear(normalized, base + 'self_attn.q_proj').reshape(n, c['num_attention_heads'], c['head_dim'])
    k = self.store.linear(normalized, base + 'self_attn.k_proj').reshape(n, c['num_key_value_heads'], c['head_dim'])
    v = self.store.linear(normalized, base + 'self_attn.v_proj').reshape(n, c['num_key_value_heads'], c['head_dim'])
    q = self._rope(q, self.cos[pos:end], self.sin[pos:end])
    k = self._rope(k, self.cos[pos:end], self.sin[pos:end])
    self.kv[layer, 0, pos:end].copy_(k)
    self.kv[layer, 1, pos:end].copy_(v)
    window = c['sliding_window'] if c['layer_types'][layer] == 'sliding_attention' else 0
    begin = max(0, pos - window + 1) if window else 0
    attention = self._attention(q, self.kv[layer, 0, begin:end], self.kv[layer, 1, begin:end], self.store.tensor(base + 'self_attn.sinks'), pos, begin, window)
    x = loan.residual(t, x, self.store.linear(attention, base + 'self_attn.o_proj'))
    normalized = self._norm(x, self.store.tensor(base + 'post_attention_layernorm.weight'))
    router = self.store.linear(normalized, base + 'mlp.router')
    top = t.topk(router, c['num_experts_per_tok'], dim=-1, sorted=True)
    (indices, probabilities) = (top.indices, t.softmax(top.values, dim=-1))
    return (x, normalized, indices, probabilities)

def forward_macro(self, ids, all_logits=False):
    if len(ids) <= MICRO:
        raise ValueError('Macro forward requires more than128 rows')
    if self._native_active or self.prefill_execution != 'native-gpu' or self.prefill_residency != 'tail':
        raise ValueError('Microblock experiment requires inactive native decoder plus native GPU tail prefill')
    slices = block_slices(len(ids))
    (t, c) = (self.torch, self.config)
    pos = self.position
    prepare_owners(self)
    pipeline = self._prefill_pipeline
    planner = self._prefill_residency
    if not callable(getattr(pipeline, 'run_blocks', None)):
        raise RuntimeError('Explicit microblock pipeline missing')
    if pipeline.block_live_bound:
        raise RuntimeError('Previous macroblock owner still live')
    self.last_routes = []
    self.last_routes_position = None
    pipeline.reserve_blocks(len(ids), all_logits)
    try:
        with t.inference_mode():
            xs = [self.embedding[t.tensor(ids[start:end], device=self.device, dtype=t.long)] for (start, end) in slices]
            # A calibrated prior can pin rows from *any* layer. Finish seeding
            # it before selecting warm rows for the first attention boundary.
            if planner.use_prior:
                planner._start_chunk()
            for layer in range(c['num_hidden_layers']):
                residuals = []
                hidden = []
                routes = []
                probabilities = []
                with WindowLoan(self.store,layer,limit=planner.scratch-1) as loan:
                    for (x, (start, end)) in zip(xs, slices):
                        (residual, normalized, indices, probs) = attention_and_routes(self, x, layer, pos + start, loan)
                        residuals.append(residual)
                        hidden.append(normalized)
                        routes.append(indices.cpu().tolist())
                        probabilities.append(probs)
                    self.last_routes.append(dict(layer=layer, experts=routes[-1]))
                    values = pipeline.run_blocks(hidden, layer, routes, probabilities, planner, loan=loan)
                    xs = [x + value for (x, value) in zip(residuals, values)]
                del hidden, residuals, values, probabilities
            if all_logits:
                logits = t.cat([self.store.linear(self._norm(x, self.store.tensor('model.norm.weight')), 'lm_head') for x in xs], dim=0)
            else:
                logits = self.store.linear(self._norm(xs[-1][-1:], self.store.tensor('model.norm.weight')), 'lm_head')
        return logits
    finally:
        pipeline.release_blocks()


def prepare_owners(model):
    if model.prefill_execution != 'native-gpu' or model.prefill_residency != 'tail':
        raise ValueError('Prefill reuse requires native-gpu execution and tail residency')
    if model._prefill_residency is None:
        path = Path(model.prefill_prior_path) if model.prefill_prior_path else project_path('mana_engine/data') / 'gpt_oss_120b_prior.json'
        profile = json.loads(path.read_text(encoding='utf-8'))
        # A prior changes residency only, but reject a mismatched checkpoint
        # rather than silently claiming that its calibration applies.
        actual = model.store.index.summary()
        if not actual.get('metadata_sha256') or actual['metadata_sha256'] != profile.get('model', {}).get('metadata_sha256'):
            if model.prefill_prior_path:
                raise ValueError('Historical expert prior does not match this checkpoint metadata')
            # A different checkpoint can reuse the same microblock pipeline
            # with demand-only tail retention. Never apply another model's rank.
            profile = None
        model._prefill_residency = CreditResidency(model, model.prefill_tail_tokens,
            profile=profile, credit_variant=2)
    if not isinstance(model._prefill_residency, CreditResidency):
        raise RuntimeError('Configure prefill reuse before the first model request')
    if model._prefill_pipeline is None:
        model._prefill_pipeline = GptReusePipeline(model, mode='submit',
            batch_experts=model.prefill_batch_experts, credit_variant=2)
    if not isinstance(model._prefill_pipeline, GptReusePipeline):
        raise RuntimeError('Configure prefill reuse before constructing its pipeline')



def forward_singleton_tail(model, ids, all_logits=False):
    """Keep the original128+1 arithmetic and commit only a successful request."""
    position = model.position
    try:
        prefix = model.forward(ids[:-1], all_logits=all_logits)
        final = model.forward(ids[-1:], all_logits=all_logits)
        return model.torch.cat((prefix, final), dim=0) if all_logits else final
    except BaseException:
        # KV outside the restored prefix is disposable. Preserve the original
        # error; the session also resets itself when a request fails.
        try:
            model.release_native_epoch()
        except BaseException:
            pass
        model.position = position
        model.last_routes = []
        model.last_routes_position = None
        raise
