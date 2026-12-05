from functools import partial

import mlx.core as mx
import numpy as np

from .sampling import VOCAB, WIDTH, Packet

WINDOW = 513

_save_rows = mx.fast.metal_kernel(
    name="flint_grammar_ring_snapshot",
    input_names=["storage", "offsets", "rows", "header"],
    output_names=["saved", "controls", "passthrough"],
    source="""
        uint i=thread_position_in_grid.x;
        uint layer=i/8192u,step=(i/1024u)%8u,e=i%1024u;
        uint kv=e/512u,head=(e/128u)%4u,dim=e%128u;
        saved[i]=storage[size_t(offsets[layer])+kv*513u*512u+(head*513u+rows[step])*128u+dim];
        if(i<1024u)controls[i]=0u;
        if(i<4u)passthrough[i]=header[i];
    """,
)

_restore_rows = mx.fast.metal_kernel(
    name="flint_grammar_ring_restore",
    input_names=["storage", "saved", "offsets", "rows", "steps"],
    output_names=["done"],
    source="""
        uint i=thread_position_in_grid.x;
        uint layer=i/8192u,step=(i/1024u)%8u,e=i%1024u;
        if(steps[step]!=0u) {
            uint kv=e/512u,head=(e/128u)%4u,dim=e%128u;
            device bfloat16_t* target=(device bfloat16_t*)storage;
            target[size_t(offsets[layer])+kv*513u*512u+(head*513u+rows[step])*128u+dim]=saved[i];
        }
        if(i==0)done[0]=0;
    """,
)


def eligible(sampling, return_logprobs):
    unfiltered = (sampling.temperature, sampling.top_p, sampling.top_k) == (1.0, 1.0, 0)
    return (
        not sampling.presence_penalty
        and not return_logprobs
        and (sampling.temperature == 0 or unfiltered)
    )


class _Speculative:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class GrammarPackets:
    """Greedy and unfiltered temperature-one grammar decoding on the unmasked 8-token kernel.

    Both pick the unmasked winner whenever its mask bit is set, so the host replays each packet
    through the grammar afterwards. At the first token its mask forbids, the sliding-window KV
    rows written after it are restored and decoding resumes from it on the per-token mask path.
    """

    def __init__(self, sampler, state, grammar, sampling, *, pipelined):
        assert len(grammar.stops) <= 4
        self.sampler, self.state, self.grammar = sampler, state, grammar
        self.sampling, self.pipelined = sampling, pipelined
        self.stops = tuple(grammar.stops)
        self.greedy = sampling.temperature == 0
        local = [row[61] for row in state["kv"].rows[:49] if not row[1]]
        self.offsets = mx.array(local, mx.uint32)
        self.size = len(local) * WIDTH * 1024
        self.mask = np.array(state["grammar_mask"], copy=True)[:-1]
        self.fast = True
        self.pending = None

    def next(self, token, start):
        while True:
            packet, self.pending = self.pending or self._launch(token, start), None
            if isinstance(packet, _Speculative):
                tokens = self._collect_speculative(packet, token, start)
            else:
                tokens = self._collect_exact(packet, start)
            if tokens:
                return tokens

    def close(self):
        if self.pending is not None:
            mx.eval(*self.pending.outputs)
            self.pending = None

    def _following(self, tokens, start):
        following = start + len(tokens)
        if tokens[-1] in self.stops or following >= self.sampling.max_tokens:
            return None
        return following

    def _launch(self, token, start):
        count = min(WIDTH, self.sampling.max_tokens - start)
        if self.fast:
            return self._launch_speculative(token, start, count)
        sampling, state = self.sampling, self.state
        options = dict(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            grammar=self.grammar,
        )
        state["grammar_mask"] = mx.array(np.concatenate([self.mask, np.ones(1, np.uint32)]))
        arguments = (state, token, count, sampling.seed + start)
        if self.pipelined:
            return self.sampler.launch(*arguments, **options)
        return Packet((), partial(self.sampler.block, *arguments, **options))

    def _collect_exact(self, packet, start):
        tokens = packet.collect()
        self.mask = np.array(self.state["grammar_mask"], copy=True)[:-1]
        self.fast = True
        following = self._following(tokens, start)
        if self.pipelined and following is not None:
            self.pending = self._launch(tokens[-1], following)
        return tokens

    def _launch_speculative(self, token, start, count):
        state = self.state
        self.sampler.engine.ensure_capacity(state, count)
        position, initial = state["position"], state["initial"]
        rows = mx.array(
            [(position + j - (initial if initial >= WINDOW else 0)) % WINDOW for j in range(WIDTH)],
            mx.uint32,
        )
        # A real copy of every ring row the packet may overwrite (the window is exactly the ring
        # size). The kernel reads the copy's outputs, so MLX orders it after the copy.
        saved, controls, header = _save_rows(
            inputs=[
                state["kv"].banks[0],
                self.offsets,
                rows,
                mx.array([token, position, initial, 49], mx.uint32),
            ],
            grid=(self.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(self.size,), (1024,), (4,)],
            output_dtypes=[mx.bfloat16, mx.uint32, mx.uint32],
        )
        out = self.sampler.dispatch(
            state, count, self.sampling.seed + start, self.greedy, self.stops, header, controls
        )
        guard = mx.all(mx.isfinite(out[0]), axis=1)
        if self.greedy:
            # The filtered path takes argmax(logits - logsumexp(allowed)) in float32. Rounding
            # cannot tie an earlier token with the maximum when their gap exceeds one float32
            # ulp of (logsumexp(all) - that token), checked here with a wide margin.
            logits = out[0].astype(mx.float32)
            chosen = mx.minimum(out[3][1:16:2], VOCAB - 1).astype(mx.int32)[:, None]
            picked = mx.take_along_axis(logits, chosen, axis=1)[:, 0]
            earlier = mx.arange(VOCAB, dtype=mx.int32)[None] < chosen
            before = mx.max(mx.where(earlier, logits, -float("inf")), axis=1)
            span = mx.logsumexp(logits, axis=1) - before
            guard = guard & (((picked - before) * 2.0**20 > span + 1) | (chosen[:, 0] == 0))
        packet = _Speculative(
            position=position, count=count, rows=rows, saved=saved, out=(*out, guard)
        )
        packet.outputs = (*packet.out, saved)
        if self.pipelined:
            mx.async_eval(*packet.outputs)
        return packet

    def _collect_speculative(self, packet, token, start):
        state, out = self.state, packet.out
        mx.eval(*packet.outputs)
        diagnostic = out[2].tolist()
        if any(diagnostic):
            state["usable"] = False
            raise RuntimeError(f"Resident sampling synchronization failed: {diagnostic}")
        profile = out[3].tolist()
        produced = profile[16]
        assert 1 <= produced <= packet.count
        pairs = profile[: 2 * produced]
        assert pairs[0] == int(token) and pairs[2::2] == pairs[1:-1:2], "Invalid sampled chain"
        tokens, guard = pairs[1::2], out[-1].tolist()
        state["position"] = packet.position + produced
        following = self._following(tokens, start)
        if self.pipelined and following is not None:
            count = min(WIDTH, self.sampling.max_tokens - following)
            self.pending = self._launch_speculative(tokens[-1], following, count)
        valid, mask = self._replay(tokens, guard)
        self.mask = np.array(mask, copy=True)
        if valid < produced:
            if self.pending is not None:
                mx.eval(*self.pending.outputs)
                self._restore(self.pending, 0)
                self.pending = None
            self._restore(packet, valid + 1)
            state["position"] = packet.position + valid
            self.fast = False
        return tokens[:valid]

    def _replay(self, tokens, guard):
        mask = self.mask
        for step, token in enumerate(tokens):
            if not self._step_ok(step, token, mask, guard):
                return step, mask
            mask = self.grammar._advance(token, True)
        return len(tokens), mask

    def _step_ok(self, step, token, mask, guard):
        return guard[step] and bool((mask[token >> 5] >> (token & 31)) & 1)

    def _restore(self, packet, first):
        if first >= WIDTH:
            return
        steps = mx.array([int(j >= first) for j in range(WIDTH)], mx.uint32)
        mx.eval(
            _restore_rows(
                inputs=[self.state["kv"].banks[0], packet.saved, self.offsets, packet.rows, steps],
                grid=(self.size, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1,)],
                output_dtypes=[mx.uint32],
            )
        )
