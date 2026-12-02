import weakref

import torch
import triton
import triton.language as tl


@triton.jit
def sample_parts(
    Logits,
    Seed,
    Draw,
    Seen,
    Params,
    Values,
    Indices,
    GrammarMask,
    ReportLogits,
    Logsumexp,
    N: tl.constexpr,
    FILTERED: tl.constexpr,
    GRAMMAR: tl.constexpr,
    REPORT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    scores = tl.load(Logits + i, i < N, other=-float("inf")).to(tl.float32)
    temperature = tl.load(Params)
    if not FILTERED:
        scores -= tl.load(Params + 1) * tl.load(Seen + i, i < N, other=0)
        if GRAMMAR:
            word = tl.load(GrammarMask + i // 32, i < N, other=0).to(tl.uint32)
            scores = tl.where(((word >> (i % 32)) & 1) != 0, scores, -float("inf"))
    if REPORT:
        report = tl.load(ReportLogits + i, i < N, other=-float("inf")) if FILTERED else scores
        if temperature != 0:
            report = report / temperature
        maximum = tl.max(report, 0)
        shift = tl.where(maximum == -float("inf"), 0.0, maximum)
        normalizer = shift + tl.log(tl.sum(tl.exp(report - shift), 0))
        tl.store(Logsumexp + tl.program_id(0), normalizer)
    if temperature != 0:
        key = tl.load(Seed).to(tl.uint64) + tl.load(Draw).to(tl.uint64)
        u = tl.maximum(tl.rand(key, i.to(tl.uint32)), 1.0e-7)
        scores = scores / temperature - tl.log(-tl.log(u))
    best = tl.max(scores, 0)
    winner = tl.min(tl.where(scores == best, i, 2147483647), 0)
    tl.store(Values + tl.program_id(0), best)
    tl.store(Indices + tl.program_id(0), winner)


@triton.jit
def publish_request(Request, Value):
    return tl.inline_asm_elementwise(
        "st.release.sys.global.u64 [$1], $2; mov.u32 $0, 0;",
        constraints="=r,l,l",
        args=[Request, Value.to(tl.uint64)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def finish(
    Values,
    Indices,
    Token,
    Position,
    Draw,
    Seen,
    Params,
    ReportLogits,
    Logsumexp,
    Logprob,
    Output,
    Mailbox,
    Request,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    FILTERED: tl.constexpr,
    REPORT: tl.constexpr,
    WRITE_OUTPUT: tl.constexpr,
    WRITE_MAILBOX: tl.constexpr,
    INDEX: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    values = tl.load(Values + i, i < N, other=-float("inf"))
    best = tl.max(values, 0)
    ids = tl.load(Indices + i, i < N, other=2147483647)
    token = tl.min(tl.where(values == best, ids, 2147483647), 0)
    if WRITE_MAILBOX:
        tl.store(Mailbox, token, cache_modifier=".wt")
        publish_request(Request, tl.load(Request, volatile=True) + 1)
    if REPORT:
        normalizers = tl.load(Logsumexp + i, i < N, other=-float("inf"))
        maximum = tl.max(normalizers, 0)
        normalizer = maximum + tl.log(tl.sum(tl.exp(normalizers - maximum), 0))
        score = tl.load(ReportLogits + token).to(tl.float32)
        if not FILTERED:
            score -= tl.load(Params + 1) * tl.load(Seen + token)
        temperature = tl.load(Params)
        if temperature != 0:
            score = score / temperature
        logprob = score - normalizer
        tl.store(Logprob, logprob)
    if WRITE_OUTPUT:
        if REPORT:
            tl.store(Output + INDEX * 2, token.to(tl.float32))
            tl.store(Output + INDEX * 2 + 1, logprob)
        else:
            tl.store(Output + INDEX, token)
    tl.store(Token, token)
    tl.store(Seen + token, 1)
    tl.store(Position, tl.load(Position) + 1)
    tl.store(Draw, tl.load(Draw) + 1)


@triton.jit
def grammar_scores(Logits, Seen, Params, Mask, Scores, N: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    word = tl.load(Mask + index // 32, index < N, other=0).to(tl.uint32)
    allowed = ((word >> (index % 32)) & 1) != 0
    score = tl.load(Logits + index, index < N, other=0).to(tl.float32)
    score -= tl.load(Params + 1) * tl.load(Seen + index, index < N, other=0)
    tl.store(Scores + index, tl.where(allowed, score, -float("inf")), index < N)


class Sampler:
    def __init__(
        self,
        engine,
        *,
        filtered=False,
        grammar_mask=None,
        grammar_token=None,
        grammar_request=None,
        report=False,
    ):
        self.engine, self.filtered = weakref.proxy(engine), filtered
        self.grammar_mask, self.report = grammar_mask, report
        self.grammar_token = grammar_token
        self.grammar_request = grammar_request
        self.masked_scores = (
            torch.empty_like(engine.logits, dtype=torch.float32)
            if filtered and grammar_mask is not None
            else None
        )

    def __call__(self, output=None, index=0):
        e = self.engine
        logits = e.logits
        report_logits = logits
        if self.filtered:
            if self.grammar_mask is None:
                scores = logits.float() - e.sampling_params[1] * e.seen
            else:
                grammar_scores[(triton.cdiv(logits.numel(), 1024),)](
                    logits,
                    e.seen,
                    e.sampling_params,
                    self.grammar_mask,
                    self.masked_scores,
                    logits.numel(),
                    1024,
                )
                scores = self.masked_scores
            report_logits = scores
            ordered, indices = torch.sort(scores, stable=True)
            cumulative = torch.cumsum(torch.softmax(ordered, dim=0), dim=0)
            rank = torch.arange(logits.numel(), device=logits.device)
            keep = (cumulative > 1 - e.sampling_params[2]) & (
                (e.sampling_params[3] == 0) | (rank >= logits.numel() - e.sampling_params[3])
            )
            keep = keep | (rank == logits.numel() - 1)
            filtered = torch.full_like(scores, -float("inf"))
            filtered.scatter_(0, indices, torch.where(keep, ordered, -float("inf")))
            logits = filtered
        sample_parts[(e.argmax_values.numel(),)](
            logits,
            e.seed,
            e.draw,
            e.seen,
            e.sampling_params,
            e.argmax_values,
            e.argmax_ids,
            self.grammar_mask,
            report_logits,
            e.argmax_logsumexp if self.report else e.argmax_values,
            e.logits.numel(),
            self.filtered,
            self.grammar_mask is not None,
            self.report,
            1024,
        )
        finish[(1,)](
            e.argmax_values,
            e.argmax_ids,
            e.token,
            e.position,
            e.draw,
            e.seen,
            e.sampling_params,
            report_logits,
            e.argmax_logsumexp if self.report else e.argmax_values,
            e.token_logprob if self.report else e.argmax_values,
            output,
            self.grammar_token,
            self.grammar_request,
            e.argmax_values.numel(),
            triton.next_power_of_2(e.argmax_values.numel()),
            self.filtered,
            self.report,
            output is not None,
            self.grammar_token is not None,
            index,
        )
