import time
from dataclasses import dataclass, replace

import xgrammar as xgr
from rec.common.serving import ENFORCE_TOOL_SCHEMAS

from .grammar_builder import build_flint_glm_grammar

VOCAB = 150144


@dataclass(frozen=True)
class Constraint:
    compiled: object
    stops: tuple[int, ...]
    kind: str
    initial_tokens: tuple[int, ...] = ()

    def with_prefix(self, tokens):
        return replace(self, initial_tokens=tuple(tokens))

    def session(self):
        return ConstraintSession(self)


class ConstraintCompiler:
    def __init__(self, tokenizer, *, enforce_tool_schemas=ENFORCE_TOOL_SCHEMAS):
        self.tokenizer = tokenizer
        self.enforce_tool_schemas = enforce_tool_schemas
        info = xgr.TokenizerInfo.from_huggingface(
            tokenizer, vocab_size=VOCAB, stop_token_ids=[tokenizer.eos_token_id]
        )
        self.compiler = xgr.GrammarCompiler(info, cache_limit_bytes=128 * 1024**2)

    def tools(self, tools=None):
        compiled = self.compiler.compile_structural_tag(
            build_flint_glm_grammar(
                self.tokenizer, tools, enforce_tool_schemas=self.enforce_tool_schemas
            )
        )
        stops = tuple(
            self.tokenizer.convert_tokens_to_ids(marker)
            for marker in ("<|end_of_text|>", "<|user|>", "<|observation|>")
        )
        return Constraint(compiled, stops, "flint")

    def tool_ebnf(self, tools=None):
        return str(
            xgr.Grammar.from_structural_tag(
                build_flint_glm_grammar(
                    self.tokenizer, tools, enforce_tool_schemas=self.enforce_tool_schemas
                )
            )
        )

    def json_schema(self, schema, *, max_whitespace_cnt=8):
        compiled = self.compiler.compile_json_schema(
            schema, strict_mode=False, max_whitespace_cnt=max_whitespace_cnt
        )
        return Constraint(compiled, (self.tokenizer.eos_token_id,), "json_schema")

    def ebnf(self, source):
        return Constraint(
            self.compiler.compile_grammar(source), (self.tokenizer.eos_token_id,), "ebnf"
        )


class ConstraintSession:
    def __init__(self, constraint):
        self.constraint = constraint
        self.stops = constraint.stops
        self.matcher = xgr.GrammarMatcher(constraint.compiled)
        for token in constraint.initial_tokens:
            if not self.matcher.accept_token(token):
                raise ValueError(f"Grammar rejected initial token {token}")
        self.bitmask = xgr.allocate_token_bitmask(1, VOCAB)
        self.numpy_mask = self.bitmask.numpy().reshape(-1)
        self.stopped = False
        self.mask_seconds = []
        self.accepted = 0
        self.fill()

    def fill(self):
        start = time.perf_counter()
        self.matcher.fill_next_token_bitmask(self.bitmask)
        self.mask_seconds.append(time.perf_counter() - start)

    def advance(self, token):
        if self.stopped:
            return
        if not self.matcher.accept_token(token):
            raise RuntimeError(f"Grammar rejected sampled token {token}")
        self.accepted += 1
        if token in self.stops:
            self.stopped = True
            self.numpy_mask.fill(-1)
        else:
            self.fill()

    def metrics(self):
        return {
            "grammar_kind": self.constraint.kind,
            "grammar_accepted_tokens": self.accepted,
            "grammar_mask_seconds": sum(self.mask_seconds),
            "grammar_max_mask_seconds": max(self.mask_seconds),
        }
