import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xgrammar as xgr
from rec_cuda.grammar_builder import build_flint_glm_grammar
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    }
]
CALL = "<tool_call>bash<arg_key>command</arg_key><arg_value>echo café</arg_value></tool_call>"


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerFast:

    backend = Tokenizer(
        models.BPE(
            vocab={c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))},
            merges=[],
        )
    )
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    result = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|end_of_text|>")
    result.add_tokens(
        [
            "<|user|>",
            "<|observation|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<arg_key>",
            "</arg_key>",
            "<arg_value>",
            "</arg_value>",
        ],
        special_tokens=False,
    )
    return result


@pytest.fixture(scope="module")
def compiler(tokenizer: PreTrainedTokenizerFast) -> xgr.GrammarCompiler:

    return xgr.GrammarCompiler(
        xgr.TokenizerInfo.from_huggingface(tokenizer, stop_token_ids=[tokenizer.eos_token_id])
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Answer<|end_of_text|>", True),
        ("<think>plan</think>Answer<|user|>", True),
        (CALL + "<|observation|>", True),
        ("<think>plan</think>Let me check." + CALL + CALL + "<|observation|>", True),
        (CALL.replace("bash", "missing") + "<|observation|>", False),
        (CALL.replace("command", "missing") + "<|observation|>", False),
        ("<tool_call>bash</tool_call><|observation|>", False),
        (CALL + "<|end_of_text|>", False),
        (CALL + "<|user|>", False),
        ("<think>plan<|user|>", False),
    ],
)
def test_schema_and_turn_boundaries(
    tokenizer: PreTrainedTokenizerFast, compiler: xgr.GrammarCompiler, text: str, expected: bool
) -> None:
    grammar = compiler.compile_structural_tag(build_flint_glm_grammar(tokenizer, TOOLS))
    assert _accepts(grammar, tokenizer, text) is expected


@pytest.mark.parametrize("command, expected", [("pwd", True), ("ls", True), ("rm", False)])
def test_argument_values_obey_schema(
    tokenizer: PreTrainedTokenizerFast, compiler: xgr.GrammarCompiler, command: str, expected: bool
) -> None:
    tools = copy.deepcopy(TOOLS)
    tools[0]["function"]["parameters"]["properties"]["command"]["enum"] = ["pwd", "ls"]
    grammar = compiler.compile_structural_tag(build_flint_glm_grammar(tokenizer, tools))
    text = CALL.replace("echo café", command) + "<|observation|>"
    assert _accepts(grammar, tokenizer, text) is expected


def test_no_tools_and_unsupported_schemas(
    tokenizer: PreTrainedTokenizerFast, compiler: xgr.GrammarCompiler
) -> None:
    no_tools = compiler.compile_structural_tag(build_flint_glm_grammar(tokenizer))
    assert _accepts(no_tools, tokenizer, "Answer<|end_of_text|>")
    assert not _accepts(no_tools, tokenizer, CALL + "<|observation|>")
    for overrides in ({"parameters": None}, {"parameters": {"type": "string"}}):
        tools: list[dict[str, Any]] = copy.deepcopy(TOOLS)
        tools[0]["function"].update(overrides)
        original = copy.deepcopy(tools)
        with pytest.raises(ValueError, match="object parameter schemas"):
            build_flint_glm_grammar(tokenizer, tools)
        assert tools == original


@pytest.mark.parametrize("marker", ["<|user|>", "<|observation|>"])
def test_native_glm_role_markers_are_content_inside_values(
    tokenizer: PreTrainedTokenizerFast, compiler: xgr.GrammarCompiler, marker: str
) -> None:

    grammar = compiler.compile_structural_tag(build_flint_glm_grammar(tokenizer, TOOLS))
    text = CALL.replace("echo café", f"echo {marker}") + "<|observation|>"
    assert _accepts(grammar, tokenizer, text)


def test_unknown_token_cannot_substitute_for_a_protocol_marker() -> None:
    backend = Tokenizer(
        models.WordLevel(vocab={"[UNK]": 0, "<|end_of_text|>": 1}, unk_token="[UNK]")
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="<|end_of_text|>"
    )
    with pytest.raises(ValueError, match="dedicated vocabulary token"):
        build_flint_glm_grammar(tokenizer)


def _accepts(grammar: xgr.CompiledGrammar, tokenizer: PreTrainedTokenizerFast, text: str) -> bool:

    matcher = xgr.GrammarMatcher(grammar)
    mask = xgr.allocate_token_bitmask(1, len(tokenizer))
    for token in tokenizer.encode(text, add_special_tokens=False):
        mask.fill_(-1)
        matcher.fill_next_token_bitmask(mask, 0)
        allowed = bool((int(mask[0, token // 32]) >> (token % 32)) & 1)
        accepted = matcher.accept_token(token)
        assert allowed == accepted
        if not accepted:
            return False
    return matcher.is_completed()


def test_masks_match_tool_grammar(tokenizer, compiler):

    reference = json.loads((Path(__file__).parent / "data/tool_grammar_masks.json").read_text())
    texts = [
        "Answer<|end_of_text|>",
        "<think>plan</think>Answer<|user|>",
        CALL + "<|observation|>",
        CALL + CALL + "<|observation|>",
        CALL.replace("command", "missing") + "<|observation|>",
        CALL.replace("echo café", " \r\n café ") + "<|observation|>",
    ]
    for case in reference["cases"]:
        expected = compiler.compile_grammar(case["ebnf"])
        actual = compiler.compile_structural_tag(build_flint_glm_grammar(tokenizer, case["tools"]))
        for text in texts:
            a, b = xgr.GrammarMatcher(expected), xgr.GrammarMatcher(actual)
            am, bm = (
                xgr.allocate_token_bitmask(1, len(tokenizer)),
                xgr.allocate_token_bitmask(1, len(tokenizer)),
            )
            for token in tokenizer.encode(text, add_special_tokens=False):
                a.fill_next_token_bitmask(am)
                b.fill_next_token_bitmask(bm)
                assert np.array_equal(am.numpy(), bm.numpy())
                accepted = a.accept_token(token)
                assert b.accept_token(token) == accepted
                if not accepted or token in case["stop_token_ids"]:
                    break
