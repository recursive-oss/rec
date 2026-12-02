import argparse
import json
from pathlib import Path

import torch
import triton
from rec_cuda._engine.attention import qk_cache_kernel, tensor_parts_kernel
from rec_cuda._engine.kv import BLOCK_TOKENS, KVCache
from rec_cuda._engine.prefill_kernels import global_parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(17)
    capacity = 131328
    cache = KVCache(capacity, torch.float8_e4m3fn, sliding=False)
    first = cache.blocks[0][0].data_ptr()
    table = cache.keys.data_ptr()
    initial_bytes = cache.nbytes
    reference = [
        torch.zeros((4, capacity, 128), device="cuda", dtype=torch.float8_e4m3fn) for _ in range(2)
    ]
    qkv = torch.randn(5120, device="cuda", dtype=torch.bfloat16)
    norm = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    query = torch.empty(4096, device="cuda", dtype=torch.bfloat16)
    reference_query = torch.empty_like(query)
    position = torch.tensor(BLOCK_TOKENS - 1, device="cuda", dtype=torch.int32)

    def write(banked):
        keys, values = (cache.keys, cache.values) if banked else reference
        qk_cache_kernel[(36,)](
            qkv,
            norm,
            norm,
            query if banked else reference_query,
            keys,
            values,
            position,
            capacity,
            False,
            1.0,
            1.0,
            cache.span,
            banked,
            num_warps=4,
            enable_fp_fusion=False,
        )

    write(True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write(True)
    cache.grow(BLOCK_TOKENS + 2)
    position.fill_(BLOCK_TOKENS)
    graph.replay()
    write(False)
    torch.cuda.synchronize()
    assert cache.keys.data_ptr() == table and cache.blocks[0][0].data_ptr() == first
    assert torch.equal(query, reference_query)
    for actual, expected in zip(cache.blocks[1], reference, strict=True):
        assert torch.equal(actual[:, 0], expected[:, BLOCK_TOKENS])

    for bank in cache.blocks:
        for tensor in bank:
            tensor.fill_(0.5)
    for tensor in reference:
        tensor.fill_(0.5)
    position.fill_(BLOCK_TOKENS + 1)
    parts = triton.cdiv(capacity, 128)

    def scratch(batch=1):
        return [
            torch.empty((batch * 32, parts, 128), device="cuda"),
            torch.empty((batch * 32, parts), device="cuda"),
            torch.empty((batch * 32, parts), device="cuda"),
        ]

    actual, expected = scratch(), scratch()
    for banked, output in [(True, actual), (False, expected)]:
        keys, values = (cache.keys, cache.values) if banked else reference
        tensor_parts_kernel[(4, parts)](
            query,
            keys,
            values,
            position,
            *output,
            capacity,
            parts,
            128,
            "bf16split",
            1.0,
            1.0,
            banked,
            cache.span,
            num_warps=8,
            num_stages=1,
            enable_fp_fusion=False,
        )
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))

    persistent = scratch()
    tensor_parts_kernel[(4, min(parts, 512))](
        query,
        cache.keys,
        cache.values,
        position,
        *persistent,
        capacity,
        parts,
        128,
        "bf16split",
        1.0,
        1.0,
        True,
        cache.span,
        PERSISTENT=True,
        num_warps=8,
        num_stages=1,
        enable_fp_fusion=False,
    )
    live = triton.cdiv(BLOCK_TOKENS + 2, 128)
    assert all(
        torch.equal(a[:, :live], b[:, :live]) for a, b in zip(persistent, expected, strict=True)
    )

    count = 13
    origin = BLOCK_TOKENS - 5
    position.fill_(origin)
    queries = torch.randn((count, 4096), device="cuda", dtype=torch.bfloat16)
    new_keys, new_values = [
        torch.rand((count, 4, 128), device="cuda").to(torch.float8_e4m3fn) for _ in range(2)
    ]
    actual, expected = scratch(count), scratch(count)
    for banked, output in [(True, actual), (False, expected)]:
        keys, values = (cache.keys, cache.values) if banked else reference
        global_parts[(4, triton.cdiv(origin + count, 128), triton.cdiv(count, 8))](
            queries,
            keys,
            values,
            new_keys,
            new_values,
            position,
            *output,
            capacity,
            parts,
            1.0,
            1.0,
            banked,
            cache.span,
            count,
            8,
            count,
            num_warps=8,
            num_stages=1,
            enable_fp_fusion=False,
        )

    visible = triton.cdiv(origin + count, 128)
    assert all(
        torch.equal(a[:, :visible], b[:, :visible]) for a, b in zip(actual, expected, strict=True)
    )
    cache.write(origin, new_keys, new_values)
    for row in range(count):
        bank, offset = divmod(origin + row, cache.span)
        assert torch.equal(cache.blocks[bank][0][:, offset], new_keys[row])
        assert torch.equal(cache.blocks[bank][1][:, offset], new_values[row])
    grown_bytes = cache.nbytes
    cache.reset()
    assert cache.allocated_capacity == BLOCK_TOKENS and cache.nbytes == initial_bytes
    assert cache.keys.data_ptr() == table and cache.blocks[0][0].data_ptr() == first
    report = {
        "complete": True,
        "device": torch.cuda.get_device_name(),
        "exact_decode_cache_write": True,
        "captured_graph_survives_growth": True,
        "exact_decode_attention_partials": True,
        "exact_persistent_decode_partials": True,
        "exact_prefill_attention_partials": True,
        "cross_block_prefill_commit": True,
        "stable_existing_allocations": True,
        "cold_reset_releases_later_blocks": True,
        "initial_bytes": initial_bytes,
        "two_block_bytes": grown_bytes,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
