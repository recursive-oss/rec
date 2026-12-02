import triton
import triton.language as tl

from .cache_dot import cache_dot


@triton.jit(do_not_specialize=["RowStart", "BATCH", "CHUNK"])
def sliding_attention_stream(
    Q,
    K,
    V,
    NewK,
    NewV,
    Position,
    Sinks,
    Output,
    CAPACITY: tl.constexpr,
    KS,
    VS,
    BATCH,
    GROUP: tl.constexpr,
    CHUNK,
    RowStart=0,
):
    kv, group = (tl.program_id(0), tl.program_id(1))
    row, channel = (tl.arange(0, GROUP * 8), tl.arange(0, 128))
    query_index = group * GROUP + row // 8
    heads = kv * 8 + row % 8
    origin = tl.load(Position)
    position = origin + RowStart + query_index
    first = origin + RowStart + group * GROUP
    last = origin + RowStart + tl.minimum(group * GROUP + GROUP - 1, BATCH - 1)
    begin = tl.maximum(0, first - CAPACITY + 1) // 64 * 64
    query = tl.load(
        Q + (query_index[:, None] * 32 + heads[:, None]) * 128 + channel[None, :],
        query_index[:, None] < BATCH,
        other=0,
    )
    merged_maximum = tl.full((GROUP * 8,), -1e30, tl.float32)
    merged_total = tl.zeros((GROUP * 8,), tl.float32)
    merged_result = tl.zeros((GROUP * 8, 128), tl.float32)
    for part in range(tl.cdiv(last + 1 - begin, 64)):
        tokens = begin + part * 64 + tl.arange(0, 64)
        slots = tokens % CAPACITY
        in_union = (tokens >= tl.maximum(0, first - CAPACITY + 1)) & (tokens <= last)
        committed = in_union & (tokens < origin)
        proposed = in_union & (tokens >= origin) & (tokens < origin + CHUNK)
        address = (kv * CAPACITY + slots[:, None]) * 128 + channel[None, :]
        new_address = ((tokens[:, None] - origin) * 4 + kv) * 128 + channel[None, :]
        keys = tl.load(K + address, committed[:, None], other=0.0).to(tl.float32)
        keys += tl.load(NewK + new_address, proposed[:, None], other=0.0).to(tl.float32)
        keys = (keys * KS).to(tl.bfloat16)
        logits = tl.dot(query.to(tl.bfloat16), tl.trans(keys))
        valid = (tokens[None, :] >= tl.maximum(0, position[:, None] - CAPACITY + 1)) & (
            tokens[None, :] <= position[:, None]
        )
        logits = tl.where(valid, logits * 0.08838834764831845, -float("inf"))
        maximum = tl.where(tl.sum(valid.to(tl.int32), 1) > 0, tl.max(logits, 1), -1e30)
        probabilities = tl.exp(logits - maximum[:, None])
        values = tl.load(V + address, committed[:, None], other=0.0).to(tl.float32)
        values += tl.load(NewV + new_address, proposed[:, None], other=0.0).to(tl.float32)
        values = (values * VS).to(tl.bfloat16)
        result = cache_dot(
            probabilities, values, tl.zeros((GROUP * 8, 128), tl.float32), "bf16split"
        )
        total = tl.sum(probabilities, 1)
        next_maximum = tl.maximum(merged_maximum, maximum)
        old_factor = tl.exp(merged_maximum - next_maximum)
        new_factor = tl.exp(maximum - next_maximum)
        merged_result = merged_result * old_factor[:, None] + result * new_factor[:, None]
        merged_total = merged_total * old_factor + total * new_factor
        merged_maximum = next_maximum
    sink = tl.load(Sinks + heads).to(tl.float32)
    final_maximum = tl.maximum(merged_maximum, sink)
    factor = tl.exp(merged_maximum - final_maximum)
    denominator = merged_total * factor + tl.exp(sink - final_maximum)
    output = merged_result * factor[:, None] / denominator[:, None]
    tl.store(
        Output + (query_index[:, None] * 32 + heads[:, None]) * 128 + channel[None, :],
        output,
        query_index[:, None] < BATCH,
    )
