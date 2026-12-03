from triton.experimental import gluon as gl
from triton.experimental.gluon import language as g


@gl.jit
def reduction_factors(
    Maxima, Sums, Sinks, Factors, Denominator, PARTS: g.constexpr, PAD: g.constexpr, Position=None
):
    head, batch = (g.program_id(0), g.program_id(1))
    g.static_assert(PARTS % 4 == 2)
    layout: g.constexpr = g.BlockedLayout([2], [32], [4], [0])
    p = g.arange(0, PAD, layout=layout)
    base = (batch * 32 + head) * PARTS
    live = p < PARTS
    if Position is not None:
        live = live & (p < g.cdiv(g.load(Position) + batch + 1, 128))
    maxima = g.load(Maxima + base + p, live, other=-1e30)
    sink = g.load(Sinks + head).to(g.float32)
    maximum = g.maximum(g.max(maxima, 0), sink)
    factors = g.exp(maxima - maximum)
    sums = g.load(Sums + base + p, live, other=0)
    denominator = g.sum(factors * sums, 0) + g.exp(sink - maximum)
    g.store(Factors + base + p, factors, p < PARTS)
    g.store(Denominator + batch * 32 + head, denominator)


@gl.jit
def reduction_values(
    Partial,
    Factors,
    Denominator,
    Output,
    PARTS: g.constexpr,
    PAD: g.constexpr,
    CHANNELS: g.constexpr,
    ActiveParts=None,
    Position=None,
    BATCH: g.constexpr = 1,
    ACTIVE_ONLY: g.constexpr = False,
):
    head, batch = (g.program_id(0), g.program_id(1))
    tile: g.constexpr = g.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    base = (batch * 32 + head) * PARTS
    lane = g.arange(0, 4, layout=g.SliceLayout(1, tile))
    channels = g.program_id(2) * CHANNELS + g.arange(0, CHANNELS, layout=g.SliceLayout(0, tile))
    address = (base + lane[:, None]) * 128 + channels[None, :]
    limit = PARTS if ActiveParts is None else ActiveParts
    if Position is not None:
        limit = g.cdiv(g.load(Position) + BATCH, 128)
    populated = PARTS
    if ACTIVE_ONLY:
        populated = g.cdiv(g.load(Position) + batch + 1, 128)
    alpha = g.load(Factors + base + lane)
    second = (
        g.load(Partial + address + 512, lane[:, None] + 4 < populated, other=0)
        * g.load(Factors + base + lane + 4)[:, None]
    )
    accum = g.fma(
        g.load(Partial + address, lane[:, None] < populated, other=0), alpha[:, None], second
    )
    for i in range(2, g.cdiv(limit, 4)):
        index = lane + 4 * i
        alpha = g.load(Factors + base + index, index < PARTS, other=0)
        values = g.load(Partial + address + i * 512, index[:, None] < populated, other=0)
        accum = accum + values * alpha[:, None]
    denominator = g.load(Denominator + batch * 32 + head)
    g.store(Output + (batch * 32 + head) * 128 + channels, g.sum(accum, 0) / denominator)
