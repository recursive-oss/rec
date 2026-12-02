import time

import torch
import triton
import triton.language as tl

BLOCK_TOKENS = 65536


@triton.jit
def addresses(Table, Head, Tokens, Channel, SPAN: tl.constexpr, CAPACITY: tl.constexpr):
    bank = tl.load(Table + Tokens // SPAN, Tokens < CAPACITY, other=0).to(
        tl.pointer_type(tl.float8e4nv)
    )
    pointer = bank[:, None] + (Head * SPAN + Tokens[:, None] % SPAN) * 128 + Channel[None, :]

    return tl.max_contiguous(tl.multiple_of(pointer, (1, 16)), (1, 128))


class KVCache:
    def __init__(self, capacity, dtype, *, sliding):
        self.capacity = capacity
        self.sliding = sliding
        self.banked = not sliding and capacity > BLOCK_TOKENS
        self.span = min(BLOCK_TOKENS, capacity)
        self.blocks = []
        self.growth_count = 0
        self.growth_seconds = 0.0
        if not self.banked:
            self.keys = torch.zeros((4, capacity, 128), device="cuda", dtype=dtype)
            self.values = torch.zeros_like(self.keys)
            self.blocks.append((self.keys, self.values))
        else:
            self.keys = torch.zeros(
                triton.cdiv(capacity, self.span), device="cuda", dtype=torch.int64
            )
            self.values = torch.zeros_like(self.keys)
            self.grow(8)

    @property
    def allocated_capacity(self):
        return self.capacity if not self.banked else len(self.blocks) * self.span

    @property
    def nbytes(self):
        return sum(
            k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in self.blocks
        )

    def grow(self, count):
        assert 0 < count <= self.capacity
        if not self.banked or count <= self.allocated_capacity:
            return
        started = time.perf_counter()
        for index in range(len(self.blocks), triton.cdiv(count, self.span)):
            keys = torch.zeros((4, self.span, 128), device="cuda", dtype=torch.float8_e4m3fn)
            values = torch.zeros_like(keys)
            self.blocks.append((keys, values))
            self.keys[index] = keys.data_ptr()
            self.values[index] = values.data_ptr()
            self.growth_count += 1
        self.growth_seconds += time.perf_counter() - started

    def zero_(self):
        for keys, values in self.blocks:
            keys.zero_()
            values.zero_()

    def reset(self):
        if self.banked:
            self.keys[1:].zero_()
            self.values[1:].zero_()
            del self.blocks[1:]
        self.zero_()

    def write(self, start, keys, values):
        count = keys.shape[0]
        if self.sliding:
            retained = min(count, self.capacity)
            positions = torch.arange(start + count - retained, start + count, device=keys.device)
            self.keys[:, positions % self.capacity] = keys[-retained:].transpose(0, 1)
            self.values[:, positions % self.capacity] = values[-retained:].transpose(0, 1)
        else:
            begin = 0
            while begin < count:
                bank, offset = divmod(start + begin, self.span)
                size = min(count - begin, self.span - offset)
                self.blocks[bank][0][:, offset : offset + size].copy_(
                    keys[begin : begin + size].transpose(0, 1)
                )
                self.blocks[bank][1][:, offset : offset + size].copy_(
                    values[begin : begin + size].transpose(0, 1)
                )
                begin += size

    def snapshot(self):
        return [(keys.clone(), values.clone()) for keys, values in self.blocks]
