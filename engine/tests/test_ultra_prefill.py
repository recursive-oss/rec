import unittest

import mlx.core as mx
from mlx_lm.models.base import create_causal_mask

from rec_mlx.cache import BLOCK_TOKENS, FixedKVCache, KVStorage
from rec_mlx.m4_max import DeferredGlobalCache
from rec_mlx.m4_max_prefill import window_attention


def bf16(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


def bits(x):
    return x.view(mx.uint16)


def inputs(prior, count):
    return bf16(1, 32, count, 128), bf16(1, 4, prior + count, 128), bf16(1, 4, prior + count, 128)


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Metal")
class UltraPrefillTests(unittest.TestCase):
    def setUp(self):
        mx.random.seed(0)
        self.sinks = (mx.random.normal((32,)) * 0.5).astype(mx.bfloat16)

    def attention(self, q, k, v, mask):
        return mx.fast.scaled_dot_product_attention(
            q, k, v, scale=128**-0.5, mask=mask, sinks=self.sinks
        )

    def test_window_attention_matches_full_sliding_mask(self):
        for prior, count in ((0, 1536), (513, 4096), (513, 1712), (513, 1030), (300, 1024)):
            q, k, v = inputs(prior, count)
            mask = create_causal_mask(count, offset=prior, window_size=513)
            expected = self.attention(q, k, v, mask)
            actual = window_attention(q, k, v, scale=128**-0.5, mask=mask, sinks=self.sinks)
            self.assertTrue(mx.array_equal(bits(expected), bits(actual)).item(), (prior, count))

    def test_causal_string_matches_global_mask(self):
        for prior, count in ((0, 4096), (8192, 4096), (40960, 3040), (12288, 1712)):
            q, k, v = inputs(prior, count)
            expected = self.attention(q, k, v, create_causal_mask(count, offset=prior))
            actual = self.attention(q, k, v, "causal")
            self.assertTrue(mx.array_equal(bits(expected), bits(actual)).item(), (prior, count))

    def test_deferred_writes_match_synchronous_storage(self):
        metadata = [[0] * 64 for _ in range(50)]
        metadata[0][1] = metadata[4][1] = 1
        stores = [KVStorage(metadata, 4096), KVStorage(metadata, 4096)]
        caches = [FixedKVCache(stores[0], 4), DeferredGlobalCache(stores[1], 4)]
        # Prefill chunks evaluate `state`; single-token native decode steps do not.
        for count in (1500, 2000, 500, 1, 1, 1):
            keys, values = bf16(1, 4, count, 128), bf16(1, 4, count, 128)
            outputs = [cache.update_and_fetch(keys, values) for cache in caches]
            if count > 1:
                mx.eval(outputs, [cache.state for cache in caches])
            for a, b in zip(*outputs, strict=True):
                self.assertTrue(mx.array_equal(bits(a), bits(b)).item(), count)
        mx.eval([cache.state for cache in caches])
        for a, b in zip(stores[0].banks, stores[1].banks, strict=True):
            self.assertTrue(mx.array_equal(bits(a), bits(b)).item())
        self.assertEqual(stores[1].capacity, BLOCK_TOKENS)
