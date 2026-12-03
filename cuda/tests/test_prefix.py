import unittest
from types import SimpleNamespace

from rec_cuda.prefix import PrefixCache


class Tensor:
    def __init__(self, value):
        self.value = value

    def clone(self):
        return Tensor(self.value)

    def copy_(self, other):
        self.value = other.value

    def numel(self):
        return 1

    def element_size(self):
        return 4


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.local = SimpleNamespace(rotary=True, keys=Tensor(0), values=Tensor(0))
        self.global_layer = SimpleNamespace(rotary=False, keys=object(), values=object())
        self.runtime = SimpleNamespace(layers=[self.local, self.global_layer], logits=Tensor(0))
        self.prefix = PrefixCache()
        self.tokens = list(range(12000))

    def commit(self, position):
        self.local.keys.value = position
        self.local.values.value = position + 1
        self.runtime.logits.value = position + 2
        self.prefix.commit(self.tokens, position, self.runtime)

    def test_changed_suffix_restores_checkpoint_and_keeps_global_storage(self):
        for position in (2048, 4096, 4100):
            self.commit(position)
        global_keys = self.global_layer.keys
        changed = self.tokens[:2050] + [-1]
        cached, common = self.prefix.restore(changed, self.runtime)
        self.assertEqual((cached, common), (2048, 2050))
        self.assertEqual(self.local.keys.value, 2048)
        self.assertEqual(self.local.values.value, 2049)
        self.assertEqual(self.runtime.logits.value, 2050)
        self.assertIs(self.global_layer.keys, global_keys)
        self.assertEqual(self.prefix.tokens, self.tokens[:2048])

    def test_interrupted_chunk_restores_last_completed_work(self):
        self.commit(2048)
        self.commit(4096)
        self.local.keys.value = -1
        self.runtime.logits.value = -1
        self.assertEqual(self.prefix.restore(self.tokens[:6000], self.runtime), (4096, 4096))
        self.assertEqual(self.local.keys.value, 4096)
        self.assertEqual(self.runtime.logits.value, 4098)

    def test_shortened_history_uses_checkpoint_or_starts_cold(self):
        for position in (2048, 4096, 4100):
            self.commit(position)
        self.assertEqual(self.prefix.restore(self.tokens[:4099], self.runtime), (4096, 4099))
        self.assertEqual(self.prefix.restore(self.tokens[:1024], self.runtime), (0, 1024))
        self.assertEqual(self.prefix.tokens, [])
        self.assertEqual(self.prefix.nbytes, 0)

    def test_current_prefix_survives_decode_and_checkpoints_are_bounded(self):
        for position in (2048, 4096, 6144, 8192, 10240):
            self.commit(position)
        self.local.keys.value = -1
        self.assertEqual(self.prefix.restore(self.tokens, self.runtime), (10240, 10240))
        self.assertEqual(self.local.keys.value, 10240)
        self.assertEqual([item.position for item in self.prefix.checkpoints], [6144, 8192])
        self.assertEqual(self.prefix.checkpoint_bytes, 24)
        self.assertEqual(self.prefix.nbytes, 36)

    def test_extended_partial_chunk_is_replayed_from_its_boundary(self):
        self.commit(520)
        self.assertEqual(self.prefix.restore(self.tokens[:520], self.runtime), (520, 520))
        self.assertEqual(self.prefix.restore(self.tokens[:533], self.runtime), (0, 520))
        self.commit(2048)
        self.commit(2568)
        self.assertEqual(self.prefix.restore(self.tokens[:2581], self.runtime), (2048, 2568))


if __name__ == "__main__":
    unittest.main()
