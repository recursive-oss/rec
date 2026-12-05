import unittest

import numpy as np
from rec.common.serving import Sampling

from rec_mlx.kernels.grammar_fast import GrammarPackets, eligible

WORDS = 150144 // 32


def mask(*forbidden):
    words = np.full(WORDS, 0xFFFFFFFF, np.uint32)
    for token in forbidden:
        words[token >> 5] &= ~np.uint32(1 << (token & 31))
    return words


class Session:
    def __init__(self, masks):
        self.masks, self.accepted = list(masks), []

    def _advance(self, token, active):
        self.accepted.append(token)
        return self.masks.pop(0)


def driver(session, start):
    packets = GrammarPackets.__new__(GrammarPackets)
    packets.grammar, packets.mask = session, start
    return packets


class GrammarFastTests(unittest.TestCase):
    def test_token_forbidden_by_its_true_mask_is_a_miss(self):
        session = Session([mask(), mask(7), mask()])
        valid, current = driver(session, mask())._replay([3, 5, 7, 9], [True] * 4)
        self.assertEqual(valid, 2)
        self.assertEqual(session.accepted, [3, 5])
        self.assertTrue(np.array_equal(current, mask(7)))

    def test_failed_guard_is_a_miss(self):
        session = Session([mask(), mask()])
        valid, _ = driver(session, mask())._replay([3, 5, 7], [True, False, True])
        self.assertEqual((valid, session.accepted), (1, [3]))

    def test_full_packet_reports_the_mask_after_its_last_token(self):
        session = Session([mask(), mask(9)])
        valid, current = driver(session, mask())._replay([4, 5], [True, True])
        self.assertEqual(valid, 2)
        self.assertTrue(np.array_equal(current, mask(9)))

    def test_only_unmasked_argmax_samplers_are_eligible(self):
        self.assertTrue(eligible(Sampling(temperature=0), False))
        self.assertTrue(eligible(Sampling(temperature=1.0, top_p=1.0, top_k=0), False))
        self.assertFalse(eligible(Sampling(), False))
        self.assertFalse(eligible(Sampling(temperature=0), True))
        self.assertFalse(eligible(Sampling(temperature=0, presence_penalty=0.5), False))


if __name__ == "__main__":
    unittest.main()
