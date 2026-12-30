import unittest
from unittest import mock

import numpy as np

from localnav import fast_math
from localnav.registration_verified import two_way_pairs


def words(count, seed):
    x = np.abs(np.random.default_rng(seed).normal(size=(count, 128))).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class FastMathTest(unittest.TestCase):
    def test_same_answer_as_numpy(self):
        a, b = words(300, 1), words(170, 2)
        np.testing.assert_allclose(fast_math.similarity(a, b), a @ b.T, atol=1e-5)
        self.assertEqual(fast_math.similarity(a[:0], b).shape, (0, 170))

    def test_result_can_be_changed_and_works_without_onnxruntime(self):
        a = words(200, 3)
        b = np.concatenate([a[50:150] + .01, words(100, 4)])
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        fast = two_way_pairs(a, b.astype(np.float32))
        with mock.patch.object(fast_math, "_session", False):
            plain = two_way_pairs(a, b.astype(np.float32))
        self.assertGreaterEqual(len(fast[0]), 95)
        for one, two in zip(fast, plain):
            np.testing.assert_array_equal(one, two)


if __name__ == "__main__":
    unittest.main()
