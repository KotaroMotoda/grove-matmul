import unittest
import numpy as np
from device import matmul
from bench import problem


class MatrixTests(unittest.TestCase):
    def test_cpu(self):
        x, w, expected = problem(1)
        report = {}
        y = matmul(x, w, trials=3, report=report)
        np.testing.assert_array_equal(y, expected)
        self.assertEqual(y.dtype, np.int32)
        self.assertEqual(len(report['samples_us']), 3)
        self.assertEqual(report['outputs'], 32)

    def test_noncontiguous_limits(self):
        x = np.full((4,16), -128, dtype=np.int8)
        w = np.full((16,8), -128, dtype=np.int8)
        x[:,0] = 127
        w[0] = 127
        np.testing.assert_array_equal(matmul(x[:,::-1], w), x[:,::-1].astype(np.int32) @ w)

    def test_invalid_arguments(self):
        x, w, _ = problem(1)
        with self.assertRaises(TypeError):
            matmul(x.astype('f4'), w)
        with self.assertRaises(ValueError):
            matmul(x[:2], w)
        with self.assertRaises(ValueError):
            matmul(x, w, device='GROVE')
        with self.assertRaises(ValueError):
            matmul(x, w, trials=0)
