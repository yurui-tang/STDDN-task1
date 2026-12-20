"""Algebra only: no private models, dataset, PyTorch or GPU needed."""

import unittest, itertools
import numpy as np
from gatecheck_v22 import geometry


class Identities(unittest.TestCase):
    def test_sharp(self):
        rng = np.random.default_rng(2299)
        for width in range(1, 10):
            B = rng.normal(size=(2, width))
            d = rng.normal(size=(64, width))
            z = rng.normal(size=d.shape)
            z[0] = 0
            g = (z > 0).astype(float)
            K = (g.T @ g / len(g)) * (B.T @ B)
            y = geometry(z, d, B, K)
            subsets = np.array(list(itertools.product([0.0, 1.0], repeat=width)))
            brute = np.max(np.abs((d[:, None, :] * subsets) @ B.T), axis=(1, 2))
            np.testing.assert_allclose(y[:, 4], brute**2, atol=1e-12)
            cross = (d[:, None, :] * g) @ B.T
            np.testing.assert_allclose(y[:, 3], (cross**2).sum(-1).mean(1), atol=1e-12)

    def test_cancellation(self):
        rng = np.random.default_rng(22)
        W = rng.normal(size=(32, 64))
        U = np.linalg.qr(rng.normal(size=(64, 64)))[0]
        D = np.diag(rng.random(64))
        a = rng.normal(size=(100, 2, 64))
        b = rng.normal(size=(64,))
        hidden = a @ U.T @ D + b
        np.testing.assert_allclose(
            (hidden[:, 1] - hidden[:, 0]) @ W.T,
            (a[:, 1] - a[:, 0]) @ (W @ D @ U).T,
            atol=1e-12,
        )

    def test_no_global_guarantee(self):
        # Same marginal gates and errors, but positive or negative coupling.
        z = np.array([[5.0], [-5.0]])
        B = np.ones((1, 1))
        K = np.array([[0.5]])
        a = geometry(z, np.array([[1.0], [0.0]]), B, K)
        b = geometry(z, np.array([[0.0], [1.0]]), B, K)
        self.assertEqual(a[:, 3].mean(), b[:, 3].mean())
        self.assertNotEqual(a[:, 0].mean(), b[:, 0].mean())


if __name__ == "__main__":
    unittest.main()
