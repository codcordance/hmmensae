"""Run with python -m unittest paper_reproduction.torch.test_resampling."""

import unittest

import torch

from .resampling import METHODS, ancetres


class ResamplingTests(unittest.TestCase):
    def test_counts(self):
        weights = torch.arange(1, 21, dtype=torch.float32)
        weights /= weights.sum()
        for method in METHODS:
            for k in (5, 20):
                with self.subTest(method=method, draws=k):
                    rng = torch.Generator().manual_seed(7)
                    samples = torch.stack(
                        [ancetres(weights.log(), k, rng, method) for _ in range(2000)]
                    )
                    counts = torch.nn.functional.one_hot(samples, len(weights)).sum(1)
                    self.assertEqual(samples.shape, (2000, k))
                    torch.testing.assert_close(counts.float().mean(0) / k, weights, rtol=0, atol=0.015)
                    if method == "systematic":
                        self.assertTrue(((counts - weights * k).abs() <= 1.00001).all())
                    if method == "residual":
                        self.assertTrue((counts >= (weights * k).floor()).all())

    def test_uniform_exact_allocation(self):
        for method in ("systematic", "stratified", "residual"):
            indices = ancetres(torch.zeros(8), 8, torch.Generator().manual_seed(23), method)
            self.assertTrue(torch.equal(indices, torch.arange(8)))

    def test_default_and_multinomial(self):
        weights = torch.arange(20, dtype=torch.float32) / 10
        def seed():
            return torch.Generator().manual_seed(13)

        grid = (torch.arange(5) + torch.rand((), generator=seed())) / 5
        cdf = weights.softmax(0).cumsum(0)
        self.assertTrue(torch.equal(ancetres(weights, 5, seed()), torch.searchsorted(cdf, grid)))
        expected = torch.searchsorted(cdf, torch.rand(5, generator=seed()))
        self.assertTrue(torch.equal(ancetres(weights, 5, seed(), "multinomial"), expected))
