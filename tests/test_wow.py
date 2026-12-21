import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal
from scipy.optimize import linear_sum_assignment

from wasserstein_over_wasserstein import exact_wow, sparse_wow
from wasserstein_over_wasserstein import _wow
from wasserstein_over_wasserstein._wow import _supported_assignment


class WoWTests(unittest.TestCase):
    def test_original_top_level_imports(self):
        from sparse_wow import exact_wow as legacy_exact_wow, sparse_wow as legacy_sparse_wow

        self.assertIs(legacy_exact_wow, exact_wow)
        self.assertIs(legacy_sparse_wow, sparse_wow)

    def test_exact_cost_and_assignment(self):
        first = [[[0], [1]], [[10], [11]]]
        second = [[[12], [11]], [[1], [3]]]
        result = exact_wow(first, second)
        self.assertEqual(result.squared_cost, 1.75)
        self.assertAlmostEqual(result.distance, 1.75**0.5)
        assert_array_equal(result.assignment, [1, 0])
        self.assertEqual((result.outer_edges, result.ground_edges), (4, 16))

    def test_singleton_inputs(self):
        for solve in (exact_wow, sparse_wow):
            with self.subTest(solver=solve.__name__):
                result = solve([[[0, 0]]], [[[3, 4]]])
                self.assertEqual(result.distance, 5)
                self.assertEqual((result.outer_edges, result.ground_edges), (1, 1))

    def test_feasible_costs_bounds_and_reproducibility(self):
        rng = np.random.default_rng(42)
        first = rng.standard_normal((10, 12, 3))
        second = rng.standard_normal(first.shape)
        exact = exact_wow(first, second)
        outer = sparse_wow(first, second, outer_slices=4, inner_slices=None, seed=7)
        sparse = sparse_wow(first, second, outer_slices=4, inner_slices=3, seed=7)
        again = sparse_wow(first, second, outer_slices=4, inner_slices=3, seed=7)

        self.assertLessEqual(exact.squared_cost, outer.squared_cost + 1e-12)
        self.assertLessEqual(outer.squared_cost, sparse.squared_cost + 1e-12)
        self.assertEqual(sparse.squared_cost, again.squared_cost)
        assert_array_equal(sparse.assignment, again.assignment)
        assert_array_equal(np.sort(sparse.assignment), np.arange(10))
        self.assertEqual(sparse.outer_edges, outer.outer_edges)
        self.assertLessEqual(sparse.outer_edges, 4 * 10)
        self.assertLessEqual(sparse.ground_edges, sparse.outer_edges * 3 * 12)
        self.assertEqual(outer.ground_edges, outer.outer_edges * 12**2)

    def test_zero_and_tied_edges(self):
        first = np.random.default_rng(4).integers(-2, 3, size=(7, 9, 2))
        second = first[::-1, ::-1]
        self.assertEqual(exact_wow(first, second).squared_cost, 0.0)
        self.assertEqual(sparse_wow(first, second, seed=0).squared_cost, 0.0)
        tied = np.zeros((4, 6, 2))
        result = sparse_wow(tied, tied, seed=0)
        self.assertEqual(result.squared_cost, 0.0)
        self.assertEqual((result.outer_edges, result.ground_edges), (4, 24))

    def test_returned_point_matches_reproduce_cost(self):
        rng = np.random.default_rng(42)
        first = rng.standard_normal((6, 9, 2))
        second = rng.standard_normal(first.shape)
        results = (
            exact_wow(first, second, return_point_assignment=True),
            sparse_wow(first, second, inner_slices=3, seed=3, return_point_assignment=True),
            sparse_wow(first, second, inner_slices=None, seed=3, return_point_assignment=True),
        )
        for result in results:
            with self.subTest(result=result.squared_cost):
                inner = result.point_assignment
                assert_array_equal(np.sort(inner, axis=1), np.tile(np.arange(9), (6, 1)))
                matched = second[result.assignment[:, None], inner]
                self.assertAlmostEqual(np.mean(np.sum((first - matched)**2, axis=-1)),
                                       result.squared_cost)

    def test_sparse_match_agrees_with_dense_mask_including_zero_costs(self):
        rng = np.random.default_rng(23)
        size = 17
        for _ in range(20):
            edges = np.unique(size * np.arange(size) + rng.permuted(
                np.tile(np.arange(size), (4, 1)), axis=1))
            costs = rng.integers(0, 12, size=edges.size).astype(float)
            dense = np.full((size, size), np.inf)
            dense.ravel()[edges] = costs
            rows, columns = linear_sum_assignment(dense)
            cost, permutation = _supported_assignment(size, edges, costs)
            self.assertEqual(cost, dense[rows, columns].mean())
            self.assertEqual(cost, dense[np.arange(size), permutation].mean())

    def test_invalid_inputs(self):
        for solve in (exact_wow, sparse_wow):
            for bad in ([], [[[np.nan]]], [[[np.inf]]], [[[1j]]], [[[0, 1]]]):
                with self.subTest(solver=solve.__name__, value=bad):
                    with self.assertRaises(ValueError):
                        solve([[[0]]], bad)
        for kwargs in ({"outer_slices": 0}, {"inner_slices": 3.5}, {"quantile_bandwidth": np.nan}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    sparse_wow([[[0]]], [[[1]]], **kwargs)

    @unittest.skipIf(_wow._kernels is None, "optional C extension is unavailable")
    def test_native_matches_fallback(self):
        rng = np.random.default_rng(42)
        first = rng.standard_normal((7, 67, 5))[::-1, :, ::-1]
        second = rng.standard_normal(first.shape)[:, ::-1]
        for slices in (1, 7, 32):
            with self.subTest(slices=slices):
                options = {"inner_slices": slices, "seed": 7, "return_point_assignment": True}
                native = sparse_wow(first, second, **options)
                with patch.object(_wow, "_kernels", None):
                    fallback = sparse_wow(first, second, **options)
                self.assertAlmostEqual(native.squared_cost, fallback.squared_cost, places=12)
                self.assertEqual(native.ground_edges, fallback.ground_edges)
                assert_array_equal(native.assignment, fallback.assignment)
                assert_array_equal(native.point_assignment, fallback.point_assignment)


if __name__ == "__main__":
    unittest.main()
