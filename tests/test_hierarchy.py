import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from wasserstein_over_wasserstein import (
    InnerCost, MetaMeasure, OTSolver, dsw, exact_wow, hierarchical_wasserstein,
    inner_cost_matrix, sliced_plan, solve_ot, tlb, vsw,
)
from wasserstein_over_wasserstein import _arrays, transport

try:
    import torch
except ImportError:
    torch = None


class TransportTests(unittest.TestCase):
    def test_exact_rectangular_weights(self):
        cost = [[0, 3, 5], [5, 1, 0]]
        result = solve_ot(cost, [0.4, 0.6], [0.2, 0.3, 0.5])
        assert_allclose(result.plan, [[0.2, 0.2, 0], [0, 0.1, 0.5]], atol=1e-12)
        self.assertAlmostEqual(result.cost, 0.7)

    def test_sinkslot_uses_prior_masses_and_lazy_cost(self):
        prior = np.array([[0.2, 0.3, 0], [0.3, 0.2, 0], [0, 0, 0]])
        cost = np.array([[2, 2, 999], [2, 2, 999], [999, 999, 999]])
        calls = []

        def evaluate(rows, cols):
            calls.extend(zip(rows, cols))
            return cost[rows, cols]

        a = b = [0.5, 0.5, 0.0]
        result = solve_ot(evaluate, a, b, solver="sinkslot", prior=prior)
        self.assertEqual(calls, [(0, 0), (0, 1), (1, 0), (1, 1)])
        self.assertAlmostEqual(result.objective, 2)
        assert_allclose(result.plan.toarray(), prior)
        with self.assertRaisesRegex(ValueError, "probability marginals"):
            solve_ot(cost, solver="sinkslot", prior=prior)

    def test_weighted_sliced_plan_matches_1d_lp(self):
        x, y = np.array([3, -1, 9.0])[:, None], np.array([1, 4, 8, 2])[:, None]
        a, b = [0.3, 0.7, 0], [0.2, 0.3, 0.1, 0.4]
        cost = (x - y.T) ** 2
        prior = sliced_plan(x, y, a, b, slices=5, seed=3)
        exact = solve_ot(cost, a, b)
        assert_allclose(prior.toarray(), exact.plan, atol=1e-12)
        restricted = solve_ot(cost, a, b, solver="support", prior=prior)
        assert_allclose(restricted.plan.toarray(), exact.plan, atol=1e-12)

    def test_sinkhorn_cost_objective_and_convergence(self):
        result = solve_ot([[0, 1], [1, 0]], solver=OTSolver("sinkhorn", epsilon=1))
        p = 1 / (1 + np.e)
        assert_allclose(result.plan, [[1 - p, p], [p, 1 - p]] / np.float64(2))
        self.assertAlmostEqual(result.cost, p)
        self.assertAlmostEqual(result.objective, -np.log(0.5 + 0.5 / np.e))
        self.assertTrue(result.converged)
        limited = solve_ot([[0, 0], [3, 0]], solver=OTSolver("sinkhorn", max_iter=1))
        self.assertFalse(limited.converged)

    @unittest.skipUnless(getattr(transport._kernels, "segment_logsumexp", None), "native kernels unavailable")
    def test_native_sparse_cost_and_reduction_match_fallback(self):
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(11, 3)), rng.normal(size=(8, 3))
        prior = sliced_plan(x, y, seed=7)
        settings = OTSolver("sinkslot", epsilon=0.7)
        rows, cols = prior.nonzero()
        native_cost = _arrays.squared_euclidean(x, y, rows, cols)
        native = solve_ot(lambda i, j: _arrays.squared_euclidean(x, y, i, j),
                          solver=settings, prior=prior)
        with patch.object(transport, "_kernels", None), patch.object(_arrays, "_kernels", None):
            fallback_cost = _arrays.squared_euclidean(x, y, rows, cols)
            fallback = solve_ot(lambda i, j: _arrays.squared_euclidean(x, y, i, j),
                                solver=settings, prior=prior)
        assert_allclose(native_cost, fallback_cost)
        assert_allclose(native.plan.toarray(), fallback.plan.toarray())


class HierarchyTests(unittest.TestCase):
    def test_exact_agrees_with_legacy_and_inner_plans_reproduce_cost(self):
        rng = np.random.default_rng(7)
        x, y = rng.normal(size=(2, 5, 2)), rng.normal(size=(2, 5, 2))
        result = hierarchical_wasserstein(x, y, return_plan=True, return_inner_plans=True)
        self.assertAlmostEqual(result.squared_cost, exact_wow(x, y).squared_cost)
        cost = sum(result.plan[i, j] * (plan * ((x[i, :, None] - y[j]) ** 2).sum(-1)).sum()
                   for (i, j), plan in result.inner_plans.items())
        self.assertAlmostEqual(result.squared_cost, cost)

    def test_sparse_outer_only_calls_inner_cost_on_support(self):
        x, y = np.arange(6.0).reshape(3, 2, 1), np.arange(6.0).reshape(3, 2, 1)
        prior = np.eye(3) / 3
        calls = []

        def cost(source, target, rows=None, cols=None):
            calls.append((source[0, 0], target[0, 0]))
            return (source[:, 0, None] - target[:, 0]) ** 2

        result = hierarchical_wasserstein(x, y, outer="sinkslot", outer_prior=prior, point_cost=cost)
        self.assertEqual(calls, [(0, 0), (2, 2), (4, 4)])
        self.assertAlmostEqual(result.squared_cost, 0)

    def test_proxies_capture_translation_and_correlation(self):
        x = np.array([[[-1.0], [1.0]]])
        y = x + 3
        for cost in ("bures_diag", "bures_full", "sliced", InnerCost("linear", reference=x[0])):
            with self.subTest(cost=cost):
                assert_allclose(inner_cost_matrix(x, y, cost=cost, seed=7), [[9]])
        z = np.array([[[-1, -1], [1, 1]]])
        w = z * [1, -1]
        assert_allclose(inner_cost_matrix(z, w, cost="bures_diag"), [[0]])
        assert_allclose(inner_cost_matrix(z, w, cost="bures_full"), [[4]])

    def test_weighted_ragged_slicing_and_independent_ot(self):
        first = MetaMeasure([[[0.0], [2.0]], [[6.0]]], [0.7, 0.3], [[0.3, 0.7], [1.0]])
        second = MetaMeasure([[[5.0], [7.0]], [[3.0]], [[0.0]]], [0.2, 0.2, 0.6])
        for method in (dsw, vsw):
            with self.subTest(method=method):
                result = method(first, second, seed=2, return_plan=True)
                assert_allclose(np.asarray(result.plan.sum(1)).ravel(), first.weights)
                assert_allclose(np.asarray(result.plan.sum(0)).ravel(), second.weights)
                assert_allclose(result.squared_cost, method(second, first, seed=2).squared_cost)
                self.assertAlmostEqual(method(first, first, seed=2).squared_cost, 0)
        result = hierarchical_wasserstein(first, second, inner=OTSolver("sinkhorn", epsilon=2),
                                          outer="support", return_inner_plans=True, seed=2)
        self.assertTrue(result.converged)
        self.assertIsNone(result.plan)
        self.assertEqual(set(result.inner_plans), {(0, 1), (0, 2), (1, 0), (1, 1)})


class TLBTests(unittest.TestCase):
    def test_exact_two_point_spaces(self):
        x, y = [[0, 1], [1, 0]], [[0, 3], [3, 0]]
        result = tlb(x, y, return_plan=True, return_inner_plans=True)
        self.assertAlmostEqual(result.squared_cost, 2)
        self.assertAlmostEqual(result.distance, np.sqrt(2))
        self.assertAlmostEqual(tlb(x, y).squared_cost, result.squared_cost)
        assert_allclose(result.plan.sum(0), [0.5, 0.5])
        assert_allclose(result.plan.sum(1), [0.5, 0.5])
        for (i, j), plan in result.inner_plans.items():
            cost = (np.asarray(x[i])[:, None] - np.asarray(y[j])[None, :]) ** 2
            self.assertAlmostEqual(np.sum(plan * cost), 2)

    def test_weighted_unequal_spaces_agree_with_nested_linear_programs(self):
        x = np.array([[0, 3, 5], [3, 0, 2], [5, 2, 0]])
        y = np.array([[0, 4], [4, 0]])
        a, b = [0.2, 0, 0.8], [0.3, 0.7]
        inner = [[solve_ot((row[:, None] - col) ** 2, a, b).cost for col in y] for row in x]
        expected = solve_ot(inner, a, b).cost
        actual = tlb(x, y, a, b, return_plan=True, return_inner_plans=True)
        self.assertAlmostEqual(actual.squared_cost, expected)
        assert_allclose(actual.plan.sum(0), b)
        assert_allclose(actual.plan.sum(1), a)
        for coupling in actual.inner_plans.values():
            assert_allclose(coupling.sum(0), b, atol=1e-14)
            assert_allclose(coupling.sum(1), a, atol=1e-14)
        permutation = [2, 0, 1]
        relabeled = x[np.ix_(permutation, permutation)]
        self.assertAlmostEqual(tlb(x, relabeled, a, np.asarray(a)[permutation]).squared_cost, 0)

    def test_delegates_to_given_solver(self):
        x, y = [[0, 1], [1, 0]], [[0, 3], [3, 0]]

        def custom(source, target, **options):
            assert_allclose(source.clouds[..., 0], x)
            assert_allclose(target.clouds[..., 0], y)
            assert_allclose(source.weights, [0.75, 0.25])
            assert_allclose(source.point_weights, [[0.75, 0.25], [0.75, 0.25]])
            self.assertEqual(options, {"slices": 8, "seed": 1})
            return dsw(source, target, **options)

        result = tlb(x, y, [3, 1], solver=custom, slices=8, seed=1)
        self.assertAlmostEqual(result.squared_cost, tlb(x, y, [3, 1], solver=dsw, slices=8, seed=1).squared_cost)
        for bad in ([], [[0, 1]], [[-1]], [[np.inf]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tlb(bad, y)


@unittest.skipIf(torch is None, "optional torch dependency is unavailable")
class TorchTests(unittest.TestCase):
    def test_tlb_preserves_tensor_gradient(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=device, requires_grad=True)
        result = tlb(x, [[0.0, 3.0], [3.0, 0.0]], return_plan=True)
        self.assertEqual(result.plan.device, x.device)
        grad, = torch.autograd.grad(result.squared_cost, (x,))
        torch.testing.assert_close(grad, torch.tensor([[0.0, -1.0], [-1.0, 0.0]], device=device))

    def test_tensor_cost_and_plan_gradients(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rng = np.random.default_rng(7)
        x, y = (torch.tensor(rng.normal(size=(3, 5, 2)), device=device, dtype=torch.float64,
                             requires_grad=True) for _ in range(2))
        settings = OTSolver("sinkslot", epsilon=1, slices=6, differentiate_plan=True)
        dense = OTSolver("sinkhorn", epsilon=1, differentiate_plan=True)
        for inner, outer in (("exact", "exact"), ("sliced", dense), ("bures_full", settings),
                             (settings, "support")):
            with self.subTest(inner=inner, outer=outer):
                result = hierarchical_wasserstein(x, y, inner=inner, outer=outer, return_plan=True, seed=2)
                self.assertEqual(result.plan.device, x.device)
                grad, = torch.autograd.grad(result.squared_cost, (x,))
                self.assertTrue(torch.isfinite(grad).all())
        for method in (dsw, vsw):
            grad, = torch.autograd.grad(method(x, y, seed=2).squared_cost, (x,))
            self.assertTrue(torch.isfinite(grad).all())

    def test_weighted_sparse_tensor_plan_matches_numpy(self):
        x, y = [[0.0], [1.0], [3.0]], [[0.0], [2.0]]
        a, b = [0.2, 0.0, 0.8], [0.4, 0.6]
        numpy_prior = sliced_plan(x, y, a, b, seed=1)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x_tensor, y_tensor = (torch.tensor(value, dtype=torch.float64, device=device) for value in (x, y))
        tensor_prior = sliced_plan(x_tensor, y_tensor, a, b, seed=1)
        tensor_cost = (x_tensor - y_tensor.T).square()
        plan = solve_ot(tensor_cost, a, b, solver="sinkslot", prior=tensor_prior).plan
        expected = solve_ot(tensor_cost.cpu().numpy(), a, b, solver="sinkslot", prior=numpy_prior).plan
        assert_allclose(plan.to_dense().cpu().numpy(), expected.toarray(), atol=1e-8)
