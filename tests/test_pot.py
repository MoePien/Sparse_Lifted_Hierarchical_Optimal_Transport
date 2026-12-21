import unittest

import numpy as np
from numpy.testing import assert_allclose

from wasserstein_over_wasserstein import OTSolver, POTSolver, hierarchical_wasserstein, solve_ot

try:
    import ot
except ModuleNotFoundError as error:
    if error.name != "ot":
        raise
    ot = None

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(ot is None, "optional POT dependency is unavailable")
class POTTests(unittest.TestCase):
    def test_exact_weighted_transport(self):
        x = np.array([[0.0], [1.0], [3.0]])
        y = np.array([[0.5], [2.0]])
        cost = ot.dist(x, y)
        a = np.array([0.3, 0.0, 0.7])
        b = np.array([0.1, 0.9])
        expected = ot.emd(a, b, cost)
        result = solve_ot(cost, a, b, solver=POTSolver())
        assert_allclose(result.plan, expected)
        assert_allclose(result.objective, (cost * expected).sum())
        self.assertTrue(result.converged)
        self.assertIsNone(solve_ot(cost, a, b, solver=POTSolver(), return_plan=False).plan)

    def test_entropic_matches_native_kl_convention(self):
        cost = np.array([[0.2, 1.0], [3.0, 4.0], [0.6, 0.0]])
        a, b = [0.3, 0.0, 0.7], [0.6, 0.4]
        native = solve_ot(cost, a, b, solver=OTSolver("sinkhorn", epsilon=0.5, tol=1e-10))
        pot = solve_ot(cost, a, b, solver=POTSolver(reg=0.5, tol=1e-10))
        self.assertTrue(pot.converged)
        assert_allclose(pot.plan, native.plan, atol=1e-9)
        assert_allclose(pot.cost, native.cost, atol=1e-9)
        assert_allclose(pot.objective, native.objective, atol=1e-9)

    def test_pot_solver_can_be_used_at_both_hierarchical_levels(self):
        x = np.array([[[0.0], [2.0]], [[4.0], [5.0]]])
        y = x[::-1] + 0.25
        native = hierarchical_wasserstein(x, y, return_plan=True)
        pot = hierarchical_wasserstein(x, y, inner=POTSolver(), outer=POTSolver(),
                                      return_plan=True, return_inner_plans=True)
        self.assertTrue(pot.converged)
        assert_allclose(pot.plan, native.plan)
        assert_allclose(pot.squared_cost, native.squared_cost)
        for coupling in pot.inner_plans.values():
            assert_allclose(coupling.sum(axis=0), [0.5, 0.5])
            assert_allclose(coupling.sum(axis=1), [0.5, 0.5])

    @unittest.skipIf(torch is None, "optional torch dependency is unavailable")
    def test_fixed_plan_and_unrolled_gradients(self):
        cost = torch.tensor([[0.2, 1.0], [3.0, 4.0], [0.6, 0.0]],
                            dtype=torch.float64, requires_grad=True)
        a, b = [0.3, 0.0, 0.7], [0.6, 0.4]
        fixed = solve_ot(cost, a, b, solver=POTSolver(reg=0.5))
        gradient, = torch.autograd.grad(fixed.objective, cost)
        self.assertFalse(fixed.plan.requires_grad)
        torch.testing.assert_close(gradient, fixed.plan)
        unrolled = solve_ot(cost, a, b, solver=POTSolver(reg=0.5, differentiate_plan=True))
        plan_gradient, = torch.autograd.grad(unrolled.plan[0, 0], cost)
        self.assertTrue(torch.isfinite(plan_gradient).all())
        self.assertTrue(torch.count_nonzero(plan_gradient))
        torch.testing.assert_close(plan_gradient[1], torch.zeros_like(plan_gradient[1]))
