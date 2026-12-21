"""Compose a ground cost with independently configured outer transport."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import csr_matrix

from ._arrays import as_numpy, real_array, sqrt_cost, squared_euclidean, torch_for
from ._measures import _batches, _project_points
from ._wow import _directions, _exact_inner_assignment, _inner_orders, _kernels, _sliced_inner_assignments
from .costs import InnerCost, _point_transport, _proxy
from .slicing import _dsw_scores, _slice_transport, _sort
from .transport import OTResult, _edges, _solver, solve_ot


@dataclass(frozen=True)
class HierarchicalResult:
    """Squared cost and optional outer and conditional point couplings."""

    outer: OTResult
    inner_plans: dict | None
    inner_marginal_error: float
    inner_converged: bool

    @property
    def squared_cost(self):
        return self.outer.cost

    @property
    def distance(self):
        return sqrt_cost(self.squared_cost)

    @property
    def plan(self):
        return self.outer.plan

    @property
    def converged(self):
        return self.outer.converged and self.inner_converged


def _point_costs(first, second, settings, point_cost, rng):
    uniform = all(first.point_uniform) and all(second.point_uniform)
    torch = torch_for(first.mass)
    if point_cost is squared_euclidean and settings.method == "exact" and first.clouds[0].shape[1] == 1:
        def exact_1d(i, j, return_plan):
            result = _slice_transport(first.clouds[i].T, second.clouds[j].T,
                                      first.point_mass[i], second.point_mass[j],
                                      first.point_uniform[i] and second.point_uniform[j],
                                      return_plan=return_plan)
            plan = result.plan
            if plan is not None:
                plan = plan.to_dense() if torch else plan.toarray()
            return OTResult(result.squared_cost, result.squared_cost, plan, 0, 0.0, True)
        return exact_1d

    if not torch and point_cost is squared_euclidean and uniform and settings.method == "exact":
        def exact(i, j, return_plan):
            x, y = first.clouds[i], second.clouds[j]
            if len(x) != len(y):
                return _point_transport(x, y, first.point_mass[i], second.point_mass[j],
                                        True, settings, point_cost, return_plan=return_plan)
            cost, cols = _exact_inner_assignment(x, y)
            plan = None
            if return_plan:
                plan = np.zeros((len(x), len(y)))
                plan[np.arange(len(x)), cols] = 1 / len(x)
            return OTResult(cost, cost, plan, 0, 0.0, True)
        return exact

    if (not torch and point_cost is squared_euclidean and uniform and settings.method == "support"
            and first.stacked is not None and second.stacked is not None
            and first.stacked.shape == second.stacked.shape):
        x, y = first.stacked, second.stacked
        ranks, order = _inner_orders(x, y, settings.slices, rng)
        if _kernels is not None:
            x, y = (np.require(points, requirements=("C", "A")) for points in (x, y))
            ranks, order = (np.require(ids, dtype=np.intc, requirements=("C", "A"))
                            for ids in (ranks, order))

        def supported(i, j, return_plan):
            edges = np.array([i * len(y) + j], dtype=np.intp)
            cost, cols, _ = next(iter(_sliced_inner_assignments(x, y, edges, ranks, order)))
            plan = None
            if return_plan:
                rows = np.arange(len(cols))
                plan = csr_matrix((np.full(len(cols), 1 / len(cols)), (rows, cols)),
                                  shape=(len(cols), len(cols)))
            return OTResult(cost, cost, plan, 0, 0.0, True)
        return supported

    if settings.sparse:
        directions = _directions(rng, settings.slices, first.clouds[0].shape[1])
        directions = real_array(directions, first.clouds[0])
        x_proj, y_proj = (_project_points(batch, directions) for batch in (first, second))

    def solve(i, j, return_plan):
        projections = (x_proj[i], y_proj[j]) if settings.sparse else None
        return _point_transport(first.clouds[i], second.clouds[j], first.point_mass[i],
                                second.point_mass[j], first.point_uniform[i] and second.point_uniform[j],
                                settings, point_cost, projections=projections, return_plan=return_plan)
    return solve


def hierarchical_wasserstein(
    source, target, *, inner="exact", outer="exact", point_cost=None,
    outer_prior=None, quantile_bandwidth=0.2, seed=None, return_plan=False,
    return_inner_plans=False,
):
    """Compute W2 over empirical measures with a selectable ground cost.

    Pass an OTSolver, POTSolver, or method name for either level, or an InnerCost for
    the ground cost. For sparse outer solvers, DSW supplies a prior unless
    one is provided. A custom point_cost(x, y, rows=None, cols=None) must
    return squared ground costs for all pairs or the selected edges.

    Inner plans are conditional couplings keyed by (source, target) cloud
    index for each positive outer edge. Multiply by the corresponding
    outer mass to obtain that pair's contribution to the joint plan.
    """
    first, second = _batches(source, target)
    shape = (len(first.clouds), len(second.clouds))
    outer = _solver(outer)
    inner_seed, outer_seed = np.random.SeedSequence(seed).spawn(2)
    inner_rng = np.random.default_rng(inner_seed)
    prior = outer_prior
    if outer.sparse and prior is None:
        x, y = _dsw_scores(first, second, slices=outer.slices, bandwidth=quantile_bandwidth,
                           rng=np.random.default_rng(outer_seed))
        prior = _slice_transport(x, y, first.mass, second.mass, first.uniform and second.uniform,
                                 return_plan=True).plan
    inner_error = 0.0
    inner_converged = True
    retained_plans = {} if return_inner_plans and outer.method in ("sinkhorn", "sinkslot") else None
    if isinstance(inner, InnerCost) or (isinstance(inner, str) and inner in (
        "bures_diag", "bures_full", "sliced", "linear"
    )):
        if return_inner_plans or point_cost is not None:
            raise ValueError("point_cost and inner plans require an OT solver for the inner cost")
        proxy = inner if isinstance(inner, InnerCost) else InnerCost(inner)
        evaluate = _proxy(first, second, proxy, inner_rng)
    else:
        settings = _solver(inner)
        solve_pair = _point_costs(first, second, settings, point_cost or squared_euclidean, inner_rng)
        embedding = None
        if (settings.method == "exact" and point_cost is None and retained_plans is None
                and first.stacked is not None and second.stacked is not None
                and first.stacked.shape[1:] == second.stacked.shape[1:]
                and first.stacked.shape[-1] == 1
                and all(first.point_uniform) and all(second.point_uniform)):
            embedding = tuple(_sort(batch.stacked[..., 0]) for batch in (first, second))

        def evaluate(rows=None, cols=None):
            nonlocal inner_error, inner_converged
            if embedding is not None:
                return squared_euclidean(*embedding, rows, cols) / embedding[0].shape[1]
            dense = rows is None
            if dense:
                rows, cols = np.indices(shape).reshape(2, -1)
            else:
                rows, cols = as_numpy(rows), as_numpy(cols)
            costs = []
            for i, j in zip(rows, cols):
                i, j = int(i), int(j)
                solved = solve_pair(i, j, retained_plans is not None)
                if retained_plans is not None:
                    retained_plans[i, j] = solved.plan
                inner_error = max(inner_error, solved.marginal_error)
                inner_converged &= solved.converged
                costs.append(solved.cost)
            torch = torch_for(first.mass)
            if torch:
                costs = torch.stack(costs) if costs else first.mass.new_empty(0)
            else:
                costs = np.asarray(costs)
            return costs.reshape(shape) if dense else costs

    cost = evaluate if outer.sparse else evaluate()
    result = solve_ot(cost, first.mass, second.mass, solver=outer, prior=prior, shape=shape,
                      return_plan=return_plan or return_inner_plans)
    plans = None
    if return_inner_plans:
        rows, cols, mass = map(as_numpy, _edges(result.plan))
        pairs = [(int(i), int(j)) for i, j in zip(rows[mass > 0], cols[mass > 0])]
        plans = {pair: solve_pair(*pair, True).plan for pair in pairs} if retained_plans is None else {
            pair: retained_plans[pair] for pair in pairs
        }
        if not return_plan:
            result = replace(result, plan=None)
    return HierarchicalResult(result, plans, inner_error, inner_converged)
