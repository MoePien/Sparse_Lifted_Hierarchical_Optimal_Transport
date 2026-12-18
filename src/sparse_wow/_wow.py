from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from math import sqrt
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cholesky
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial.distance import cdist

try:
    from . import _kernels
except ImportError:
    _kernels = None

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]


@dataclass(frozen=True)
class WoWResult:
    """Cost, outer assignment and counts of evaluated transport edges.

    `assignment[i]` is the index of the target measure matched to source
    measure `i`. If requested, `point_assignment[i, k]` gives the target
    point matched to source point `k` in that pair. Ground edges count
    point-to-point squared distances in the transport solve.
    """

    squared_cost: float
    assignment: IntArray
    outer_edges: int
    ground_edges: int
    point_assignment: IntArray | None = None

    @property
    def distance(self) -> float:
        """Return the square root of the squared transport cost."""
        return sqrt(self.squared_cost)


def _clouds(source: ArrayLike, target: ArrayLike) -> tuple[FloatArray, FloatArray]:
    if np.iscomplexobj(source) or np.iscomplexobj(target):
        raise ValueError("point coordinates must be real")
    first = np.asarray(source, dtype=np.float64)
    second = np.asarray(target, dtype=np.float64)
    if first.ndim != 3 or first.shape != second.shape or not all(first.shape):
        raise ValueError("source and target must have the same nonempty shape (N, m, d)")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("point coordinates must be finite")
    return first, second


def _count(value: int, name: str) -> int:
    try:
        count = index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if isinstance(value, (bool, np.bool_)) or count < 1:
        raise ValueError(f"{name} must be a positive integer")
    return count


def _directions(rng: np.random.Generator, count: int, dimension: int) -> FloatArray:
    directions = rng.standard_normal((count, dimension))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def _permutation_edges(permutations: IntArray) -> IntArray:
    size = permutations.shape[-1]
    return np.unique(permutations + size * np.arange(size, dtype=np.intp))


def _outer_support(
    first: FloatArray,
    second: FloatArray,
    slices: int,
    bandwidth: float,
    rng: np.random.Generator,
) -> IntArray:
    size, points, dimension = first.shape
    quantiles = (np.arange(points) + 0.5) / points
    with np.errstate(over="ignore"):
        lag = (quantiles[:, None] - quantiles) / bandwidth
        covariance = np.exp(-0.5 * lag**2)
    covariance.flat[:: points + 1] += 1e-8
    factor = cholesky(covariance, lower=True)

    edges = np.empty((slices, size), dtype=np.intp)
    for slice_index in range(slices):
        direction = _directions(rng, 1, dimension)[0]
        weights = factor @ rng.standard_normal(points)
        first_order = np.argsort(np.sort(first @ direction, axis=1) @ weights, kind="stable")
        second_order = np.argsort(np.sort(second @ direction, axis=1) @ weights, kind="stable")
        edges[slice_index] = first_order * size + second_order
    return np.unique(edges)


def _inner_orders(
    first: FloatArray, second: FloatArray, slices: int, rng: np.random.Generator
) -> tuple[IntArray, IntArray]:
    directions = _directions(rng, slices, first.shape[-1])
    first_order = np.argsort(first @ directions.T, axis=1, kind="stable")
    first_ranks = np.argsort(first_order, axis=1)
    second_order = np.argsort(second @ directions.T, axis=1, kind="stable")
    return (
        np.ascontiguousarray(first_ranks.transpose(0, 2, 1)),
        np.ascontiguousarray(second_order.transpose(0, 2, 1)),
    )


def _inner_support(
    outer_edges: IntArray, size: int, first_ranks: IntArray, second_order: IntArray
) -> Iterable[IntArray]:
    for edge in outer_edges:
        i, j = divmod(int(edge), size)
        yield _permutation_edges(np.take_along_axis(second_order[j], first_ranks[i], axis=1))


def _mean(values: FloatArray) -> float:
    with np.errstate(over="ignore"):
        average = float(np.mean(values))
    if not np.isfinite(average):
        scale = np.max(values)
        average = float(scale * np.mean(values / scale))
    return average


def _dense_assignment(costs: FloatArray) -> tuple[float, IntArray]:
    rows, columns = linear_sum_assignment(costs)
    return _mean(costs[rows, columns]), columns


def _supported_assignment(
    size: int, edges: IntArray, costs: FloatArray
) -> tuple[float, IntArray]:
    """Solve on unique, sorted row-major edge IDs containing a permutation."""
    if not np.isfinite(costs).all():
        raise ValueError("squared distances overflowed; rescale point coordinates")
    columns = edges % size
    if edges.size == size:
        return _mean(costs), columns
    if edges.size == size * size:
        return _dense_assignment(costs.reshape(size, size))

    # Integer-valued weights avoid near-tie stalls in SciPy's sparse matcher
    # (scipy/scipy#17988). Leave headroom for sums along augmenting paths.
    # The +1 preserves zero-cost edges and adds the same cost to every match.
    maximum = np.max(costs)
    bins = (1 << 48) // size
    weights = np.rint((costs / maximum) * bins) + 1 if maximum else np.ones_like(costs)

    pointers = np.empty(size + 1, dtype=np.intp)
    pointers[0] = 0
    np.cumsum(np.bincount(edges // size, minlength=size), out=pointers[1:])
    graph = csr_matrix((weights, columns, pointers), shape=(size, size))
    rows, matched_columns = min_weight_full_bipartite_matching(graph)
    selected = np.searchsorted(edges, rows * size + matched_columns)
    return _mean(costs[selected]), matched_columns


def _exact_inner_assignment(first: FloatArray, second: FloatArray) -> tuple[float, IntArray]:
    costs = cdist(first, second, metric="sqeuclidean")
    if not np.isfinite(costs).all():
        raise ValueError("squared distances overflowed; rescale point coordinates")
    return _dense_assignment(costs)


def _supported_inner_assignment(
    first: FloatArray, second: FloatArray, edges: IntArray
) -> tuple[float, IntArray]:
    points = first.shape[0]
    if edges.size == points * points:
        return _exact_inner_assignment(first, second)
    delta = first[edges // points] - second[edges % points]
    costs = np.einsum("ij,ij->i", delta, delta)
    return _supported_assignment(points, edges, costs)


def _dense_outer_costs(first: FloatArray, second: FloatArray) -> FloatArray:
    return np.array([[_exact_inner_assignment(x, y)[0] for y in second] for x in first])


def _inner_assignments(
    first: FloatArray,
    second: FloatArray,
    outer_edges: IntArray,
    inner_support: Iterable[IntArray] | None,
) -> Iterable[tuple[float, IntArray, int]]:
    size, points, _ = first.shape
    supports = iter(inner_support) if inner_support is not None else None
    for edge in outer_edges:
        i, j = divmod(int(edge), size)
        if supports is None:
            cost, assignment = _exact_inner_assignment(first[i], second[j])
            yield cost, assignment, points * points
            continue
        edges = next(supports)
        cost, assignment = _supported_inner_assignment(first[i], second[j], edges)
        yield cost, assignment, edges.size


def _native_inner_assignments(
    first: FloatArray,
    second: FloatArray,
    outer_edges: IntArray,
    first_ranks: IntArray,
    second_order: IntArray,
) -> Iterable[tuple[float, IntArray, int]]:
    size, points, _ = first.shape
    first = np.require(first, requirements=("C", "A"))
    second = np.require(second, requirements=("C", "A"))
    ranks = np.require(first_ranks, dtype=np.intc, requirements=("C", "A"))
    order = np.require(second_order, dtype=np.intc, requirements=("C", "A"))
    capacity = points * min(points, ranks.shape[1])
    pointers = np.empty(points + 1, dtype=np.intc)
    columns = np.empty(capacity, dtype=np.intc)
    costs = np.empty(capacity)
    weights = np.empty(capacity)
    selected = np.empty(points)

    for edge in outer_edges:
        i, j = divmod(int(edge), size)
        count = _kernels.inner_graph(
            first[i], second[j], ranks[i], order[j], pointers, columns, costs, weights
        )
        if count == points:
            yield _mean(costs[:count]), columns[:count].copy(), count
        elif count == points * points:
            cost, assignment = _dense_assignment(costs[:count].reshape(points, points))
            yield cost, assignment, count
        else:
            graph = csr_matrix((weights[:count], columns[:count], pointers), shape=(points, points))
            _, assignment = min_weight_full_bipartite_matching(graph)
            # SciPy's 32-bit indices can use the native long buffer format on Windows.
            matches = np.ascontiguousarray(assignment, dtype=np.intc).view(np.intc)
            _kernels.selected_costs(
                pointers, columns[:count], costs[:count], matches, selected
            )
            yield _mean(selected), assignment, count


def _sliced_inner_assignments(
    first: FloatArray,
    second: FloatArray,
    outer_edges: IntArray,
    first_ranks: IntArray,
    second_order: IntArray,
) -> Iterable[tuple[float, IntArray, int]]:
    size, points, _ = first.shape
    if _kernels is not None and points * min(points, first_ranks.shape[1]) <= np.iinfo(np.intc).max:
        return _native_inner_assignments(first, second, outer_edges, first_ranks, second_order)
    supports = _inner_support(outer_edges, size, first_ranks, second_order)
    return _inner_assignments(first, second, outer_edges, supports)


def _nested_assignment(
    size: int, outer_edges: IntArray, inner_assignments: Iterable[tuple[float, IntArray, int]]
) -> WoWResult:
    outer_costs = np.empty(outer_edges.size)
    ground_edges = 0
    for offset, (cost, _, edge_count) in enumerate(inner_assignments):
        outer_costs[offset] = cost
        ground_edges += edge_count
    cost, assignment = _supported_assignment(size, outer_edges, outer_costs)
    return WoWResult(cost, assignment, outer_edges.size, ground_edges)


def _solve_supported(
    first: FloatArray,
    second: FloatArray,
    outer_edges: IntArray,
    inner_support: Iterable[IntArray] | None,
) -> WoWResult:
    assignments = _inner_assignments(first, second, outer_edges, inner_support)
    return _nested_assignment(first.shape[0], outer_edges, assignments)


def _exact_point_assignment(first: FloatArray, second: FloatArray, outer: IntArray) -> IntArray:
    return np.stack([_exact_inner_assignment(x, second[j])[1] for x, j in zip(first, outer)])


def exact_wow(
    source: ArrayLike, target: ArrayLike, *, return_point_assignment: bool = False
) -> WoWResult:
    """Compute exact WoW for two uniformly weighted arrays of shape (N, m, d).

    The squared cost uses squared Euclidean ground distances and minimum-cost
    one-to-one assignments at both levels. Set `return_point_assignment=True`
    to recover the point permutation for each matched pair.
    """
    first, second = _clouds(source, target)
    size, points, _ = first.shape
    cost, assignment = _dense_assignment(_dense_outer_costs(first, second))
    inner = _exact_point_assignment(first, second, assignment) if return_point_assignment else None
    return WoWResult(cost, assignment, size * size, size * size * points * points, inner)


def sparse_wow(
    source: ArrayLike,
    target: ArrayLike,
    *,
    outer_slices: int = 32,
    inner_slices: int | None = 32,
    quantile_bandwidth: float = 0.2,
    seed: int | None = None,
    return_point_assignment: bool = False,
) -> WoWResult:
    """Approximate WoW with unions of feasible sliced assignments.

    Inputs have the same shape (N, m, d) and uniform weights at both levels.
    Every outer slice matches scalar scores from projected, ordered points.
    Inner slices match projected points directly. Pass `inner_slices=None`
    to use exact inner assignments for the selected outer pairs.
    Set `return_point_assignment=True` to recover their point permutations.
    """
    first, second = _clouds(source, target)
    outer_slices = _count(outer_slices, "outer_slices")
    if inner_slices is not None:
        inner_slices = _count(inner_slices, "inner_slices")
    bandwidth = float(quantile_bandwidth)
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("quantile_bandwidth must be finite and positive")

    outer_seed, inner_seed = np.random.SeedSequence(seed).spawn(2)
    outer_edges = _outer_support(
        first, second, outer_slices, bandwidth, np.random.default_rng(outer_seed)
    )
    if inner_slices is None:
        result = _solve_supported(first, second, outer_edges, None)
        if return_point_assignment:
            inner = _exact_point_assignment(first, second, result.assignment)
            return replace(result, point_assignment=inner)
        return result

    size = first.shape[0]
    ranks, order = _inner_orders(first, second, inner_slices, np.random.default_rng(inner_seed))
    assignments = _sliced_inner_assignments(first, second, outer_edges, ranks, order)
    result = _nested_assignment(size, outer_edges, assignments)
    if not return_point_assignment:
        return result

    chosen_edges = np.arange(size, dtype=np.intp) * size + result.assignment
    chosen = _sliced_inner_assignments(first, second, chosen_edges, ranks, order)
    inner = np.stack([assignment for _, assignment, _ in chosen])
    return replace(result, point_assignment=inner)
