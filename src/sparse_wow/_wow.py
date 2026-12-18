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


def _solve_supported(
    first: FloatArray,
    second: FloatArray,
    outer_edges: IntArray,
    inner_support: Iterable[IntArray] | None,
) -> WoWResult:
    size, points, _ = first.shape
    outer_costs = np.empty(outer_edges.size)
    ground_edges = 0
    supports = iter(inner_support) if inner_support is not None else None
    for offset, edge in enumerate(outer_edges):
        i, j = divmod(int(edge), size)
        if supports is None:
            outer_costs[offset] = _exact_inner_assignment(first[i], second[j])[0]
            ground_edges += points * points
            continue
        edges = next(supports)
        outer_costs[offset] = _supported_inner_assignment(first[i], second[j], edges)[0]
        ground_edges += edges.size
    cost, assignment = _supported_assignment(size, outer_edges, outer_costs)
    return WoWResult(cost, assignment, outer_edges.size, ground_edges)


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
    supports = None
    if inner_slices is not None:
        first_ranks, second_order = _inner_orders(
            first, second, inner_slices, np.random.default_rng(inner_seed)
        )
        supports = _inner_support(outer_edges, first.shape[0], first_ranks, second_order)
    result = _solve_supported(first, second, outer_edges, supports)
    if not return_point_assignment:
        return result
    if inner_slices is None:
        inner = _exact_point_assignment(first, second, result.assignment)
    else:
        chosen_edges = np.arange(first.shape[0], dtype=np.intp) * first.shape[0] + result.assignment
        chosen_supports = _inner_support(chosen_edges, first.shape[0], first_ranks, second_order)
        inner = np.stack([
            _supported_inner_assignment(x, second[j], edges)[1]
            for x, j, edges in zip(first, result.assignment, chosen_supports)
        ])
    return replace(result, point_assignment=inner)
