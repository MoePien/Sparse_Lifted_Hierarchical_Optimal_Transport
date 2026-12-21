"""Sliced 1-D transport, double slicing, and vertical slicing."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import cholesky

from ._arrays import pair, real_array, sqrt_cost, torch_for, weights
from ._measures import _batches, _project_points
from ._wow import _count, _directions
from .transport import _plan


@dataclass(frozen=True)
class SlicedResult:
    """Mean squared projected cost and optional mean lifted outer coupling."""

    squared_cost: Any
    plan: Any = None

    @property
    def distance(self):
        return sqrt_cost(self.squared_cost)


def _sort(array):
    torch = torch_for(array)
    return torch.sort(array, stable=True).values if torch else np.sort(array, kind="stable")


def _argsort(array):
    torch = torch_for(array)
    return torch.argsort(array, stable=True) if torch else np.argsort(array, kind="stable")


def _gather(array, ids):
    torch = torch_for(array)
    return torch.gather(array, -1, ids) if torch else np.take_along_axis(array, ids, axis=-1)


def _search(cdf, queries):
    torch = torch_for(cdf)
    if torch:
        return torch.searchsorted(cdf.contiguous(), queries.contiguous(), right=True)
    shape = queries.shape
    cdf = cdf.reshape((int(np.prod(shape[:-1])), cdf.shape[-1]))
    return np.stack([np.searchsorted(row, values, side="right")
                     for row, values in zip(cdf, queries.reshape(-1, shape[-1]))]).reshape(shape)


def _cdf(mass):
    torch = torch_for(mass)
    if torch:
        return mass.cumsum(-1)[..., :-1].clamp(max=1)
    return np.minimum(mass.cumsum(-1)[..., :-1], 1)


def _slice_transport(first, second, a, b, uniform, *, return_plan):
    """Inputs have shape (slices, atoms). Merge CDF breakpoints for exact 1-D OT."""
    torch = torch_for(first)
    xp = torch or np
    size = (first.shape[1], second.shape[1])
    n_slices = first.shape[0]
    if uniform and size[0] == size[1] and not return_plan:
        diff = _sort(first) - _sort(second)
        return SlicedResult((diff * diff).mean())

    row_order, col_order = _argsort(first), _argsort(second)
    if uniform and size[0] == size[1]:
        rows, cols = row_order, col_order
        mass = real_array(np.full((1, size[0]), 1 / size[0]), first)
        mass = mass.expand(rows.shape) if torch else np.broadcast_to(mass, rows.shape)
    else:
        source_cdf, target_cdf = _cdf(a[row_order]), _cdf(b[col_order])
        endpoints = xp.zeros_like(first[:, :1])
        concatenate = torch.cat if torch else np.concatenate
        knots = _sort(concatenate((endpoints, source_cdf, target_cdf, endpoints + 1), -1))
        mass = knots[:, 1:] - knots[:, :-1]
        rows = _gather(row_order, _search(source_cdf, knots[:, :-1]))
        cols = _gather(col_order, _search(target_cdf, knots[:, :-1]))
    delta = _gather(first, rows) - _gather(second, cols)
    squared_cost = (mass * delta * delta).sum() / n_slices
    plan = None
    if return_plan:
        positive = mass > 0
        plan = _plan(rows[positive], cols[positive], mass[positive] / n_slices, size)
    return SlicedResult(squared_cost, plan)


def sliced_plan(source, target, a=None, b=None, *, slices=32, seed=None):
    """Average of lifted 1-D couplings for two point clouds or embedding arrays."""
    first, second = pair(source, target)
    if (first.ndim != 2 or second.ndim != 2 or not all(first.shape)
            or not all(second.shape) or first.shape[1] != second.shape[1]):
        raise ValueError("expected two nonempty (points, dimensions) arrays")
    xp = torch_for(first) or np
    if not bool(xp.isfinite(first).all() and xp.isfinite(second).all()):
        raise ValueError("point coordinates must be finite")
    a, uniform_a = weights(a, len(first), first)
    b, uniform_b = weights(b, len(second), second)
    directions = _directions(np.random.default_rng(seed), _count(slices, "slices"), first.shape[1])
    directions = real_array(directions, first)
    return _slice_transport(directions @ first.T, directions @ second.T, a, b,
                            uniform_a and uniform_b, return_plan=True).plan


def _quantiles(batch, directions, count):
    projections = _project_points(batch, directions)
    if batch.stacked is not None and all(batch.point_uniform):
        points = batch.stacked.shape[1]
        values = _sort(projections.swapaxes(-1, -2))
        if points == count:
            return values
        indices = ((2 * np.arange(count) + 1) * points) // (2 * count)
        torch = torch_for(values)
        if torch:
            indices = torch.as_tensor(indices, device=values.device)
        return values[..., indices]
    result = []
    for projected, mass in zip(projections, batch.point_mass):
        values = projected.T
        torch = torch_for(values)
        order = _argsort(values)
        cdf = _cdf(mass[order])
        grid = real_array((np.arange(count) + 0.5) / count, values)
        grid = grid.expand(len(directions), -1) if torch else np.broadcast_to(grid, (len(directions), count))
        result.append(_gather(values, _gather(order, _search(cdf, grid))))
    return (torch_for(directions) or np).stack(result)


def _quantile_count(first, second, count):
    if count is not None:
        return _count(count, "quantiles")
    return max(map(len, first.clouds + second.clouds))


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _dsw_scores(first, second, *, slices, quantiles=None, bandwidth=0.2, rng):
    slices = _count(slices, "slices")
    bandwidth = _positive(bandwidth, "bandwidth")
    count = _quantile_count(first, second, quantiles)
    grid = (np.arange(count) + 0.5) / count
    with np.errstate(over="ignore"):
        covariance = np.exp(-0.5 * ((grid[:, None] - grid) / bandwidth) ** 2)
    covariance.flat[::count + 1] += 1e-8
    factor = cholesky(covariance, lower=True)
    directions = _directions(rng, slices, first.clouds[0].shape[1])
    functions = rng.standard_normal((slices, count)) @ factor.T / count
    directions, functions = (real_array(value, first.clouds[0]) for value in (directions, functions))
    return tuple((_quantiles(batch, directions, count) * functions).sum(-1).T
                 for batch in (first, second))


def dsw(source, target, *, slices=32, quantiles=None, bandwidth=0.2, seed=None, return_plan=False):
    """Double-sliced Wasserstein with spatial directions and RBF-GP quantile slices."""
    first, second = _batches(source, target)
    x, y = _dsw_scores(first, second, slices=slices, quantiles=quantiles,
                       bandwidth=bandwidth, rng=np.random.default_rng(seed))
    return _slice_transport(x, y, first.mass, second.mass, first.uniform and second.uniform,
                            return_plan=return_plan)


def _vsw_scores(first, second, *, slices, features, bandwidth, rng):
    slices, features = _count(slices, "slices"), _count(features, "features")
    bandwidth = _positive(bandwidth, "bandwidth")
    like = first.clouds[0]
    xp = torch_for(like) or np
    frequencies = rng.standard_normal((features, like.shape[1])) / bandwidth
    phases = rng.uniform(0, 2 * np.pi, features)
    functions = rng.standard_normal((features, slices)) * np.sqrt(2 / features)
    frequencies, phases, functions = (real_array(value, like) for value in (frequencies, phases, functions))
    scores = []
    for batch in (first, second):
        projected = _project_points(batch, frequencies)
        if batch.stacked is not None:
            mass = xp.stack(batch.point_mass)[..., None]
            means = (xp.cos(projected + phases) * mass).sum(-2)
        else:
            means = xp.stack([(xp.cos(cloud + phases) * mass[:, None]).sum(0)
                              for cloud, mass in zip(projected, batch.point_mass)])
        scores.append((means @ functions).T)
    return scores


def vsw(source, target, *, slices=32, features=128, bandwidth=1.0, seed=None, return_plan=False):
    """Vertical sliced Wasserstein using shared random Fourier features of an RBF GP."""
    first, second = _batches(source, target)
    x, y = _vsw_scores(first, second, slices=slices, features=features,
                       bandwidth=bandwidth, rng=np.random.default_rng(seed))
    return _slice_transport(x, y, first.mass, second.mass, first.uniform and second.uniform,
                            return_plan=return_plan)
