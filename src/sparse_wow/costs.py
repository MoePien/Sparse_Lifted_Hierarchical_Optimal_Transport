"""Ground costs and Euclidean embeddings for empirical measures."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._arrays import real_array, squared_euclidean, torch_for, weights
from ._measures import _batches, _project_points
from ._wow import _count, _directions
from .slicing import _quantile_count, _quantiles, _slice_transport
from .transport import _solver, solve_ot


@dataclass(frozen=True)
class InnerCost:
    """Configuration for an inner Wasserstein proxy.

    The linearized cost uses a common empirical reference cloud and a
    barycentric map from that reference, with a configurable OT solver.
    """

    method: str = "bures_diag"
    slices: int = 32
    quantiles: int | None = None
    reference: Any = None
    reference_weights: Any = None
    reference_solver: Any = "exact"
    covariance_jitter: float | None = None

    def __post_init__(self):
        if self.method not in ("bures_diag", "bures_full", "sliced", "linear"):
            raise ValueError(f"unknown inner cost {self.method!r}")
        if self.covariance_jitter is not None and (
            not np.isfinite(self.covariance_jitter) or self.covariance_jitter < 0
        ):
            raise ValueError("covariance_jitter must be finite and nonnegative")
        if self.method == "linear" and self.reference is None:
            raise ValueError("linear Wasserstein needs a shared reference cloud")


def _moments(batch, *, covariance):
    torch = torch_for(batch.mass)
    xp = torch or np

    def moment(centered):
        if covariance:
            return centered.swapaxes(-1, -2) @ centered
        if torch:
            return torch.linalg.vector_norm(centered, dim=-2)
        return np.linalg.norm(centered, axis=-2)

    if batch.stacked is not None:
        mass = xp.stack(batch.point_mass)[..., None]
        mean = (batch.stacked * mass).sum(-2)
        centered = (batch.stacked - mean[:, None, :]) * xp.sqrt(mass)
        return mean, moment(centered)
    means = []
    moments = []
    for cloud, mass in zip(batch.clouds, batch.point_mass):
        mean = (cloud * mass[:, None]).sum(0)
        centered = (cloud - mean) * xp.sqrt(mass[:, None])
        means.append(mean)
        moments.append(moment(centered))
    return xp.stack(means), xp.stack(moments)


def _factors(covariance, jitter):
    torch = torch_for(covariance)
    if torch:
        identity = torch.eye(covariance.shape[-1], dtype=covariance.dtype, device=covariance.device)
        return torch.linalg.cholesky(covariance + jitter * identity)
    if jitter:
        covariance = covariance + jitter * np.eye(covariance.shape[-1])
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    return eigenvectors * np.sqrt(eigenvalues.clip(min=0))[..., None, :]


def _bures_covariance(first, second, rows, cols):
    torch = torch_for(first)
    xp = torch or np
    x, y = first[rows], second[cols]
    cross = y.swapaxes(-1, -2) @ x
    # The optimal orthogonal alignment is held fixed for the envelope gradient.
    u, _, vh = xp.linalg.svd(cross.detach() if torch else cross, full_matrices=False)
    residual = x - y @ (u @ vh)
    return (residual * residual).sum((-2, -1))


def _point_transport(x, y, a, b, uniform, settings, cost, *,
                     projections=None, return_plan=False):
    prior = None
    if settings.sparse:
        x_proj, y_proj = projections
        prior = _slice_transport(x_proj.T, y_proj.T, a, b, uniform, return_plan=True).plan
        evaluate = lambda rows, cols: cost(x, y, rows, cols)
    else:
        evaluate = cost(x, y)
    return solve_ot(evaluate, a, b, solver=settings, prior=prior, return_plan=return_plan)


def _linear_embedding(batch, config, directions):
    torch = torch_for(batch.mass)
    reference = real_array(config.reference, batch.clouds[0])
    if reference.ndim != 2 or not all(reference.shape) or reference.shape[1] != batch.clouds[0].shape[1]:
        raise ValueError("reference must be a nonempty cloud in the same point dimension")
    xp = torch or np
    if not bool(xp.isfinite(reference).all()):
        raise ValueError("reference points must be finite")
    mass, uniform = weights(config.reference_weights, len(reference), reference, name="reference weights")
    # Zero-weight anchors have no effect on the embedding.
    active = mass > 0
    reference, mass = reference[active], mass[active]
    settings = _solver(config.reference_solver)
    embeddings = []
    for cloud, point_mass, point_uniform in zip(batch.clouds, batch.point_mass, batch.point_uniform):
        projections = (reference @ directions.T, cloud @ directions.T) if settings.sparse else None
        result = _point_transport(reference, cloud, mass, point_mass, uniform and point_uniform,
                                  settings, squared_euclidean, projections=projections, return_plan=True)
        if not result.converged:
            raise RuntimeError(f"reference OT did not converge (marginal error {result.marginal_error:g})")
        if torch and settings.sparse:
            mapped = torch.sparse.mm(result.plan, cloud)
        else:
            mapped = result.plan @ cloud
        displacement = mapped / mass[:, None] - reference
        embeddings.append((displacement * xp.sqrt(mass[:, None])).reshape(-1))
    return xp.stack(embeddings)


def _proxy(first, second, config, rng):
    if config.method == "bures_diag":
        xp = torch_for(first.mass) or np
        concatenate = xp.cat if torch_for(first.mass) else np.concatenate
        x, y = (concatenate(_moments(batch, covariance=False), -1) for batch in (first, second))
    elif config.method == "sliced":
        count = _quantile_count(first, second, config.quantiles)
        slices = _count(config.slices, "slices")
        directions = real_array(_directions(rng, slices, first.clouds[0].shape[1]), first.clouds[0])
        x, y = (_quantiles(batch, directions, count).reshape(len(batch.clouds), -1) / np.sqrt(count * slices)
                for batch in (first, second))
    elif config.method == "linear":
        settings = _solver(config.reference_solver)
        directions = real_array(_directions(rng, settings.slices, first.clouds[0].shape[1]),
                                first.clouds[0]) if settings.sparse else None
        x, y = (_linear_embedding(batch, config, directions) for batch in (first, second))
    else:
        x, x_cov = _moments(first, covariance=True)
        y, y_cov = _moments(second, covariance=True)
        torch = torch_for(x)
        jitter = config.covariance_jitter
        if torch and jitter is None:
            scale = torch.maximum(x_cov.detach().amax(), y_cov.detach().amax()).clamp(min=1)
            jitter = 1e-6 * scale
        x_factor, y_factor = (_factors(cov, jitter) for cov in (x_cov, y_cov))

        def cost(rows=None, cols=None):
            shape = (len(x), len(y)) if rows is None else (len(rows),)
            if rows is None:
                if torch:
                    rows = torch.arange(len(x), device=x.device).repeat_interleave(len(y))
                    cols = torch.arange(len(y), device=x.device).repeat(len(x))
                else:
                    rows, cols = np.indices(shape).reshape(2, -1)
            means = squared_euclidean(x, y, rows, cols)
            if not len(rows):
                return means.reshape(shape)
            # Bound the workspace for batched matrix products and SVDs.
            chunk = max(1, 200_000 // (x.shape[1] ** 2))
            covariances = []
            for start in range(0, len(rows), chunk):
                part = slice(start, start + chunk)
                covariances.append(_bures_covariance(x_factor, y_factor, rows[part], cols[part]))
            combined = torch.cat(covariances) if torch else np.concatenate(covariances)
            return (means + combined).reshape(shape)

        return cost
    return lambda rows=None, cols=None: squared_euclidean(x, y, rows, cols)


def inner_cost_matrix(source, target, *, cost="bures_diag", seed=None):
    """Compute a dense matrix of squared inner proxy costs."""
    first, second = _batches(source, target)
    config = cost if isinstance(cost, InnerCost) else InnerCost(cost)
    return _proxy(first, second, config, np.random.default_rng(seed))()
