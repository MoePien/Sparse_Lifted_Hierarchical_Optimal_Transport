"""Input normalization for collections of empirical measures."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._arrays import real_array, torch_for, weights


@dataclass(frozen=True)
class MetaMeasure:
    """Clouds shaped (N, M, D) or a sequence of (M_i, D) arrays.

    Optional outer weights and per-cloud point weights are normalized
    separately. Both default to uniform weights.
    """

    clouds: Any
    weights: Any = None
    point_weights: Any = None


@dataclass(frozen=True)
class _Batch:
    clouds: tuple
    mass: Any
    uniform: bool
    point_mass: tuple
    point_uniform: tuple
    stacked: Any


def _batches(source, target):
    source, target = (value if isinstance(value, MetaMeasure) else MetaMeasure(value)
                      for value in (source, target))

    def tensor_example(batch):
        if torch_for(batch.clouds):
            return batch.clouds
        if isinstance(batch.clouds, (tuple, list)):
            return next((cloud for cloud in batch.clouds if torch_for(cloud)), None)
        return None

    like = tensor_example(source)
    if like is None:
        like = tensor_example(target)
    if like is not None:
        like = real_array(like)
    first, second = (_batch(value, like) for value in (source, target))
    if first.clouds[0].shape[1] != second.clouds[0].shape[1]:
        raise ValueError("source and target must have the same point dimension")
    return first, second


def _batch(measure, like):
    raw = measure.clouds
    stacked = None
    if isinstance(raw, np.ndarray) or torch_for(raw):
        stacked = real_array(raw, like)
        if stacked.ndim != 3 or not all(stacked.shape):
            raise ValueError("array input must have nonempty shape (clouds, points, dimensions)")
        clouds = tuple(stacked)
        xp = torch_for(stacked) or np
        if not bool(xp.isfinite(stacked).all()):
            raise ValueError("point coordinates must be finite")
    else:
        clouds = tuple(real_array(cloud, like) for cloud in raw)
        if not clouds:
            raise ValueError("expected at least one cloud")
        for cloud in clouds:
            xp = torch_for(cloud) or np
            if cloud.ndim != 2 or not all(cloud.shape):
                raise ValueError("each cloud must have nonempty shape (points, dimensions)")
            if not bool(xp.isfinite(cloud).all()):
                raise ValueError("point coordinates must be finite")
        if any(cloud.shape[1] != clouds[0].shape[1] for cloud in clouds):
            raise ValueError("clouds must have the same point dimension")
        if all(cloud.shape == clouds[0].shape for cloud in clouds):
            stacked = xp.stack(clouds)
    outer, uniform = weights(measure.weights, len(clouds), clouds[0], name="outer weights")
    raw_mass = measure.point_weights
    if raw_mass is None:
        raw_mass = (None,) * len(clouds)
    if len(raw_mass) != len(clouds):
        raise ValueError("point_weights must contain one weight vector per cloud")
    mass, point_uniform = zip(*(weights(value, len(cloud), cloud, name="point weights")
                                for cloud, value in zip(clouds, raw_mass)))
    return _Batch(clouds, outer, uniform, mass, point_uniform, stacked)


def _project_points(batch, directions):
    if batch.stacked is not None:
        return batch.stacked @ directions.T
    return tuple(cloud @ directions.T for cloud in batch.clouds)
