"""Small NumPy/PyTorch interop helpers. Import PyTorch only for tensor inputs."""

import sys

import numpy as np
from scipy.spatial.distance import cdist

from ._wow import _kernels


def torch_for(*values):
    torch = sys.modules.get("torch")
    if torch is not None and any(torch.is_tensor(value) for value in values):
        return torch
    return None


def as_numpy(value):
    if torch_for(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def real_array(value, like=None):
    if like is not None and not torch_for(like) and torch_for(value):
        value = as_numpy(value)
    torch = torch_for(like, value)
    if torch:
        if not torch.is_tensor(value):
            value = torch.as_tensor(value, device=like.device)
        if value.is_complex():
            raise ValueError("expected real values")
        if like is not None:
            return value.to(like)
        return value if value.dtype in (torch.float32, torch.float64) else value.float()
    if np.iscomplexobj(value):
        raise ValueError("expected real values")
    return np.asarray(value, dtype=np.float64)


def pair(first, second):
    if torch_for(second) and not torch_for(first):
        second = real_array(second)
        return real_array(first, second), second
    first = real_array(first)
    return first, real_array(second, first)


def weights(value, length, like, *, name="weights"):
    """Return probability weights and whether the uniform fast path applies."""
    torch = torch_for(like)
    if value is None:
        if torch:
            return like.new_full((length,), 1 / length), True
        return np.full(length, 1 / length), True
    value = real_array(value, like)
    xp = torch or np
    if value.shape != (length,) or not bool(xp.isfinite(value).all()) or bool((value < 0).any()):
        raise ValueError(f"{name} must have {length} finite nonnegative entries")
    scale = value.max()
    if not bool(scale > 0):
        raise ValueError(f"{name} must have positive total mass")
    uniform = bool((value == scale).all())
    value = value / scale
    return value / value.sum(), uniform


def squared_euclidean(first, second, rows=None, cols=None):
    """Squared Euclidean costs for a full matrix or for selected pairs."""
    torch = torch_for(first)
    if rows is not None:
        if (not torch and _kernels is not None and hasattr(_kernels, "squared_edges")
                and max(len(first), len(second)) <= np.iinfo(np.intc).max):
            output = np.empty(len(rows))
            first, second = (np.require(points, dtype=np.float64, requirements=("C", "A"))
                             for points in (first, second))
            rows, cols = (np.require(ids, dtype=np.intc, requirements=("C", "A")) for ids in (rows, cols))
            _kernels.squared_edges(first, second, rows, cols, output)
            return output
        delta = first[rows] - second[cols]
        if torch:
            return delta.square().sum(dim=-1)
        return np.einsum("ij,ij->i", delta, delta)
    if torch:
        return torch.cdist(first, second, compute_mode="donot_use_mm_for_euclid_dist").square()
    return cdist(first, second, metric="sqeuclidean")


def sqrt_cost(cost):
    torch = torch_for(cost)
    if torch:
        # Select a zero gradient at the origin without evaluating sqrt'(0).
        positive = cost > 0
        safe = torch.where(positive, cost, torch.ones_like(cost))
        return torch.where(positive, safe.sqrt(), torch.zeros_like(cost))
    return np.sqrt(max(cost, 0.0))
