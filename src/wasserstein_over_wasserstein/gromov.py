"""Gromov–Wasserstein bounds for discrete measured spaces."""

import numpy as np

from ._arrays import pair, torch_for, weights
from ._measures import MetaMeasure
from .hierarchy import hierarchical_wasserstein


def tlb(source_cost, target_cost, a=None, b=None, *, solver=hierarchical_wasserstein, **solver_options):
    """Evaluate the unfused GW third lower bound with a 1D WoW solver.

    Each input is a nonempty square matrix of pairwise distances or costs
    within one space. Each row becomes a probability measure on the real
    line. Its atom weights and the weights across rows are both the mass
    vector of that space. The mass vectors default to uniform.

    `solver(source, target, **solver_options)` receives two MetaMeasures
    and its result is returned directly. The default computes TLB_2 using
    squared differences between the supplied entries. Other solvers can
    approximate this value or compute sliced distances on the row measures.
    """
    source_cost, target_cost = pair(source_cost, target_cost)
    measures = []
    for matrix, mass, name in ((source_cost, a, "source"), (target_cost, b, "target")):
        if matrix.ndim != 2 or not len(matrix) or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"{name}_cost must be a nonempty square matrix")
        xp = torch_for(matrix) or np
        if not bool(xp.isfinite(matrix).all()) or bool((matrix < 0).any()):
            raise ValueError(f"{name}_cost must contain finite nonnegative values")
        size = len(matrix)
        normalized, _ = weights(mass, size, matrix, name=f"{name} weights")
        point_weights = None if mass is None else (normalized,) * size
        measures.append(MetaMeasure(matrix[..., None], normalized, point_weights))
    return solver(*measures, **solver_options)
