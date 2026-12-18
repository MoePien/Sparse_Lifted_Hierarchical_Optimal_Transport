"""Wasserstein over Wasserstein for uniform empirical point clouds."""

from ._wow import WoWResult, exact_wow, sparse_wow

__all__ = ["WoWResult", "exact_wow", "sparse_wow"]
