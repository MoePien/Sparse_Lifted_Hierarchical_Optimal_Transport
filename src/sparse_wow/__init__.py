"""Composable Wasserstein over Wasserstein for empirical meta-measures."""

from ._measures import MetaMeasure
from ._wow import WoWResult, exact_wow, sparse_wow
from .costs import InnerCost, inner_cost_matrix
from .gromov import tlb
from .hierarchy import HierarchicalResult, hierarchical_wasserstein
from .slicing import SlicedResult, dsw, sliced_plan, vsw
from .transport import OTResult, OTSolver, POTSolver, solve_ot

__all__ = [
    "HierarchicalResult", "InnerCost", "MetaMeasure", "OTResult", "OTSolver", "POTSolver",
    "SlicedResult", "WoWResult", "dsw", "exact_wow", "hierarchical_wasserstein",
    "inner_cost_matrix", "sliced_plan", "solve_ot", "sparse_wow", "tlb", "vsw",
]
