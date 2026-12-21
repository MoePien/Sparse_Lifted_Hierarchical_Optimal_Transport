"""Balanced optimal transport on a dense cost matrix or a sliced support."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment, linprog
from scipy.special import logsumexp

from ._arrays import as_numpy, pair, real_array, torch_for, weights
from ._wow import _count, _kernels, _supported_assignment


@dataclass(frozen=True)
class OTSolver:
    """Solver settings. Epsilon is in the units of the supplied cost matrix."""

    method: str = "exact"
    epsilon: float = 0.1
    max_iter: int = 1000
    tol: float = 1e-6
    slices: int = 32
    differentiate_plan: bool = False

    def __post_init__(self):
        if self.method not in ("exact", "sinkhorn", "support", "sinkslot"):
            raise ValueError(f"unknown OT solver {self.method!r}")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be finite and positive")
        _count(self.max_iter, "max_iter")
        _count(self.slices, "slices")

    @property
    def sparse(self):
        return self.method in ("support", "sinkslot")


@dataclass(frozen=True)
class POTSolver:
    """Balanced dense OT using Python Optimal Transport (`ot.solve`).

    With `reg=None` solve exact OT. A positive `reg` uses KL-regularized
    Sinkhorn with the independent coupling as its reference.
    """

    reg: float | None = None
    tol: float = 1e-6
    max_iter: int | None = None
    differentiate_plan: bool = False

    method = "pot"
    sparse = False

    def __post_init__(self):
        if self.reg is not None and (not np.isfinite(self.reg) or self.reg <= 0):
            raise ValueError("POT regularization must be finite and positive or None")
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be finite and positive")
        if self.max_iter is not None:
            _count(self.max_iter, "max_iter")
        if self.differentiate_plan and self.reg is None:
            raise ValueError("differentiating a POT plan requires positive regularization")


@dataclass(frozen=True)
class OTResult:
    """Transport cost, optimized objective, coupling, and marginal diagnostics."""

    cost: Any
    objective: Any
    plan: Any
    iterations: int
    marginal_error: float
    converged: bool


def _solver(settings):
    return settings if isinstance(settings, (OTSolver, POTSolver)) else OTSolver(settings)


def _plan(rows, cols, mass, shape):
    torch = torch_for(mass)
    if torch:
        return torch.sparse_coo_tensor(torch.stack((rows, cols)), mass, shape).coalesce()
    return sparse.csr_matrix((mass, (rows, cols)), shape=shape)


def _edges(plan):
    torch = torch_for(plan)
    if torch:
        if plan.layout != torch.strided:
            plan = plan.to_sparse_coo().coalesce()
            rows, cols = plan.indices()
            return rows, cols, plan.values()
        rows, cols = torch.nonzero(plan, as_tuple=True)
        return rows, cols, plan[rows, cols]
    if sparse.issparse(plan):
        plan = plan.tocsr(copy=True)
        plan.sum_duplicates()
        plan.eliminate_zeros()
        plan.sort_indices()
        coo = plan.tocoo()
        return coo.row, coo.col, coo.data
    plan = np.asarray(plan)
    rows, cols = np.nonzero(plan)
    return rows, cols, plan[rows, cols]


def _sum_by(values, index, length):
    if torch_for(values):
        return values.new_zeros(length).scatter_add(0, index, values)
    return np.bincount(index, weights=values, minlength=length)


def _marginal_error(a, b, row_mass, col_mass):
    row_error, col_error = abs(a - row_mass).max(), abs(b - col_mass).max()
    if torch_for(row_error):
        return float(row_error.detach().maximum(col_error.detach()))
    return max(float(row_error), float(col_error))


def _support(prior, shape, like):
    if getattr(prior, "shape", None) is None:
        prior = np.asarray(prior)
    if prior.shape != shape:
        raise ValueError(f"prior must have shape {shape}")
    rows, cols, mass = _edges(prior)
    mass = real_array(as_numpy(mass) if not torch_for(like) else mass, like)
    torch = torch_for(like)
    if torch:
        rows = torch.as_tensor(rows, device=like.device, dtype=torch.long)
        cols = torch.as_tensor(cols, device=like.device, dtype=torch.long)
    else:
        rows, cols = as_numpy(rows).astype(np.intp), as_numpy(cols).astype(np.intp)
    xp = torch or np
    if not bool(xp.isfinite(mass).all()) or bool((mass < 0).any()):
        raise ValueError("prior must have finite nonnegative entries")
    positive = mass > 0
    return rows[positive], cols[positive], mass[positive]


def _lp(cost, a, b, rows, cols):
    count = len(rows)
    if count == 0:
        raise ValueError("support has no feasible coupling")
    variables = np.arange(count)
    constraints = sparse.coo_matrix(
        (np.ones(2 * count), (np.r_[rows, len(a) + cols], np.tile(variables, 2))),
        shape=(len(a) + len(b), count),
    ).tocsc()
    scale = np.abs(cost).max()
    result = linprog(cost / scale if scale else cost, A_eq=constraints,
                     b_eq=np.r_[a, b], bounds=(0, None), method="highs",
                     options={"primal_feasibility_tolerance": 1e-10,
                              "dual_feasibility_tolerance": 1e-10})
    if not result.success:
        raise ValueError(f"transport LP failed: {result.message}")
    return result.x


def _unregularized(cost, a, b, uniform, rows, cols, return_plan, tol):
    shape = (len(a), len(b))
    values, a_cpu, b_cpu = map(as_numpy, (cost, a, b))
    restricted = rows is not None
    torch = torch_for(cost)
    if restricted:
        row_ids, col_ids = (as_numpy(ids).astype(np.intp) for ids in (rows, cols))
        if uniform and (len(rows) > shape[0] or (
            len(rows) == shape[0] and len(np.unique(col_ids)) == len(np.unique(row_ids)) == shape[0]
        )):
            ids = row_ids * shape[1] + col_ids
            scale = np.abs(values).max()
            scaled = values / scale if scale else values
            try:
                _, assignment = _supported_assignment(shape[0], ids, scaled - scaled.min())
            except ValueError as error:
                raise ValueError("support has no feasible coupling") from error
            selected = np.searchsorted(ids, np.arange(shape[0]) * shape[1] + assignment)
            mass = np.full(shape[0], 1 / shape[0])
        else:
            solution = _lp(values, a_cpu, b_cpu, row_ids, col_ids)
            selected = np.flatnonzero(solution)
            mass = solution[selected]
        if torch:
            selected = torch.as_tensor(selected, device=cost.device)
        rows, cols = rows[selected], cols[selected]
        chosen = cost[selected]
    else:
        if uniform:
            rows, cols = linear_sum_assignment(values)
            mass = np.full(len(rows), 1 / len(rows))
        else:
            rows, cols = np.indices(shape).reshape(2, -1)
            solution = _lp(values.ravel(), a_cpu, b_cpu, rows, cols)
            positive = solution > 0
            rows, cols, mass = rows[positive], cols[positive], solution[positive]
        if torch:
            rows = torch.as_tensor(rows, device=cost.device)
            cols = torch.as_tensor(cols, device=cost.device)
        chosen = cost[rows, cols]
    mass = real_array(mass, cost)
    transport_cost = (chosen * mass).sum()
    plan = None
    if return_plan:
        if restricted:
            plan = _plan(rows, cols, mass, shape)
        else:
            plan = cost.new_zeros(shape) if torch else np.zeros(shape)
            plan[rows, cols] = mass
    error = _marginal_error(a, b, _sum_by(mass, rows, shape[0]), _sum_by(mass, cols, shape[1]))
    return OTResult(transport_cost, transport_cost, plan, 0, error, error <= tol)


def _segments(index, length):
    order = np.argsort(index, kind="stable")
    counts = np.bincount(index, minlength=length)
    offsets = np.r_[0, np.cumsum(counts)]
    if _kernels is not None and hasattr(_kernels, "segment_logsumexp") and len(index) <= np.iinfo(np.intc).max:
        offsets = offsets.astype(np.intc)

        def reduce(values):
            output = np.empty(length)
            _kernels.segment_logsumexp(offsets, values[order], output)
            return output
    else:
        active = counts > 0
        starts = offsets[:-1][active]
        groups = np.repeat(np.arange(len(starts)), counts[active])

        def reduce(values):
            output = np.zeros(length)
            if len(starts):
                values = values[order]
                maximum = np.maximum.reduceat(values, starts)
                total = np.add.reduceat(np.exp(values - maximum[groups]), starts)
                output[active] = maximum + np.log(total)
            return output
    return reduce


def _torch_segments(index, length, torch):
    def reduce(values):
        maximum = values.new_full((length,), -torch.inf)
        maximum.scatter_reduce_(0, index, values.detach(), reduce="amax")
        totals = _sum_by((values - maximum[index]).exp(), index, length)
        safe = torch.where(totals > 0, totals, 1)
        return torch.where(totals > 0, maximum + safe.log(), 0)
    return reduce


def _scale_kernel(kernel, a, b, settings, rows, cols):
    """Scale with compiled matrix-vector products when the Gibbs kernel is well scaled."""
    data = np.exp(kernel)
    matrix = data if rows is None else sparse.csr_matrix((data, (rows, cols)), shape=(len(a), len(b)))
    transpose = matrix.T
    active_a, active_b = a > 0, b > 0
    u = np.zeros_like(a)
    v = (b > 0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for iteration in range(1, settings.max_iter + 1):
            np.divide(a, matrix @ v, out=u, where=active_a)
            np.divide(b, transpose @ u, out=v, where=active_b)
            if iteration == 1 or iteration % 10 == 0 or iteration == settings.max_iter:
                row_mass = u * (matrix @ v)
                col_mass = v * (transpose @ u)
                if not (np.isfinite(row_mass).all() and np.isfinite(col_mass).all()):
                    return None
                error = _marginal_error(a, b, row_mass, col_mass)
                if error <= settings.tol:
                    break
        mass = (u[:, None] * data) * v[None, :] if rows is None else (u[rows] * data) * v[cols]
    if not np.isfinite(mass).all():
        return None
    log_p = np.full_like(mass, -np.inf)
    np.log(mass, out=log_p, where=mass > 0)
    return mass, log_p, iteration, error


def _sinkhorn(cost, a, b, settings, rows, cols, reference, return_plan):
    torch = torch_for(cost)
    xp = torch or np
    restricted = rows is not None
    fixed = torch is not None and not settings.differentiate_plan
    if fixed:
        kernel_cost, a, b = cost.detach(), a.detach(), b.detach()
    else:
        kernel_cost = cost
    log_a = xp.log(xp.where(a > 0, a, 1))
    log_b = xp.log(xp.where(b > 0, b, 1))
    if restricted:
        if fixed:
            reference = reference.detach()
        log_reference = xp.log(reference)
        if torch:
            row_reduce, col_reduce = (_torch_segments(ids, length, torch)
                                      for ids, length in ((rows, len(a)), (cols, len(b))))
        else:
            row_reduce, col_reduce = _segments(rows, len(a)), _segments(cols, len(b))

        def row_lse(kernel, v):
            return row_reduce(kernel + v[cols])

        def col_lse(kernel, u):
            return col_reduce(kernel + u[rows])

        def log_mass(kernel, u, v):
            return kernel + u[rows] + v[cols]

        def error(mass):
            return _marginal_error(a, b, _sum_by(mass, rows, len(a)), _sum_by(mass, cols, len(b)))
    else:
        log_reference = log_a[:, None] + log_b[None, :]
        if torch:
            lse = torch.logsumexp
        else:
            lse = logsumexp

        def row_lse(kernel, v):
            return lse(kernel + v[None, :], 1)

        def col_lse(kernel, u):
            return lse(kernel + u[:, None], 0)

        def log_mass(kernel, u, v):
            return kernel + u[:, None] + v[None, :]

        def error(mass):
            return _marginal_error(a, b, mass.sum(1), mass.sum(0))

    # Shift all costs by a common constant before scaling.
    kernel = log_reference - (kernel_cost - kernel_cost.min()) / settings.epsilon
    if not bool(xp.isfinite(kernel).all()):
        raise ValueError("cost range divided by epsilon must be finite")
    scaled = _scale_kernel(kernel, a, b, settings, rows, cols) if not torch and kernel.min() >= -80 else None
    if scaled is not None:
        mass, log_p, iteration, marginal_error = scaled
    else:
        v = xp.where(b > 0, xp.zeros_like(b), -xp.inf)
        for iteration in range(1, settings.max_iter + 1):
            u = xp.where(a > 0, log_a - row_lse(kernel, v), -xp.inf)
            v = xp.where(b > 0, log_b - col_lse(kernel, u), -xp.inf)
            if iteration == 1 or iteration % 10 == 0 or iteration == settings.max_iter:
                log_p = log_mass(kernel, u, v)
                mass = xp.exp(log_p)
                marginal_error = error(mass)
                if marginal_error <= settings.tol:
                    break

    transport_cost = (mass * cost).sum()
    log_ratio = xp.where(mass > 0, log_p - log_reference, 0)
    objective = transport_cost + settings.epsilon * (mass * log_ratio).sum()
    plan = None
    if return_plan:
        plan = _plan(rows, cols, mass, (len(a), len(b))) if restricted else mass
    return OTResult(transport_cost, objective, plan, iteration, marginal_error,
                    marginal_error <= settings.tol)


def _solve_pot(cost, a, b, settings, return_plan):
    try:
        import ot
    except ModuleNotFoundError as error:
        if error.name != "ot":
            raise
        raise ImportError("POTSolver requires Python Optimal Transport. Install wasserstein-over-wasserstein[pot].") from error

    torch = torch_for(cost)
    xp = torch or np
    rows = (a > 0).nonzero(as_tuple=True)[0] if torch else np.flatnonzero(a)
    cols = (b > 0).nonzero(as_tuple=True)[0] if torch else np.flatnonzero(b)
    has_zeros = (len(rows), len(cols)) != cost.shape
    active_cost = cost[rows[:, None], cols] if has_zeros else cost
    if has_zeros:
        a = a[rows]
        b = b[cols]
    fixed = torch is not None and not settings.differentiate_plan
    matrix, source, target = (
        (active_cost.detach(), a.detach(), b.detach()) if fixed else (active_cost, a, b)
    )
    solved = ot.solve(matrix, source, target, reg=settings.reg, max_iter=settings.max_iter,
                      tol=settings.tol, grad="detach" if fixed else "autodiff")
    mass = solved.plan
    if not bool(xp.isfinite(mass).all()) or bool((mass < 0).any()):
        raise ValueError("POT returned invalid transport masses")
    transport_cost = (mass * active_cost).sum()
    objective = transport_cost + (solved.value - solved.value_linear) if fixed else solved.value
    error = _marginal_error(a, b, mass.sum(1), mass.sum(0))
    plan = None
    if return_plan:
        if has_zeros:
            plan = cost.new_zeros(cost.shape) if torch else np.zeros(cost.shape)
            plan[rows[:, None], cols] = mass
        else:
            plan = mass
    iterations = (solved.log or {}).get("niter")
    converged = error <= settings.tol and solved.status in (None, "Converged")
    return OTResult(transport_cost, objective, plan,
                    0 if iterations is None else int(iterations) + 1, error, converged)


def solve_ot(cost, a=None, b=None, *, solver="exact", prior=None, shape=None, return_plan=True):
    """Solve balanced OT with weights normalized to probability vectors.

    Supply a dense cost matrix or a callable `cost(rows, cols)` returning one
    value per edge. A callable needs `shape=(len(a), len(b))` or a prior.
    `support` minimizes the linear cost on positive prior entries. `sinkslot`
    uses a feasible prior coupling there. Dense `sinkhorn` uses the independent
    coupling as its KL reference. Sparse modes return CSR or torch COO plans.
    Pass `POTSolver()` to use Python Optimal Transport for a dense problem.
    """
    settings = _solver(solver)
    lazy = callable(cost)
    if lazy:
        shape = shape if shape is not None else getattr(prior, "shape", None)
        if shape is None:
            raise ValueError("a callable cost needs a shape or a prior array")
        tensor = next((value for value in (a, b, prior) if torch_for(value)), None)
        # A tensor weight or prior places index arrays on the appropriate device.
        like = real_array(tensor) if tensor is not None else np.empty(0)
    else:
        cost = real_array(cost)
        like, shape = cost, cost.shape
    if len(shape) != 2 or not all(shape):
        raise ValueError("expected a nonempty two-dimensional cost shape")
    shape = tuple(_count(length, "cost dimension") for length in shape)
    a, uniform_a = weights(a, shape[0], like, name="source weights")
    b, uniform_b = weights(b, shape[1], like, name="target weights")
    rows = cols = reference = None
    if settings.sparse:
        if prior is None:
            raise ValueError(f"{settings.method} requires a prior plan or support mask")
        rows, cols, reference = _support(prior, shape, like)
        if settings.method == "sinkslot":
            error = _marginal_error(a, b, _sum_by(reference, rows, len(a)), _sum_by(reference, cols, len(b)))
            if error > 1e-6:
                raise ValueError("SinkSLOT prior must have the prescribed probability marginals")
            active = (a[rows] > 0) & (b[cols] > 0)
            rows, cols, reference = rows[active], cols[active], reference[active]
        cost = cost(rows, cols) if lazy else cost[rows, cols]
    elif prior is not None:
        raise ValueError("a prior is only used by support and sinkslot")
    elif lazy:
        torch = torch_for(like)
        if torch:
            row_ids = torch.arange(shape[0], device=like.device).repeat_interleave(shape[1])
            col_ids = torch.arange(shape[1], device=like.device).repeat(shape[0])
        else:
            row_ids, col_ids = np.indices(shape).reshape(2, -1)
        cost = real_array(cost(row_ids, col_ids)).reshape(shape)
    cost, a = pair(cost, a)
    b = real_array(b, cost)
    torch = torch_for(cost)
    if rows is not None and torch and not torch_for(rows):
        rows = torch.as_tensor(rows, device=cost.device, dtype=torch.long)
        cols = torch.as_tensor(cols, device=cost.device, dtype=torch.long)
        reference = real_array(reference, cost)
    if cost.shape != ((len(rows),) if settings.sparse else shape) or not bool((torch or np).isfinite(cost).all()):
        raise ValueError("cost must have one finite value for each requested edge")
    if isinstance(settings, POTSolver):
        return _solve_pot(cost, a, b, settings, return_plan)
    if settings.method in ("exact", "support"):
        uniform = shape[0] == shape[1] and uniform_a and uniform_b
        return _unregularized(cost, a, b, uniform, rows, cols, return_plan, settings.tol)
    return _sinkhorn(cost, a, b, settings, rows, cols, reference, return_plan)
