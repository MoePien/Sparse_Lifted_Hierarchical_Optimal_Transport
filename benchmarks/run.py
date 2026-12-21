"""Reproduce the exact, sliced-support and random-support comparisons."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from wasserstein_over_wasserstein import sparse_wow
from wasserstein_over_wasserstein._wow import (
    _dense_assignment,
    _dense_outer_costs,
    _outer_support,
    _supported_assignment,
)

FAMILIES = ("perturbed", "deformed", "mixture", "gaussian")
CASES = (
    ("deformed", 64, 64),
    ("deformed", 64, 128),
    ("perturbed", 64, 128),
    ("mixture", 64, 128),
    ("gaussian", 64, 64),
    ("gaussian", 64, 128),
    ("deformed", 128, 128),
    ("deformed", 64, 256),
    ("deformed", 256, 64),
    ("gaussian", 128, 128),
    ("gaussian", 64, 256),
    ("gaussian", 256, 64),
)


def make_data(family: str, size: int, points: int, seed: int):
    rng = np.random.default_rng(seed)
    shape = (size, points, 3)
    if family == "gaussian":
        return rng.standard_normal(shape), rng.standard_normal(shape)

    template = rng.normal(size=(points, 3)) * [1.0, 0.6, 0.35]
    clouds = np.broadcast_to(template, shape).copy()
    if family == "mixture":
        labels = rng.integers(0, 3, size=size)
        templates = np.stack(
            (template, template[:, [1, 2, 0]], np.tanh(template) * [1, 2, 4])
        )
        clouds = templates[labels]
    if family in ("deformed", "mixture"):
        transforms = np.eye(3) + rng.normal(0, 0.28, size=(size, 3, 3))
        clouds = clouds @ transforms
        clouds += rng.normal(0, 0.2, size=(size, 1, 3)) * np.sin(2 * clouds)
    clouds += rng.normal(0, 0.5, size=(size, 1, 3))
    perturbation = 0.22 if family == "mixture" else 0.15
    first = clouds + rng.normal(0, perturbation, size=shape)
    second = clouds + rng.normal(0, perturbation, size=shape)
    point_indices = np.broadcast_to(np.arange(points), (size, points))
    first = np.take_along_axis(first, rng.permuted(point_indices, axis=1)[..., None], axis=1)
    second = np.take_along_axis(second, rng.permuted(point_indices, axis=1)[..., None], axis=1)
    return first, second[rng.permutation(size)]


def random_support(size: int, edge_count: int, rng: np.random.Generator):
    """Include a uniform random permutation, then sample unused edges."""
    permutation = size * np.arange(size) + rng.permutation(size)
    ranks = rng.choice(size * size - size, edge_count - size, replace=False)
    extra = ranks + np.searchsorted(permutation - np.arange(size), ranks, side="right")
    return np.sort(np.concatenate((permutation, extra)))


def masked_assignment(size, edges, values):
    matrix = np.full((size, size), np.inf)
    matrix.ravel()[edges] = values
    return _dense_assignment(matrix)[0]


def random_nested_cost(first, second, outer_edges, budgets, rng):
    size, points, _ = first.shape
    values = np.empty(outer_edges.size)
    for offset, (edge, budget) in enumerate(zip(outer_edges, rng.permutation(budgets))):
        i, j = divmod(int(edge), size)
        support = random_support(points, budget, rng)
        delta = first[i, support // points] - second[j, support % points]
        costs = np.einsum("ij,ij->i", delta, delta)
        values[offset] = masked_assignment(points, support, costs)
    return masked_assignment(size, outer_edges, values)


def timed(call):
    start = perf_counter()
    result = call()
    return result, perf_counter() - start


def run_case(family, size, points, seed, outer_slices, inner_slices, repeats, sparse_first):
    first, second = make_data(family, size, points, seed)
    support_seed = 10_000 + seed

    def dense():
        costs = _dense_outer_costs(first, second)
        return costs, _dense_assignment(costs)[0]

    def sparse():
        return sparse_wow(first, second, outer_slices=outer_slices, inner_slices=inner_slices,
                          seed=support_seed)

    if sparse_first:
        result, sparse_seconds = timed(sparse)
        (costs, optimum), dense_seconds = timed(dense)
    else:
        (costs, optimum), dense_seconds = timed(dense)
        result, sparse_seconds = timed(sparse)

    outer_seed = np.random.SeedSequence(support_seed).spawn(2)[0]
    outer_edges = _outer_support(first, second, outer_slices, 0.2, np.random.default_rng(outer_seed))
    assert outer_edges.size == result.outer_edges
    flat_costs = costs.ravel()
    dsw_outer = _supported_assignment(size, outer_edges, flat_costs[outer_edges])[0]
    random_outer_costs = []
    random_both_costs = []
    rng = np.random.default_rng(20_000 + seed)
    base_budget, remainder = divmod(result.ground_edges, result.outer_edges)
    budgets = np.full(result.outer_edges, base_budget, dtype=np.intp)
    budgets[:remainder] += 1
    for _ in range(repeats):
        random_outer = random_support(size, result.outer_edges, rng)
        random_outer_costs.append(masked_assignment(size, random_outer, flat_costs[random_outer]))
        random_both_costs.append(random_nested_cost(first, second, random_outer, budgets, rng))

    method_costs = {
        "dsw_sw": result.squared_cost,
        "dsw_outer_exact_inner": dsw_outer,
        "random_outer_exact_inner": float(np.mean(random_outer_costs)),
        "random_support_both": float(np.mean(random_both_costs)),
        "random_assignment_exact_inner": float(costs.mean()),
    }
    return {
        "family": family, "measures": size, "points": points, "seed": seed,
        "exact_squared_cost": optimum, "squared_costs": method_costs,
        "relative_error_percent": {
            name: 100 * (value - optimum) / optimum if optimum > 0 else None
            for name, value in method_costs.items()
        },
        "dense_seconds": dense_seconds, "sparse_seconds": sparse_seconds,
        "speedup": dense_seconds / sparse_seconds,
        "outer_edges": result.outer_edges, "ground_edges": result.ground_edges,
        "outer_fraction": result.outer_edges / size**2,
        "ground_fraction": result.ground_edges / (size * points)**2,
        "random_baseline_solver": "dense masked",
        "random_outer_exact_inner_trials": random_outer_costs,
        "random_support_both_trials": random_both_costs,
    }


def parse_case(value):
    try:
        family, size, points = value.split(":")
        size, points = int(size), int(points)
        if family in FAMILIES and min(size, points) > 0:
            return family, size, points
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected FAMILY:N:M with a positive N and M")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=parse_case, action="append", help="repeat FAMILY:N:M to select cases")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--large-seeds", nargs="+", type=int, default=[0],
                        help="seeds for cases with at least 16,384 points per collection")
    parser.add_argument("--outer-slices", type=int, default=32)
    parser.add_argument("--inner-slices", type=int, default=32)
    parser.add_argument("--random-repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results.json"))
    parser.add_argument("--resume", action="store_true", help="keep compatible runs from the output file")
    args = parser.parse_args()
    if min(args.outer_slices, args.inner_slices, args.random_repeats) < 1 or min(args.seeds + args.large_seeds) < 0:
        parser.error("slice counts and repeats must be positive, and seeds must be nonnegative")
    cases = args.case or CASES

    jobs = [
        ((family, size, points, seed), bool(order % 2))
        for family, size, points in cases
        for order, seed in enumerate(args.large_seeds if size * points >= 16_384 else args.seeds)
    ]
    report = {
        "runtime": {
            "platform": platform.platform(),
            "processor": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "blas_threads": 1,
        },
        "parameters": {
            "outer_slices": args.outer_slices, "inner_slices": args.inner_slices,
            "seeds": args.seeds, "large_seeds": args.large_seeds, "random_repeats": args.random_repeats,
            "cases": cases,
        },
        "runs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prior = {}
    if args.resume and args.output.exists():
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        parameters = ("outer_slices", "inner_slices", "random_repeats")
        if existing["runtime"] != report["runtime"] or any(
            existing["parameters"][key] != report["parameters"][key] for key in parameters
        ):
            parser.error("existing results used a different runtime or solver configuration")
        for row in existing["runs"]:
            row.setdefault("random_baseline_solver", "CSR")
            prior[row["family"], row["measures"], row["points"], row["seed"]] = row
    with threadpool_limits(limits=1):
        warmup = make_data("deformed", 4, 8, 0)
        _dense_outer_costs(*warmup)
        sparse_wow(*warmup, outer_slices=2, inner_slices=2, seed=0)
        for job, sparse_first in jobs:
            family, size, points, seed = job
            if job not in prior:
                prior[job] = run_case(family, size, points, seed, args.outer_slices,
                                      args.inner_slices, args.random_repeats, sparse_first)
            row = prior[job]
            report["runs"] = [prior[key] for key, _ in jobs if key in prior]
            temporary = args.output.with_suffix(".tmp")
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(args.output)
            error = row["relative_error_percent"]["dsw_sw"]
            formatted_error = f"{error:.1f}% error" if error is not None else "zero exact cost"
            print(f"{family:9} N={size:3} m={points:3} seed={seed}: "
                  f"{row['speedup']:.2f}x, {formatted_error}", flush=True)


if __name__ == "__main__":
    main()
