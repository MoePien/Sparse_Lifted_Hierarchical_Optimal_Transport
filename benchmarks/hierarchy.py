"""Small CPU benchmark for the composable WoW API."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import scipy
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from wasserstein_over_wasserstein import InnerCost, OTSolver, dsw, hierarchical_wasserstein, vsw
from wasserstein_over_wasserstein._wow import _kernels


def gaussian_mixtures(rng, clouds, points, levels, dimension=2):
    """Each meta-measure is a uniform mixture over anisotropic Gaussian laws."""
    centers = rng.normal(0, 0.9, (clouds, dimension))
    covariance_scale = 0.25 * np.sqrt(2 / dimension)
    factors = rng.normal(0, covariance_scale, (clouds, dimension, dimension)) + 0.5 * np.eye(dimension)
    drift = rng.normal(0, 0.6, (clouds, dimension))
    shape_change = rng.normal(0, covariance_scale, (clouds, dimension, dimension))
    latent_x, latent_y = rng.normal(size=(2, clouds, points, dimension))
    source = latent_x @ factors + centers[:, None]
    return source, [(latent_y @ (factors + level * shape_change)
                     + (centers + level * drift)[:, None]) for level in levels]


def warped_gaussians(rng, clouds, points, levels):
    """Clouds are Gaussian pushforwards through random nonlinear maps."""
    frequency = rng.normal(0, 1.8, (clouds, 2, 6))
    phase = rng.uniform(0, 2 * np.pi, (clouds, 1, 6))
    field = rng.normal(0, 0.3, (clouds, 6, 2))
    perturbation = rng.normal(0, 0.25, (clouds, 1, 6))
    shift = rng.normal(0, 0.3, (clouds, 1, 2))
    latent_x, latent_y = rng.normal(size=(2, clouds, points, 2))

    def warp(latent, level):
        waves = np.sin(latent @ frequency + phase + level * perturbation)
        bend = np.stack((latent[..., 1] ** 2, latent[..., 0] * latent[..., 1]), axis=-1)
        return 0.4 * latent + waves @ field + (0.25 + 0.25 * level) * bend + level * shift

    return warp(latent_x, 0), [warp(latent_y, level) for level in levels]


def measure(source, targets, repeats, seed, *, high_dim=False):
    entropic = OTSolver("sinkhorn", epsilon=0.5, tol=3e-5, max_iter=800)
    sinkslot = OTSolver("sinkslot", epsilon=0.5, slices=8, tol=3e-5, max_iter=800)
    support = OTSolver("support", slices=8)
    if high_dim:
        def wider_sinkslot(slices, epsilon=2):
            return OTSolver("sinkslot", epsilon=epsilon, slices=slices, tol=3e-5, max_iter=1600)

        choices = {
            "exact/exact": ("exact", "exact"),
            "exact/support-8": ("exact", support),
            "exact/support-16": ("exact", OTSolver("support", slices=16)),
            "exact/support-24": ("exact", OTSolver("support", slices=24)),
            "exact/support-32": ("exact", OTSolver("support", slices=32)),
            "exact/sinkslot-8": ("exact", sinkslot),
            "exact/sinkslot-16": ("exact", wider_sinkslot(16)),
            "exact/sinkslot-24": ("exact", wider_sinkslot(24)),
            "exact/sinkslot-24-eps4": ("exact", wider_sinkslot(24, epsilon=4)),
            "bures_diag/exact": ("bures_diag", "exact"),
            "sliced/exact": (InnerCost("sliced", slices=32), "exact"),
        }
    else:
        pooled = source.reshape(-1, source.shape[-1])
        reference = pooled[np.linspace(0, len(pooled) - 1, source.shape[1], dtype=int)]
        choices = {
            "exact/exact": ("exact", "exact"),
            "sinkhorn/sinkhorn": (entropic, entropic),
            "exact/sinkslot": ("exact", sinkslot),
            "sinkslot/sinkslot": (sinkslot, sinkslot),
            "support/support": (support, support),
            "bures_diag/exact": ("bures_diag", "exact"),
            "bures_full/exact": ("bures_full", "exact"),
            "sliced/exact": (InnerCost("sliced", slices=32), "exact"),
            "linear/exact": (InnerCost("linear", reference=reference), "exact"),
        }

    def nested(first, second, inner, outer):
        return hierarchical_wasserstein(first, second, inner=inner, outer=outer,
                                       seed=seed, return_plan=True)

    methods = {name: lambda x, y, inner=inner, outer=outer: nested(x, y, inner, outer)
               for name, (inner, outer) in choices.items()}
    methods["DSW"] = lambda x, y: dsw(x, y, slices=32, seed=seed, return_plan=True)
    methods["VSW"] = lambda x, y: vsw(x, y, slices=32, features=128, seed=seed, return_plan=True)
    report = {}
    for name, method in methods.items():
        timings, costs, failures, marginal_errors = [], [], [], []
        method(source, targets[0])
        for target in targets:
            samples = []
            for _ in range(repeats):
                start = perf_counter()
                result = method(source, target)
                samples.append(1000 * (perf_counter() - start))
            timings.append(median(samples))
            costs.append(float(result.squared_cost))
            if hasattr(result, "outer"):
                marginal_errors.append(max(result.outer.marginal_error, result.inner_marginal_error))
                if not result.converged:
                    failures.append(len(costs) - 1)
        baseline = report.get("exact/exact", {}).get("squared_costs", costs)
        entry = {
            "median_ms": round(median(timings), 3),
            "squared_costs": [round(cost, 9) for cost in costs],
            "spearman_vs_exact": round(float(spearmanr(baseline, costs).statistic), 3),
        }
        if marginal_errors:
            entry["max_marginal_error"] = max(marginal_errors)
            entry["unconverged_cases"] = failures
        if name in choices and (choices[name][0] == "exact" or isinstance(choices[name][0], OTSolver)):
            entry["mean_relative_cost_error"] = round(float(np.mean(
                np.abs(np.asarray(costs) - baseline) / baseline
            )), 5)
        if high_dim and name in choices and isinstance(choices[name][1], OTSolver):
            outer = choices[name][1]
            entry["outer_slices"] = outer.slices
            if outer.method == "sinkslot":
                entry.update(epsilon=outer.epsilon, tolerance=outer.tol, max_iter=outer.max_iter)
        report[name] = entry
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--high-dim", action="store_true", help="run the 32D sparse outer solver comparison")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    seed = 137
    clouds, points, dimension = (48, 64, 32) if args.high_dim else (8, 24, 2)
    levels = (0, 0.25, 0.5, 0.75) if args.high_dim else (0, 0.25, 0.5, 0.75, 1, 1.25)
    rng = np.random.default_rng(seed)
    report = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "native_extension": _kernels is not None,
            "threads": 1,
        },
        "seed": seed, "clouds": clouds, "points": points, "dimension": dimension, "levels": levels,
        "repeats": args.repeats,
    }
    datasets = ("gaussian_mixtures",) if args.high_dim else ("gaussian_mixtures", "warped_gaussians")
    with threadpool_limits(limits=1):
        source, targets = gaussian_mixtures(rng, clouds, points, levels, dimension)
        report["gaussian_mixtures"] = measure(source, targets, args.repeats, seed, high_dim=args.high_dim)
        if not args.high_dim:
            source, targets = warped_gaussians(rng, clouds, points, levels)
            report["warped_gaussians"] = measure(source, targets, args.repeats, seed)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    for dataset in datasets:
        print(dataset)
        for name, entry in report[dataset].items():
            print(f"  {name:20s} {entry['median_ms']:8.3f} ms  rho={entry['spearman_vs_exact']:.3f}"
                  f"  unconverged={len(entry.get('unconverged_cases', []))}")


if __name__ == "__main__":
    main()
