"""Compare the C extension with the NumPy fallback on the same inputs."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from run import make_data, parse_case, timed
from wasserstein_over_wasserstein import sparse_wow
from wasserstein_over_wasserstein import _wow


CASES = (
    ("deformed", 64, 64),
    ("gaussian", 64, 128),
    ("deformed", 128, 128),
)


def compare(family, clouds, points, repeats):
    source, target = make_data(family, clouds, points, seed=0)
    timings = {"numpy": [], "c": []}
    for repetition in range(repeats):
        order = ("numpy", "c") if repetition % 2 == 0 else ("c", "numpy")
        results = {}
        for backend in order:
            kernels = _wow._kernels if backend == "c" else None
            with patch.object(_wow, "_kernels", kernels):
                result, seconds = timed(lambda: sparse_wow(source, target, seed=10_000))
            results[backend] = result
            timings[backend].append(seconds)

        fallback, native = results["numpy"], results["c"]
        np.testing.assert_allclose(native.squared_cost, fallback.squared_cost, rtol=1e-12, atol=1e-14)
        assert native.outer_edges == fallback.outer_edges
        assert native.ground_edges == fallback.ground_edges

    return {
        "family": family,
        "measures": clouds,
        "points": points,
        "seconds": timings,
        "speedup": median(timings["numpy"]) / median(timings["c"]),
        "squared_cost": native.squared_cost,
        "outer_edges": native.outer_edges,
        "ground_edges": native.ground_edges,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=parse_case, action="append", help="repeat FAMILY:N:M to select cases")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/native-results.json"))
    args = parser.parse_args()
    if _wow._kernels is None:
        parser.error("build the C extension before running this benchmark")
    if args.repeats < 1:
        parser.error("repeats must be positive")

    report = {
        "runtime": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "blas_threads": 1,
        },
        "parameters": {
            "data_seed": 0, "support_seed": 10_000, "outer_slices": 32, "inner_slices": 32,
            "repeats": args.repeats,
        },
        "cases": [],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        compare("gaussian", 8, 24, 1)
        for family, clouds, points in args.case or CASES:
            row = compare(family, clouds, points, args.repeats)
            report["cases"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"{family}, {clouds} clouds, {points} points: {row['speedup']:.2f}x", flush=True)


if __name__ == "__main__":
    main()
