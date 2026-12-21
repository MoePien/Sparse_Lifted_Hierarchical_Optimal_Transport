"""Vary only the outer slice count on a small 3D Gaussian example."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from wasserstein_over_wasserstein import exact_wow, sparse_wow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/outer-slice-sweep.json"))
    args = parser.parse_args()
    clouds, points, dimension = 32, 48, 3
    counts = [1, 4, 8, 16, 32, 64]
    seeds = [0, 1, 2]
    inner_slices = 16
    runs = []
    with threadpool_limits(limits=1):
        for seed in seeds:
            rng = np.random.default_rng(seed)
            source = rng.standard_normal((clouds, points, dimension))
            target = rng.standard_normal(source.shape)
            exact = exact_wow(source, target).squared_cost
            for count in counts:
                options = {"outer_slices": count, "seed": 10_000 + seed}
                sparse = sparse_wow(source, target, inner_slices=inner_slices, **options)
                outer_only = sparse_wow(source, target, inner_slices=None, **options)
                runs.append({
                    "seed": seed,
                    "outer_slices": count,
                    "outer_edges": sparse.outer_edges,
                    "outer_edge_percent": 100 * sparse.outer_edges / clouds**2,
                    "relative_error_percent": {
                        "sliced_inner": 100 * (sparse.squared_cost / exact - 1),
                        "exact_inner": 100 * (outer_only.squared_cost / exact - 1),
                    },
                })
    report = {
        "distribution": "Independent standard Gaussian clouds",
        "clouds_per_batch": clouds,
        "points_per_cloud": points,
        "dimension": dimension,
        "seeds": seeds,
        "outer_slices": counts,
        "inner_slices": inner_slices,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "runs": runs,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
