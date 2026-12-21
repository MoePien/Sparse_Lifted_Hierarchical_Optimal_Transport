"""Plot point snapshots from exact and sliced-support WoW matchings."""

import argparse
import json
from pathlib import Path

import numpy as np

from interpolation_plot import plot_snapshots
from wasserstein_over_wasserstein import exact_wow, sparse_wow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/circles.svg"))
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--slices", type=int, default=32, help="slice count at each level")
    args = parser.parse_args()

    size, points, seed = 8, 30, 18
    rng = np.random.default_rng(seed)
    horizontal = np.linspace(-20, 20, size)
    centers = np.column_stack((horizontal, np.zeros(size)))

    def circles(offset, radius):
        angles = rng.uniform(0, 2 * np.pi, (size, points))
        unit_rings = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        return (centers + [0, offset])[:, None, :] + radius * unit_rings

    source = circles(0, 0.5)
    target = circles(10, 2)[rng.permutation(size)]
    exact = exact_wow(source, target, return_point_assignment=True)
    sliced = sparse_wow(source, target, outer_slices=args.slices, inner_slices=args.slices,
                        seed=seed, return_point_assignment=True)
    error = 100 * (sliced.squared_cost / exact.squared_cost - 1)
    plot_snapshots(source, target, (exact, sliced), (-23.3, 23.3), (-1.6, 12.6),
                   args.output, args.preview, height=5.1, references=(0, 5, 10),
                   title="Linear interpolation of matched circle points")

    same_outer = exact.assignment == sliced.assignment
    same_points = np.sum((exact.point_assignment == sliced.point_assignment) & same_outer[:, None])
    summary = {
        "measures": size, "points": points, "seed": seed, "slices_per_level": args.slices,
        "exact_squared_cost": exact.squared_cost, "sliced_squared_cost": sliced.squared_cost,
        "relative_error_percent": error, "same_outer_pairs": int(same_outer.sum()),
        "same_point_pairs": int(same_points),
        "outer_edges": sliced.outer_edges, "ground_edges": sliced.ground_edges,
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
