"""Compare matched-point snapshots when cloud motion and deformation vary."""

import argparse
import json
from pathlib import Path

import numpy as np

from interpolation_plot import plot_snapshots
from sparse_wow import exact_wow, sparse_wow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/warped-circles.svg"))
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--slices", type=int, default=32, help="slice count at each level")
    args = parser.parse_args()
    rng = np.random.default_rng(26)
    size, points = 8, 48
    centers = np.array([[-3.1, -1.05], [-1.0, -0.9], [1.0, -1.1], [3.1, -1.05],
                        [-3.1, 1.05], [-1.0, 0.9], [1.0, 1.1], [3.1, 1.05]])
    offsets = np.array([[1.1, 0.1], [-0.9, 0.9], [0.7, 0.85], [-0.75, -0.15],
                        [0.3, 0.65], [-0.4, -0.55], [0.5, 0.5], [-0.1, 0.65]])
    source, target = [], []
    for i, center in enumerate(centers):
        source_angles = rng.uniform(0, 2 * np.pi, points)
        opening = 0.30 + 0.28 * (i % 3)
        target_angles = np.linspace(opening, 2 * np.pi - opening, points, endpoint=True)
        target_angles += rng.normal(0, 0.04, points)
        radius = 0.31 + 0.065 * (i % 4)
        start = radius * np.column_stack((np.cos(source_angles), np.sin(source_angles)))
        harmonic = 1 + 0.22 * np.cos(3 * target_angles)
        end = harmonic[:, None] * np.column_stack(
            ((0.60 + 0.08 * (i % 4)) * np.cos(target_angles), 0.37 * np.sin(target_angles))
        )
        rotation = i * 0.85 - 0.8
        rotate = np.array([[np.cos(rotation), np.sin(rotation)],
                           [-np.sin(rotation), np.cos(rotation)]])
        source.append(start + center)
        target.append(end @ rotate + center + offsets[i])
    source = np.stack(source)
    target = np.stack(target)[rng.permutation(size)]
    exact = exact_wow(source, target, return_point_assignment=True)
    sliced = sparse_wow(source, target, outer_slices=args.slices, inner_slices=args.slices,
                        seed=26, return_point_assignment=True)
    plot_snapshots(source, target, (exact, sliced), (-4.3, 4.25), (-2.2, 2.85),
                   args.output, args.preview, height=7.6,
                   title="Linear interpolation under varying cloud deformation")

    same_outer = exact.assignment == sliced.assignment
    same_points = np.sum((exact.point_assignment == sliced.point_assignment) & same_outer[:, None])
    summary = {
        "measures": size, "points": points, "seed": 26, "slices_per_level": args.slices,
        "exact_squared_cost": exact.squared_cost, "sliced_squared_cost": sliced.squared_cost,
        "relative_error_percent": 100 * (sliced.squared_cost / exact.squared_cost - 1),
        "same_outer_pairs": int(same_outer.sum()), "same_point_pairs": int(same_points),
        "outer_edges": sliced.outer_edges, "ground_edges": sliced.ground_edges,
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
