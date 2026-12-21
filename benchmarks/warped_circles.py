"""Compare matched-point snapshots when cloud motion and deformation vary."""

import argparse
import json
from pathlib import Path

import numpy as np

from interpolation_plot import plot_snapshots
from wasserstein_over_wasserstein import exact_wow, sparse_wow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/warped-circles.svg"))
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--outer-slices", nargs="+", type=int, default=[1, 4, 32])
    parser.add_argument("--inner-slices", type=int, default=32)
    parser.add_argument("--slices", type=int, help="show a single budget with this count at both levels")
    args = parser.parse_args()
    outer_counts = [args.slices] if args.slices is not None else args.outer_slices
    inner_count = args.slices if args.slices is not None else args.inner_slices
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
    plotted_budgets = [(count, inner_count) for count in outer_counts]
    if args.slices is None and 1 in outer_counts and (1, 2) not in plotted_budgets:
        # Compare inner support at the single-slice outer assignment in the figure.
        plotted_budgets.append((1, 2))
    sliced_results = {
        (outer, inner): sparse_wow(source, target, outer_slices=outer, inner_slices=inner,
                                  seed=26, return_point_assignment=True)
        for outer, inner in plotted_budgets
    }
    display_order = sorted(plotted_budgets, reverse=True)
    labels = ["Exact WoW", *(
        f"Sliced support\nL = {outer}, K = {inner}" for outer, inner in display_order
    )]
    display_results = (exact, *(sliced_results[budget] for budget in display_order))
    plot_snapshots(source, target, display_results, (-4.3, 4.25), (-2.2, 2.85),
                   args.output, args.preview, height=4.8, column_labels=labels,
                   title="Warped circles with different slice budgets")

    comparisons = []
    for count in outer_counts:
        sliced = sliced_results[count, inner_count]
        same_outer = exact.assignment == sliced.assignment
        same_points = np.sum((exact.point_assignment == sliced.point_assignment) & same_outer[:, None])
        comparisons.append({
            "outer_slices": count,
            "relative_error_percent": 100 * (sliced.squared_cost / exact.squared_cost - 1),
            "same_outer_pairs": int(same_outer.sum()),
            "same_point_pairs": int(same_points),
            "outer_edges": sliced.outer_edges,
        })
    summary = {
        "measures": size, "points": points, "seed": 26, "inner_slices": inner_count,
        "comparisons": comparisons,
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
