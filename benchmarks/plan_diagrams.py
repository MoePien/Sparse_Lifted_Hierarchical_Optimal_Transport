"""Generate the plan and support diagrams used in the blog post."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, ConnectionPatch, Rectangle
from scipy.linalg import cholesky

from wasserstein_over_wasserstein._wow import (
    _directions,
    _inner_orders,
    _inner_support,
    _solve_supported,
    _supported_inner_assignment,
)

INK = "#18283E"
MUTED = "#53657D"
GRID = "#DEE6EE"
TEAL = "#006F75"
FILL = "#BCE2DC"
SOURCE = ("#266686", "#165FBA", "#228B82", "#6252A3", "#689935")
TARGET = ("#BF6018", "#A74F77", "#D14936", "#AE8223", "#806249")


def example():
    rng = np.random.default_rng(16)
    centers = np.array([[-0.7, -0.5], [0.35, 0.27], [0.12, -0.16], [-0.28, 0.62], [0.83, -0.4]])
    template = rng.normal(0, [0.29, 0.17], (5, 9, 2))
    first = centers[:, None, :] + template
    order = [2, 4, 0, 3, 1]
    second = first[order] + rng.normal(0, 0.20, first.shape)
    quantiles = (np.arange(first.shape[1]) + 0.5) / first.shape[1]
    covariance = np.exp(-0.5 * ((quantiles[:, None] - quantiles) / 0.2) ** 2)
    factor = cholesky(covariance + 1e-8 * np.eye(first.shape[1]), lower=True)
    rng = np.random.default_rng(5)
    permutations = []
    for slice_index in range(3):
        direction = _directions(rng, 1, 2)[0]
        weights = factor @ rng.standard_normal(first.shape[1])
        first_q = np.sort(first @ direction, axis=1)
        second_q = np.sort(second @ direction, axis=1)
        scores = np.stack((first_q @ weights, second_q @ weights))
        order_first, order_second = np.argsort(scores, axis=1, kind="stable")
        permutation = np.empty(len(first), dtype=int)
        permutation[order_first] = order_second
        permutations.append(permutation)
        if slice_index == 0:
            initial = (direction, first_q, second_q, scores)
    return first, second, initial, np.array(permutations)


def heading(ax, title, detail=None):
    ax.set_title(title, fontsize=11, fontweight="bold", color=INK, pad=13)
    if detail:
        ax.text(0.5, -0.10, detail, transform=ax.transAxes, ha="center",
                va="top", fontsize=8.5, color=MUTED)


def save(fig, path, title, preview_dir):
    fig.savefig(path, metadata={"Title": title, "Date": None})
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{path.stem}.png", dpi=140)
    plt.close(fig)


def one_slice(first, second, initial, path, preview_dir):
    direction, first_q, second_q, scores = initial
    fig, panels = plt.subplots(1, 3, figsize=(10.5, 3.35), gridspec_kw={"width_ratios": [1.32, 1, 1.17]})
    fig.subplots_adjust(left=0.035, right=0.985, top=0.79, bottom=0.18, wspace=0.26)
    fig.patch.set_facecolor("white")
    first_panel, middle, last = panels
    first_panel.set_xlim(-0.44, 5.85)
    first_panel.set_ylim(-0.45, 1.70)
    first_panel.axis("off")
    for y, clouds, colors, prefix in ((1.02, first, SOURCE, "X"), (0.03, second, TARGET, "Y")):
        for i, (cloud, color) in enumerate(zip(clouds, colors)):
            centered = cloud - cloud.mean(axis=0)
            center = np.array([i * 1.16 + 0.33, y])
            point_locations = center + 0.48 * centered
            first_panel.add_patch(Rectangle(center - [0.46, 0.31], 0.92, 0.61, color="#F1F5F9"))
            start = center - 0.35 * direction
            end = center + 0.35 * direction
            first_panel.plot([start[0], end[0]], [start[1], end[1]], "--",
                             lw=0.8, color="#7C91AB", zorder=1)
            first_panel.scatter(*point_locations.T, s=12, color=color, alpha=0.9, zorder=2)
            first_panel.text(center[0], y - 0.40, f"{prefix}{i + 1}", color=color,
                             ha="center", va="top", fontsize=9, fontweight="bold")
    heading(first_panel, "Project the points", "Same direction θ for every cloud")

    q = np.arange(first.shape[1] + 1) / first.shape[1]
    for curves, colors, linestyle in ((first_q, SOURCE, "-"), (second_q, TARGET, "--")):
        for quantile_curve, color in zip(curves, colors):
            middle.step(q, np.append(quantile_curve, quantile_curve[-1]), where="post",
                        color=color, lw=1.5, alpha=0.84, linestyle=linestyle)
    middle.set_xlim(0, 1)
    middle.set_xticks([0, 0.5, 1], labels=["0", "½", "1"])
    middle.set_yticks([])
    middle.set_facecolor("#F7F9FB")
    middle.tick_params(length=0, labelcolor=MUTED, labelsize=8, pad=4)
    for spine in middle.spines.values():
        spine.set_visible(False)
    heading(middle, "Score the quantiles", "Take the inner product with one GP draw")

    low, high = scores.min(), scores.max()
    span = high - low
    scaled = (scores - low) / span
    last.set_xlim(-0.20, 1.16)
    last.set_ylim(-0.32, 1.27)
    last.axis("off")
    for y in (0, 1):
        last.axhline(y, color=GRID, lw=1.2, zorder=0)
    for i, j in zip(np.argsort(scaled[0]), np.argsort(scaled[1])):
        last.plot([scaled[0, i], scaled[1, j]], [1, 0], color="#8F98AA", lw=1.35, zorder=1)
    for y, values, colors, prefix in ((1, scaled[0], SOURCE, "X"), (0, scaled[1], TARGET, "Y")):
        for rank, i in enumerate(np.argsort(values)):
            x = values[i]
            last.scatter(x, y, color=colors[i], s=34, zorder=3, edgecolor="white", linewidths=0.55)
            offset = 0.085 + 0.105 * (rank % 2)
            last.text(x, y + offset if y else y - offset, f"{prefix}{i + 1}", ha="center",
                      va="bottom" if y else "top", fontsize=8.5, color=colors[i], fontweight="bold")
    heading(last, "Match by score rank", "Each segment is a cloud-to-cloud edge")
    fig.text(0.035, 0.955, "One double slice gives one outer transport plan", ha="left",
             va="top", fontsize=14, fontweight="bold", color=INK)
    save(fig, path, "How a double slice yields a cloud-to-cloud plan", preview_dir)


def support_panel(ax, size, edges, selected=None, highlights=None):
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, size - 0.5)
    ax.set_ylim(size - 0.5, -0.5)
    ax.set_facecolor("#F7F9FB")
    ax.vlines(np.arange(size + 1) - 0.5, -0.5, size - 0.5, color=GRID, linewidth=0.7)
    ax.hlines(np.arange(size + 1) - 0.5, -0.5, size - 0.5, color=GRID, linewidth=0.7)
    for edge in edges:
        row, column = divmod(int(edge), size)
        ax.add_patch(Rectangle((column - 0.42, row - 0.42), 0.84, 0.84, facecolor=FILL))
    if selected is not None:
        ax.scatter(selected, np.arange(size), color=TEAL, s=22, zorder=3)
    if highlights is not None:
        row, column = highlights
        ax.add_patch(Circle((column, row), 0.46, fill=False, edgecolor="#B56128",
                            linewidth=1.75, zorder=4))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def support_diagram(first, second, permutations, path, preview_dir):
    size, points, _ = first.shape
    plans = permutations + size * np.arange(size)
    outer = np.unique(plans)
    first_ranks, second_order = _inner_orders(first, second, 3, np.random.default_rng(41))
    result = _solve_supported(first, second, outer, _inner_support(outer, size, first_ranks, second_order))
    i, j = 0, result.assignment[0]
    edge = np.array([i * size + j])
    inner = next(iter(_inner_support(edge, size, first_ranks, second_order)))
    inner_match = _supported_inner_assignment(first[i], second[j], inner)[1]
    fig, axes = plt.subplots(1, 5, figsize=(10.5, 3.4),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.26, 1.56]})
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.035, right=0.985, top=0.78, bottom=0.29, wspace=0.49)
    for index, (ax, plan) in enumerate(zip(axes[:3], plans), start=1):
        support_panel(ax, size, plan)
        heading(ax, f"Slice {index}", f"{size} edges")
    support_panel(axes[3], size, outer, result.assignment, (i, j))
    heading(axes[3], "Outer union", f"{outer.size} of {size**2} cloud pairs")
    support_panel(axes[4], points, inner, inner_match)
    heading(axes[4], f"Zoom into X{i + 1} → Y{j + 1}", f"{inner.size} of {points**2} point pairs")
    for cell_offset, destination in ((-0.31, 0.98), (0.31, 0.02)):
        guide = ConnectionPatch(
            xyA=(j + 0.34, i + cell_offset), coordsA=axes[3].transData,
            xyB=(0, destination), coordsB=axes[4].transAxes,
            color="#B56128", alpha=0.48, linewidth=1.05, linestyle="--", zorder=2,
        )
        fig.add_artist(guide)
    fig.text(0.035, 0.955, "Union the plans, then solve on the retained edges",
             fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.035, 0.115, "■", color="#6BBEB0", fontsize=12, va="center")
    fig.text(0.053, 0.115, "Candidate edge", color=MUTED, fontsize=9, va="center")
    fig.text(0.22, 0.115, "●", color=TEAL, fontsize=12, va="center")
    fig.text(0.239, 0.115, "Selected using original-space costs", color=MUTED, fontsize=9, va="center")
    save(fig, path, "How sliced plans give sparse nested assignments", preview_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    first, second, initial, permutations = example()
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "sparse-wow-plans",
                         "font.family": "DejaVu Sans"}):
        one_slice(first, second, initial, args.output_dir / "dsw-plan.svg", args.preview_dir)
        support_diagram(first, second, permutations, args.output_dir / "sparse-support.svg", args.preview_dir)


if __name__ == "__main__":
    main()
