"""Render the benchmark SVG from the recorded per-seed runs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

COLORS = {"deformed": "#006F75", "gaussian": "#694AA4"}
LABELS = {"deformed": "Deformed template", "gaussian": "Gaussian clouds",
          "perturbed": "Perturbed template", "mixture": "Template mixture"}
METHODS = (
    ("dsw_sw", "DSW + SW support", "#006F75"),
    ("random_outer_exact_inner", "Random outer support, exact inner", "#5A6D88"),
    ("random_support_both", "Random support at both levels", "#9D5E26"),
    ("random_assignment_exact_inner", "Random outer assignment, exact inner", "#A24B70"),
)
SIZES = ((64, 64), (64, 128), (128, 128), (64, 256), (256, 64))


def cases(runs, family, size, points):
    return [row for row in runs if (row["family"], row["measures"], row["points"])
            == (family, size, points)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/results.json"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/scaling.svg"))
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf-8"))
    runs = report["runs"]
    sizes = [pair for pair in SIZES if any(cases(runs, family, *pair) for family in COLORS)]
    families = [family for family in LABELS if cases(runs, family, 64, 128)]
    if not sizes or not families:
        parser.error("the figure requires a scaling case and a 64 × 128 baseline case")

    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "sparse-wow-benchmark",
                         "font.family": "DejaVu Sans", "axes.labelcolor": "#24344B",
                         "xtick.color": "#43526B", "ytick.color": "#43526B"}):
        fig, (upper, lower) = plt.subplots(2, 1, figsize=(8.6, 7.15))
        fig.subplots_adjust(left=0.11, right=0.98, top=0.91, bottom=0.085, hspace=0.71)
        fig.patch.set_facecolor("white")

        for offset, (family, color) in zip((-0.085, 0.085), COLORS.items()):
            for group, pair in enumerate(sizes):
                subset = cases(runs, family, *pair)
                if not subset:
                    continue
                values = [row["speedup"] for row in subset]
                middle = np.median(values)
                label = LABELS[family] if group == next(
                    index for index, count in enumerate(sizes) if cases(runs, family, *count)
                ) else None
                upper.errorbar(group + offset, middle,
                               yerr=[[middle - min(values)], [max(values) - middle]],
                               label=label, fmt="o", color=color, capsize=4, markersize=6,
                               linewidth=1.6, zorder=3)
        upper.axhline(1, color="#778498", linewidth=1, linestyle="--")
        upper.set_xticks(range(len(sizes)), [f"{size} × {points}" for size, points in sizes])
        upper.set_ylabel("Dense time / sparse time")
        upper.yaxis.set_major_formatter(StrMethodFormatter("{x:g}×"))
        upper.set_xlabel("Measures × points per measure")
        upper.set_title("Runtime at fixed slice counts", loc="left", fontsize=15,
                        fontweight="bold", color="#18283E", pad=19)
        upper.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)

        for method_index, (method, label, color) in enumerate(METHODS):
            for index, family in enumerate(families):
                values = [row["relative_error_percent"][method] for row in cases(runs, family, 64, 128)]
                lower.scatter(index + (method_index - 1.5) * 0.155, np.median(values),
                              color=color, label=label if index == 0 else None,
                              s=42, zorder=3)
        lower.set_yscale("log")
        lower.set_xticks(range(len(families)), [LABELS[family] for family in families])
        lower.set_ylabel("Error vs exact WoW²")
        lower.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        lower.set_title("Cost of the feasible matchings at 64 × 128", loc="left", fontsize=15,
                        fontweight="bold", color="#18283E", pad=36)
        lower.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), frameon=False, ncol=2, fontsize=8.5)
        for ax in (upper, lower):
            ax.grid(axis="y", color="#DFE6EF", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", which="both", length=0, pad=7, labelsize=9)
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.savefig(args.output, metadata={"Title": "Sparse WoW scaling and random baselines",
                                           "Date": None})
        if args.preview:
            fig.savefig(args.preview, dpi=135)
        plt.close(fig)


if __name__ == "__main__":
    main()
