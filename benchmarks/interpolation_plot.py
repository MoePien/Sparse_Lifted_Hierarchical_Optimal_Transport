"""Shared layout for the two displacement-interpolation figures."""

import matplotlib.pyplot as plt

COLORS = ("#1F659A", "#53A3CA", "#009884", "#6F8435",
          "#B06A13", "#CA4D37", "#A44C80", "#6252A3")


def plot_snapshots(source, target, results, xlim, ylim, output, preview,
                   *, height, title, references=(), column_labels=None):
    if column_labels is None:
        column_labels = [
            f"{label}   ·   WoW² = {result.squared_cost:.3f}"
            for label, result in zip(("Exact WoW", "DSW + SW support"), results)
        ]
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": output.stem,
                         "font.family": "DejaVu Sans"}):
        fig, axes = plt.subplots(3, len(results), figsize=(10, height), sharex=True,
                                 sharey=True, squeeze=False)
        fig.subplots_adjust(left=0.135, right=0.985, top=0.88, bottom=0.045,
                            wspace=0.065, hspace=0.19)
        fig.patch.set_facecolor("white")
        for column, label, result in zip(axes.T, column_labels, results):
            column[0].set_title(label, fontsize=12, fontweight="bold", color="#18283E", pad=10)
            matched = target[result.assignment[:, None], result.point_assignment]
            for ax, time in zip(column, (0, 0.5, 1)):
                ax.set_facecolor("#F7F9FB")
                for reference in references:
                    ax.axhline(reference, color="#D8E0EB", linewidth=0.65, zorder=0)
                samples = (1 - time) * source + time * matched
                for cloud, color in zip(samples, COLORS):
                    ax.scatter(*cloud.T, c=color, s=6, alpha=0.85, edgecolors="none")
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
                ax.set_aspect("equal", adjustable="box")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
        labels = (("Source", "t = 0"), ("Midpoint", "t = ½"), ("Target", "t = 1"))
        for ax, (stage, time) in zip(axes[:, 0], labels):
            ax.text(-0.09, 0.60, stage, transform=ax.transAxes, ha="right", va="center",
                    fontsize=10, fontweight="bold", color="#18283E")
            ax.text(-0.09, 0.35, time, transform=ax.transAxes, ha="right", va="center",
                    fontsize=9, color="#53657D")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, metadata={"Title": title, "Date": None})
        if preview:
            fig.savefig(preview, dpi=135)
        plt.close(fig)
