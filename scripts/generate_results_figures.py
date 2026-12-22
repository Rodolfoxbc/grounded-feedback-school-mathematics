"""Generate two publication-ready Results figures (PDF and 300-dpi PNG).

Usage:
    python generate_results_figures.py
    python generate_results_figures.py --project-root C:/Users/USUARIO/Desktop/CIE2026
    python generate_results_figures.py --metrics PATH --ablation PATH --output-dir figures

Requires pandas and matplotlib. No GPU, models, or new inference required.
Inputs: corrected metric summary from notebook 08; ablation summary from notebook 09.
Bundled CSVs contain the original, unrounded summaries. The script also accepts
paths to the corresponding CSVs in a local experimental_outputs directory.
"""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCENARIOS = {
    "S1_original": "S1",
    "S2_nan_filtered": "S2",
    "S3_problem_disjoint": "S3",
    "S4_reference_disjoint": "S4",
}
METHODS = {
    "B3_semantic": ("B3 – Semantic retrieval", "#0072B2", "s"),
    "zero_shot": ("Zero-shot", "#D55E00", "^"),
    "lora": ("LoRA", "#009E73", "o"),
}
CONDITIONS = {
    "A1_full": ("A1 – Full context", "#0072B2", ""),
    "A2_no_reasoning": ("A2 – No expected reasoning", "#E69F00", "//"),
    "A3_no_misconception": ("A3 – No misconception", "#009E73", ".."),
    "A4_reduced": ("A4 – Reduced context", "#999999", "xx"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 130,
    "savefig.dpi": 300,
})


def locate(explicit, root, relative):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    for base in (root, Path.cwd(), Path.cwd().parent, Path(__file__).resolve().parent):
        candidate = base / relative
        if candidate.is_file():
            return candidate
    bundled = Path(__file__).resolve().parent / "data" / Path(relative).name
    if bundled.is_file():
        return bundled
    raise FileNotFoundError(f"{relative}: provide its exact path using the CLI.")


def values(frame, group_column, group_value):
    rows = frame.loc[frame[group_column].eq(group_value)].set_index("scenario")
    if rows.index.has_duplicates or set(rows.index) != set(SCENARIOS):
        raise ValueError(f"Expected one row per scenario for {group_value}, got {rows.index.tolist()}")
    rows = rows.loc[list(SCENARIOS)]
    mean = rows["mean"].to_numpy(dtype=float)
    low = rows["ci_low"].to_numpy(dtype=float)
    high = rows["ci_high"].to_numpy(dtype=float)
    if not np.all(np.isfinite(np.r_[mean, low, high])) or np.any(low > mean) or np.any(high < mean):
        raise ValueError(f"Invalid confidence intervals for {group_value}")
    return mean, np.vstack([mean - low, high - mean])


def axis_style(ax):
    ax.set_xticks(np.arange(len(SCENARIOS)), list(SCENARIOS.values()))
    ax.set_xlabel("Experimental scenario")
    ax.set_ylabel("MPNet cosine similarity")
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", color="#D8DDE2", linewidth=0.65)
    ax.set_axisbelow(True)


def save(fig, out, stem):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.12,
                    facecolor="white")
    plt.close(fig)


def comparative(metrics, out):
    data = metrics.loc[
        metrics["split"].eq("test") & metrics["metric"].eq("semantic_mpnet")
        & metrics["scenario"].isin(SCENARIOS) & metrics["method"].isin(METHODS)
    ].copy()
    fig, ax = plt.subplots(figsize=(7.0, 3.65))
    x = np.arange(len(SCENARIOS))
    for i, (method, (label, color, marker)) in enumerate(METHODS.items()):
        y, err = values(data, "method", method)
        ax.errorbar(x + (i-1)*.19, y, yerr=err, fmt=marker, color=color,
                    markersize=6.0, markeredgecolor="white", markeredgewidth=.6,
                    elinewidth=1.15, capsize=3.0, capthick=1.0, label=label)
    axis_style(ax)
    ax.set_xlim(-.48, 3.48)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1.02), ncol=3,
              frameon=False, handletextpad=.4, columnspacing=1.8)
    fig.tight_layout()
    save(fig, out, "comparative_performance")


def context(ablation, out):
    data = ablation.loc[
        ablation["method"].eq("lora") & ablation["metric"].eq("semantic_mpnet")
        & ablation["scenario"].isin(SCENARIOS) & ablation["condition"].isin(CONDITIONS)
    ].copy()
    fig, ax = plt.subplots(figsize=(7.0, 3.95))
    x = np.arange(len(SCENARIOS))
    width = .19
    for i, (condition, (label, color, hatch)) in enumerate(CONDITIONS.items()):
        y, err = values(data, "condition", condition)
        ax.bar(x + (i-1.5)*width, y, width=width*.92, label=label, color=color,
               edgecolor="#333333", linewidth=.45, hatch=hatch,
               yerr=err, error_kw={"ecolor":"#222222","elinewidth":.8,"capsize":2,"capthick":.8})
    axis_style(ax)
    ax.set_xlim(-.53, 3.53)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1.02), ncol=2,
              frameon=False, columnspacing=1.6, handletextpad=.5)
    fig.tight_layout()
    save(fig, out, "pedagogical_context_ablation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--ablation", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    args = parser.parse_args()
    metrics = locate(args.metrics, args.project_root, "experimental_outputs/08_metric_disagreement/corrected_metric_summary.csv")
    ablation = locate(args.ablation, args.project_root, "experimental_outputs/09_context_ablation/ablation_metric_summary.csv")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Metrics: {metrics}\nAblation: {ablation}")
    comparative(pd.read_csv(metrics), args.output_dir)
    context(pd.read_csv(ablation), args.output_dir)
    print(f"Figures written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
