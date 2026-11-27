"""Generate seven publication-oriented PNG/PDF figures from validated local results."""

import argparse
import os
from pathlib import Path

from src import config

os.environ["MPLCONFIGDIR"] = str(config.ROOT_DIR / ".cache/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from src.analyze_results import (DEFAULT_PILOT, METRICS, aligned_rows, diversity_statistics,
                                 load_run, metric_correlations, read_csv, read_json, write_json)
from src.evaluate_metrics import check_csv_copy
from src.prepare_dataset import sha256_file

LABELS = {"bleu": "BLEU", "meteor": "METEOR ×100", "chrf": "chrF"}
COLORS = ["#0072B2", "#D55E00", "#009E73"]
MARKERS = ["o", "s", "^"]
FIGURE_NAMES = ("temperature_metrics", "individual_metric_trends", "pilot_main_comparison",
                "inference_performance", "sentence_score_distributions", "metric_correlations", "output_diversity")


def style_axes(ax, temperatures, ylabel, zero=True):
    ax.set_xlabel("Temperature")
    ax.set_ylabel(ylabel)
    ax.set_xticks(temperatures)
    ax.set_xlim(min(temperatures) - 0.13, max(temperatures) + 0.13)
    ax.grid(axis="y", color="0.88", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if zero:
        ax.set_ylim(bottom=0)


def labels_at_points(ax, x, y, offset=8, digits=2):
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.{digits}f}", (xi, yi), xytext=(0, offset), textcoords="offset points",
                    ha="center", va="bottom" if offset >= 0 else "top", fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.5})


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(output / f"{name}.pdf", facecolor="white", metadata={"Creator": "NLP Project II"})
    plt.close(fig)


def generate(run_dir, pilot_dir=DEFAULT_PILOT):
    main, pilot = load_run(run_dir), load_run(pilot_dir, "pilot")
    output = main["run_dir"] / "figures"
    analysis = main["run_dir"] / "analysis"
    summary = read_json(analysis / "analysis_summary.json")
    if summary["input_hashes"] != main["hashes"]:
        raise ValueError("Analysis belongs to different experiment artifacts")
    check_csv_copy(analysis / "metric_correlations.csv", metric_correlations(main["sentences"]))
    check_csv_copy(analysis / "output_diversity.csv", diversity_statistics(main["sentences"])[0])
    correlations, diversity = read_csv(analysis / "metric_correlations.csv"), read_csv(analysis / "output_diversity.csv")
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "legend.fontsize": 9, "pdf.fonttype": 42,
                         "lines.linewidth": 1.7, "lines.markersize": 6, "savefig.dpi": 300})
    corpus = main["corpus"]
    temperatures = np.array([r["temperature"] for r in corpus])
    n = len(main["samples"])

    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for metric, color, marker, offset in zip(METRICS, COLORS, MARKERS, (8, 8, -13)):
        scores = [r[metric] for r in corpus]
        ax.plot(temperatures, scores, color=color, marker=marker, label=LABELS[metric])
        labels_at_points(ax, temperatures, scores, offset)
    style_axes(ax, temperatures, "Metric score (0–100)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Temperature and translation metrics\n{main['run']['model']} · N={n} sources per temperature", fontsize=11)
    ax.legend(loc="upper right", frameon=False)
    save_figure(fig, output, "temperature_metrics")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.8), layout="constrained")
    fig.suptitle(f"Individual metric trends · N={n}\nZoomed panels with independent y-scales", fontsize=12)
    for ax, metric, color, marker in zip(axes, METRICS, COLORS, MARKERS):
        values = np.array([r[metric] for r in corpus])
        ax.plot(temperatures, values, color=color, marker=marker)
        style_axes(ax, temperatures, "Score (zoomed)", zero=False)
        padding = max(0.5, float(np.ptp(values)) * 0.6)
        ax.set_ylim(max(0, min(values) - padding), max(values) + padding)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(LABELS[metric])
        labels_at_points(ax, temperatures, values)
    save_figure(fig, output, "individual_metric_trends")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4), layout="constrained")
    fig.suptitle("Pilot and main experiment: different source samples", fontsize=12)
    for ax, metric in zip(axes, METRICS):
        for data, color, marker, name in ((pilot, COLORS[1], "s", "Pilot"), (main, COLORS[0], "o", "Main")):
            ax.plot([r['temperature'] for r in data['corpus']], [r[metric] for r in data['corpus']],
                    color=color, marker=marker, label=f"{name} (N={len(data['samples'])})")
        style_axes(ax, temperatures, "Metric score (0–100)")
        ax.set_ylim(0, max(r[metric] for d in (main, pilot) for r in d['corpus']) * 1.35)
        ax.set_title(LABELS[metric])
        ax.legend(frameon=False, loc="upper right")
    fig.supxlabel("Development vs test sources; differences cannot be attributed to sample size alone.", fontsize=9)
    save_figure(fig, output, "pilot_main_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.1), layout="constrained")
    fig.suptitle(f"Inference performance · N={n} requests per temperature", fontsize=12)
    for ax, fields, ylabel, title in (
        (axes[0], ("mean_wall_time_seconds", "median_wall_time_seconds"), "Wall time (seconds)", "End-to-end request time"),
        (axes[1], ("mean_tokens_per_second", "aggregate_tokens_per_second"), "Generated tokens / second", "Token generation throughput"),
    ):
        names = ("Mean", "Median") if ax is axes[0] else ("Mean of request rates", "Aggregate rate")
        for field, label, color, marker, offset in zip(fields, names, COLORS, MARKERS, (8, -13)):
            values = [r[field] for r in corpus]
            ax.plot(temperatures, values, label=label, color=color, marker=marker)
            labels_at_points(ax, temperatures, values, offset, 3 if ax is axes[0] else 2)
        style_axes(ax, temperatures, ylabel)
        ax.set_ylim(0, max(r[fields[0]] for r in corpus) * 1.45)
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper right")
    save_figure(fig, output, "inference_performance")

    _, groups = aligned_rows(main["sentences"])
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.2), layout="constrained")
    fig.suptitle(f"Sentence-level score distributions · N={n} per temperature", fontsize=12)
    for ax, metric, color in zip(axes, METRICS, COLORS):
        artists = ax.boxplot([[r[metric] for r in group] for group in groups], positions=temperatures,
                            widths=0.18, manage_ticks=False, patch_artist=True, showfliers=True,
                            medianprops={"color": "black", "linewidth": 1.4},
                            flierprops={"markersize": 3, "marker": "o", "alpha": 0.45})
        for patch in artists["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        style_axes(ax, temperatures, "Sentence score (0–100)")
        ax.set_ylim(-2, 103)
        ax.set_title(LABELS[metric])
    fig.supxlabel("Median and IQR; whiskers at 1.5 × IQR; all outliers retained. Sentence BLEU is not corpus BLEU.", fontsize=9)
    save_figure(fig, output, "sentence_score_distributions")

    fig, axes = plt.subplots(2, 3, figsize=(9.8, 6.5), layout="constrained")
    fig.suptitle(f"Sentence metric correlations · N={n} sources per temperature", fontsize=12)
    for i, method in enumerate(("pearson", "spearman")):
        for j, temperature in enumerate(temperatures):
            matrix = np.eye(3)
            for row in correlations:
                if float(row["temperature"]) == temperature and row["method"] == method:
                    a, b = METRICS.index(row["metric_a"]), METRICS.index(row["metric_b"])
                    matrix[a, b] = matrix[b, a] = float(row["coefficient"]) if row["coefficient"] else np.nan
            ax = axes[i, j]
            im = ax.pcolormesh(matrix, vmin=-1, vmax=1, cmap="coolwarm", rasterized=False)
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.set_xticks(np.arange(3) + 0.5, ["BLEU", "METEOR", "chrF"], fontsize=9)
            ax.set_yticks(np.arange(3) + 0.5, ["BLEU", "METEOR", "chrF"], fontsize=9)
            ax.set_title(f"{method.title()} · T={temperature:g}")
            for a, b in np.ndindex(3, 3):
                value = matrix[a, b]
                ax.text(b + 0.5, a + 0.5, f"{value:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if abs(value) > 0.65 else "black")
    colorbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Correlation coefficient")
    colorbar.solids.set_rasterized(False)
    fig.supxlabel("Computed separately by temperature; correlation does not establish semantic translation accuracy.", fontsize=9)
    save_figure(fig, output, "metric_correlations")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3), layout="constrained")
    fig.suptitle(f"Output diversity across temperatures · N={n} sources", fontsize=12)
    for ax, statistic, ylabel in ((axes[0], "unique_translation_count", "Number of sources"),
                                 (axes[1], "pairwise_exact_match", "Exact-match rate (%)")):
        for policy, offset, color, label in (("raw", -0.18, COLORS[0], "Raw text"),
                                           ("nfc_whitespace", 0.18, COLORS[1], "NFC + whitespace")):
            subset = [r for r in diversity if r['normalization'] == policy and r['statistic'] == statistic]
            values = [int(r['count']) if statistic == 'unique_translation_count' else 100*float(r['proportion']) for r in subset]
            bars = ax.bar(np.arange(3)+offset, values, width=0.34, label=label, color=color)
            ax.bar_label(bars, fmt="%.0f" if statistic == 'unique_translation_count' else "%.1f", fontsize=9, padding=3)
        ax.set_xticks(range(3), ["1 (all identical)", "2", "3"] if statistic == 'unique_translation_count' else [r['comparison'] for r in subset])
        ax.set_xlabel("Distinct translations per source" if statistic == 'unique_translation_count' else "Temperature pair")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, n if statistic == 'unique_translation_count' else 100)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper right")
    fig.supxlabel("One generation per temperature with seed 42; this is not within-temperature stochastic variability.", fontsize=9)
    save_figure(fig, output, "output_diversity")
    manifest = {"backend": matplotlib.get_backend(), "png_dpi": 300, "pdf": "Vector graphics with embedded TrueType text",
                "main_input_hashes": main["hashes"], "pilot_input_hashes": pilot["hashes"],
                "analysis_input_hashes": {name: sha256_file(analysis / name) for name in (
                    "analysis_summary.json", "metric_correlations.csv", "output_diversity.csv")},
                "output_hashes": {f"{name}.{extension}": sha256_file(output/f"{name}.{extension}")
                                  for name in FIGURE_NAMES for extension in ("png", "pdf")}}
    write_json(output / "figure_manifest.json", manifest)
    print(f"Saved seven PNG/PDF figure pairs: {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT)
    args = parser.parse_args()
    generate(args.run_dir, args.pilot_dir)


if __name__ == "__main__":
    main()
