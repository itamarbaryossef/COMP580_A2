"""The four report plots, from saved results only (no model calls). Needs matplotlib.

  1. efficiency_vs_correctness.png  total input tokens vs accuracy, one point per run
  2. threshold_accuracy.png         task-level threshold tau vs accuracy (tickets, bugs), offline replay
  3. datasets.png                   accuracy, input tokens / task, tool calls / task per dataset and run
  4. overhead_vs_savings.png        MinHash overhead (s) vs input tokens saved, one point per run

    python3 analysis/plots.py   # -> results/plots/*.png
"""

import argparse
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))

from summarize import load_rows  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "plots")
CONFIGS = ["baseline", "task", "content", "both"]
LABELS = {"baseline": "Baseline", "task": "Task-level", "content": "Content-level", "both": "Combined"}
DATASETS = ["tickets", "bugs", "citations", "configs", "hosts", "code", "revisions", "threads"]
# Baseline is the neutral reference; the three reuse runs take the first three categorical slots.
COLORS = {"baseline": "#8c8c8c", "task": "#257de0", "content": "#f47230", "both": "#00b894"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def rows(config, dataset):
    return load_rows(os.path.join(RESULTS, config, dataset + ".jsonl"))


def totals(config):
    all_rows = [r for d in DATASETS for r in rows(config, d)]
    return {"accuracy": 100 * sum(r["pass"] for r in all_rows) / len(all_rows),
            "input_tokens": sum(r["input_tokens"] for r in all_rows),
            "overhead_s": sum(r["overhead_s"] for r in all_rows)}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", os.path.relpath(os.path.join(OUT, name)))


def efficiency_vs_correctness(t):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for c in CONFIGS:
        x, y = t[c]["input_tokens"] / 1e6, t[c]["accuracy"]
        ax.scatter(x, y, s=90, color=COLORS[c], edgecolor="white", linewidth=2, zorder=3, label=LABELS[c])
        dx, dy, ha, va = {"both": (-8, 8, "right", "bottom"), "task": (6, -10, "left", "top")}.get(
            c, (0, 10, "center", "bottom"))
        ax.annotate("%s\n%.1fM, %.1f%%" % (LABELS[c], x, y), (x, y), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, va=va, fontsize=8.5, color=TEXT)
    ax.axhline(t["baseline"]["accuracy"], color=COLORS["baseline"], linestyle="--", linewidth=1, zorder=1)
    ax.set_xlabel("Total input tokens, 400 tasks (millions)")
    ax.set_ylabel("Verified accuracy (%)")
    ax.set_title("Efficiency vs. correctness", loc="left", color=TEXT)
    ax.set_xlim(25, 60)
    ax.set_ylim(88, 95)
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, "efficiency_vs_correctness.png")


def threshold_accuracy():
    with open(os.path.join(RESULTS, "threshold_sweep.csv"), encoding="utf-8") as handle:
        sweep = list(csv.DictReader(handle))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for dataset, color in (("tickets", COLORS["task"]), ("bugs", COLORS["content"])):
        pts = sorted((float(r["threshold"]), 100 * float(r["accuracy"]), int(r["wrong_reuses"]))
                     for r in sweep if r["dataset"] == dataset and r["threshold"] != "auto")
        auto = next(r for r in sweep if r["dataset"] == dataset and r["threshold"] == "auto")
        tau, base = float(auto["tau"]), 100 * float(auto["baseline_accuracy"])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=2, marker="o",
                markersize=5, markeredgecolor="white", label=dataset)
        ax.axhline(base, color=color, linestyle=":", linewidth=1)
        ax.axvline(tau, color=color, linestyle="--", linewidth=1)
        ax.scatter(tau, 100 * float(auto["accuracy"]), s=80, color=color, edgecolor="white",
                   linewidth=2, zorder=4)
        ax.annotate("%s calibrated τ = %.2f" % (dataset, tau), (tau, 100 * float(auto["accuracy"])),
                    textcoords="offset points", xytext=(6, -26) if dataset == "tickets" else (-6, 8),
                    ha="left" if dataset == "tickets" else "right", fontsize=8.5, color=TEXT)
        ax.text(0.0, base, "%s baseline (%.1f%%)" % (dataset, base), ha="left",
                va="bottom" if dataset == "tickets" else "top", fontsize=8, color=MUTED)
    ax.set_xlabel("Task-level similarity threshold τ (estimated Jaccard)")
    ax.set_ylabel("Verified accuracy (%)")
    ax.set_title("Impact of similarity threshold (offline replay)", loc="left", color=TEXT)
    ax.set_xlim(-0.03, 1.03)
    ax.legend(loc="center left", fontsize=8.5)
    save(fig, "threshold_accuracy.png")


def datasets():
    metrics = [("Verified accuracy (%)", lambda rs: 100 * sum(r["pass"] for r in rs) / len(rs)),
               ("Input tokens per task (thousands)", lambda rs: sum(r["input_tokens"] for r in rs) / len(rs) / 1e3),
               ("Tool calls per task", lambda rs: sum(r["tool_calls"] for r in rs) / len(rs))]
    data = {c: {d: rows(c, d) for d in DATASETS} for c in CONFIGS}
    fig, axes = plt.subplots(3, 1, figsize=(10, 9.5), sharex=True)
    width = 0.2
    for ax, (label, fn) in zip(axes, metrics):
        for i, c in enumerate(CONFIGS):
            xs = [k + (i - 1.5) * width for k in range(len(DATASETS))]
            ax.bar(xs, [fn(data[c][d]) for d in DATASETS], width=width - 0.02, color=COLORS[c],
                   label=LABELS[c])
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
        if label.startswith("Verified"):
            ax.set_ylim(70, 102)
    axes[-1].set_xticks(range(len(DATASETS)))
    axes[-1].set_xticklabels(DATASETS)
    axes[0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=9)
    axes[0].set_title("Performance across datasets", loc="left", color=TEXT, pad=28)
    save(fig, "datasets.png")


def overhead_vs_savings(t):
    with open(os.path.join(RESULTS, "content", "content_savings.csv"), encoding="utf-8") as handle:
        content_saved = sum(int(r["input_tokens_avoided"]) for r in csv.DictReader(handle))
    saved = {"task": t["baseline"]["input_tokens"] - t["task"]["input_tokens"],
             "content": content_saved,
             "both": t["baseline"]["input_tokens"] - t["both"]["input_tokens"]}
    notes = {"task": "vs baseline", "content": "measured within trajectories*", "both": "vs baseline"}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for c in ("task", "content", "both"):
        x, y = t[c]["overhead_s"], saved[c] / 1e6
        ax.scatter(x, y, s=90, color=COLORS[c], edgecolor="white", linewidth=2, zorder=3, label=LABELS[c])
        ax.annotate("%s: %.1f s, %.2fM tokens\n(%s)" % (LABELS[c], x, y, notes[c]), (x, y),
                    textcoords="offset points", xytext=(-8, 8) if c == "content" else (8, 4),
                    ha="right" if c == "content" else "left", fontsize=8.5, color=TEXT)
    ax.set_xlabel("Total MinHash overhead, 400 tasks (s)\n(index build excluded; lookup + indexing + content processing)")
    ax.set_ylabel("Input tokens saved (millions)")
    ax.set_title("Computational overhead vs. savings", loc="left", color=TEXT)
    ax.set_xlim(0, 45)
    ax.set_ylim(0, 18)
    ax.legend(loc="center right", fontsize=8.5)
    fig.text(0.0, -0.14, "* The content-level run total was above baseline because of agent run-to-run variance, "
             "so its saving is\n  measured inside each trajectory (analysis/content_savings.py).",
             fontsize=7.5, color=MUTED)
    save(fig, "overhead_vs_savings.png")


def main():
    global RESULTS, OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=RESULTS, help="results directory (default: results/)")
    RESULTS = os.path.abspath(parser.parse_args().results)
    OUT = os.path.join(RESULTS, "plots")
    os.makedirs(OUT, exist_ok=True)
    t = {c: totals(c) for c in CONFIGS}
    efficiency_vs_correctness(t)
    threshold_accuracy()
    datasets()
    overhead_vs_savings(t)


if __name__ == "__main__":
    main()
