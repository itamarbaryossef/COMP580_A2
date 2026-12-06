"""Result tables for the report: one per run (baseline, task, content, both).

One row per dataset plus an ALL row: tasks, accuracy, and tool calls, model requests, input tokens
and completion time, each as a total and a per-task mean. Completion time is wall clock per task
(MinHash overhead included), summed over tasks.

    python3 analysis/tables.py   # -> results/tables/<config>.csv, .md and .tex
"""

import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))

from summarize import load_rows  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
CONFIGS = ["baseline", "task", "content", "both"]
DATASETS = ["tickets", "bugs", "citations", "configs", "hosts", "code", "revisions", "threads"]
METRICS = [("tool_calls", "tool calls"), ("requests", "model requests"),
           ("input_tokens", "input tokens"), ("wall_s", "completion time (s)")]


def table_row(name, rows):
    n = len(rows)
    row = {"dataset": name, "tasks": n, "accuracy_pct": round(100 * sum(r["pass"] for r in rows) / n, 1)}
    for key, _ in METRICS:
        total = sum(r[key] for r in rows)
        row[key] = round(total, 1) if key == "wall_s" else total
        row[key + "_per_task"] = (round(total / n) if key == "input_tokens" else
                                  round(total / n, 1 if key == "wall_s" else 2))
    return row


def build(config):
    per_dataset = {d: load_rows(os.path.join(RESULTS, config, d + ".jsonl")) for d in DATASETS}
    rows = [table_row(d, per_dataset[d]) for d in DATASETS]
    rows.append(table_row("ALL", [r for d in DATASETS for r in per_dataset[d]]))
    return rows


def write_markdown(path, config, rows):
    head = ["dataset", "tasks", "accuracy (%)"]
    for _, label in METRICS:
        head += [label, label + " / task"]
    fmt = lambda v: "{:,}".format(v) if isinstance(v, int) else "{:,.2f}".format(v).rstrip("0").rstrip(".")
    lines = ["**%s**" % config, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["dataset"], str(r["tasks"]), "%.1f" % r["accuracy_pct"]]
        for key, _ in METRICS:
            cells += [fmt(r[key]), fmt(r[key + "_per_task"])]
        if r["dataset"] == "ALL":
            cells = ["**%s**" % c for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


CAPTIONS = {"baseline": "Baseline (no reuse)", "task": "Task-level reuse",
            "content": "Content-level reuse", "both": "Combined task-level and content-level reuse"}


def write_latex(path, config, rows):
    """booktabs table; needs \\usepackage{booktabs} and \\usepackage{graphicx} in the preamble."""
    lines = [
        "\\begin{table}[ht]", "\\centering",
        "\\caption{%s: results per dataset (400 tasks). Completion time is per-task wall clock, "
        "MinHash overhead included, summed over tasks.}" % CAPTIONS[config],
        "\\label{tab:results-%s}" % config,
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrrrr}", "\\toprule",
        " & & & \\multicolumn{2}{c}{Tool calls} & \\multicolumn{2}{c}{Model requests} & "
        "\\multicolumn{2}{c}{Input tokens} & \\multicolumn{2}{c}{Completion time (s)} \\\\",
        "\\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}",
        "Dataset & Tasks & Accuracy (\\%) & Total & / task & Total & / task & Total & / task & Total & / task \\\\",
        "\\midrule",
    ]
    for r in rows:
        cells = [r["dataset"], str(r["tasks"]), "%.1f" % r["accuracy_pct"]]
        for key, _ in METRICS:
            dp = 1 if key == "wall_s" else 2
            total = "{:,.1f}".format(r[key]) if key == "wall_s" else "{:,}".format(r[key])
            per = "{:,}".format(r[key + "_per_task"]) if key == "input_tokens" else "%.*f" % (dp, r[key + "_per_task"])
            cells += [total, per]
        cells = [c.replace(",", "{,}") for c in cells]
        if r["dataset"] == "ALL":
            lines.append("\\midrule")
            cells = ["\\textbf{%s}" % c for c in cells]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    global RESULTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=RESULTS, help="results directory (default: results/)")
    RESULTS = os.path.abspath(parser.parse_args().results)
    out = os.path.join(RESULTS, "tables")
    os.makedirs(out, exist_ok=True)
    for config in CONFIGS:
        rows = build(config)
        with open(os.path.join(out, config + ".csv"), "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_markdown(os.path.join(out, config + ".md"), config, rows)
        write_latex(os.path.join(out, config + ".tex"), config, rows)
        a = rows[-1]
        print("%-8s acc=%.1f%%  tool calls=%d  requests=%d  input tokens=%.1fM  time=%.0fs" % (
            config, a["accuracy_pct"], a["tool_calls"], a["requests"], a["input_tokens"] / 1e6, a["wall_s"]))


if __name__ == "__main__":
    main()
