"""Per-dataset summary of one configuration's results: results/<config>/summary.csv.

    python3 analysis/summarize.py --config baseline
"""

import argparse
import csv
import json
import os

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
FIELDS = ["dataset", "n", "accuracy", "reused", "tool_calls", "requests", "input_tokens",
          "output_tokens", "wall_s", "overhead_s", "mean_tool_calls", "mean_requests",
          "mean_input_tokens", "mean_wall_s", "errors"]


def load_rows(path):
    """One row per task; a later row for the same tid (a retry) replaces the earlier."""
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return list({row["tid"]: row for row in rows}.values())


def summarize(dataset, rows):
    n = len(rows)
    total = {key: sum(r[key] for r in rows) for key in
             ("tool_calls", "requests", "input_tokens", "output_tokens", "wall_s", "overhead_s")}
    return {"dataset": dataset, "n": n,
            "accuracy": round(sum(r["pass"] for r in rows) / n, 4),
            "reused": sum(r["reused"] for r in rows),
            **{k: round(v, 3) for k, v in total.items()},
            "mean_tool_calls": round(total["tool_calls"] / n, 2),
            "mean_requests": round(total["requests"] / n, 2),
            "mean_input_tokens": round(total["input_tokens"] / n, 1),
            "mean_wall_s": round(total["wall_s"] / n, 2),
            "errors": sum(bool(r["error"]) for r in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--results", default=RESULTS)
    args = parser.parse_args()
    folder = os.path.join(args.results, args.config)
    per_dataset = {name[:-6]: load_rows(os.path.join(folder, name))
                   for name in sorted(os.listdir(folder)) if name.endswith(".jsonl")}
    table = [summarize(ds, rows) for ds, rows in per_dataset.items() if rows]
    everything = [row for rows in per_dataset.values() for row in rows]
    if everything:
        table.append(summarize("ALL", everything))

    with open(os.path.join(folder, "summary.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(table)
    print("%-10s %4s %8s %10s %10s %12s %9s %6s" % (
        "dataset", "n", "acc", "tools/task", "reqs/task", "in_tok/task", "s/task", "errors"))
    for r in table:
        print("%-10s %4d %7.1f%% %10.2f %10.2f %12.0f %9.2f %6d" % (
            r["dataset"], r["n"], 100 * r["accuracy"], r["mean_tool_calls"], r["mean_requests"],
            r["mean_input_tokens"], r["mean_wall_s"], r["errors"]))


if __name__ == "__main__":
    main()
