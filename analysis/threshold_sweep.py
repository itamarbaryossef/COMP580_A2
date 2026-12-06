"""Offline replay of task-level reuse at many thresholds (no model calls).

For each dataset and threshold, the incoming stream is replayed in seq order through
TaskReusePolicy. A reused answer costs nothing but the lookup and is graded by the dataset's
verify.py; a task that is not reused takes its row from the baseline run (its cost, its verdict,
and -- when it passed -- its answer is indexed, exactly as the live run would). "auto" is the
threshold calibrated from history.

    python3 analysis/threshold_sweep.py            # -> results/threshold_sweep.csv
"""

import argparse
import csv
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import policy  # noqa: E402

THRESHOLDS = ["auto"] + [round(0.1 * i, 1) for i in range(11)]
FIELDS = ["dataset", "threshold", "tau", "n", "reused", "wrong_reuses", "accuracy", "tool_calls",
          "requests", "input_tokens", "wall_s", "overhead_s", "baseline_accuracy",
          "baseline_input_tokens"]


def replay(dataset, threshold, baseline):
    dataset_dir = os.path.join(policy.DATA_ROOT, dataset)
    grade = policy.load_grader(dataset_dir, dataset)
    reuse = policy.TaskReusePolicy(dataset, os.path.join(dataset_dir, "env"),
                                   None if threshold == "auto" else threshold)
    out = dict.fromkeys(["reused", "wrong_reuses", "passed", "tool_calls", "requests",
                         "input_tokens", "wall_s", "overhead_s"], 0)
    tasks = policy.load_tasks(dataset_dir)
    for _, task in tasks:
        start = time.perf_counter()
        answer, _ = reuse.lookup(task)
        lookup_s = time.perf_counter() - start
        if answer is not None:
            passed = policy.grade_answer(grade, task["tid"], answer)[0]
            out["reused"] += 1
            out["wrong_reuses"] += not passed
            cost = {"tool_calls": 0, "requests": 0, "input_tokens": 0, "wall_s": lookup_s}
        else:
            row = baseline[task["tid"]]
            passed, answer = row["pass"], row["answer"]
            cost = {k: row[k] for k in ("tool_calls", "requests", "input_tokens")}
            cost["wall_s"] = row["wall_s"] + lookup_s
        if passed:
            reuse.add(task["tid"], task, answer)
        out["passed"] += passed
        out["overhead_s"] += lookup_s
        for k, v in cost.items():
            out[k] += v
    n = len(tasks)
    return {"dataset": dataset, "threshold": threshold, "tau": reuse.threshold, "n": n,
            "reused": out["reused"], "wrong_reuses": out["wrong_reuses"],
            "accuracy": round(out["passed"] / n, 4),
            **{k: round(out[k], 4) for k in ("tool_calls", "requests", "input_tokens",
                                             "wall_s", "overhead_s")},
            "baseline_accuracy": round(sum(r["pass"] for r in baseline.values()) / n, 4),
            "baseline_input_tokens": sum(r["input_tokens"] for r in baseline.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=policy.RESULTS_ROOT,
                        help="results directory to read and write (default: results/)")
    policy.RESULTS_ROOT = os.path.abspath(parser.parse_args().results)
    rows = []
    for dataset in policy.DATASETS8:
        baseline = {r["tid"]: r for r in policy.load_rows(
            os.path.join(policy.RESULTS_ROOT, "baseline", dataset + ".jsonl"))}
        for threshold in THRESHOLDS:
            r = replay(dataset, threshold, baseline)
            rows.append(r)
            print("%-10s tau=%-5s reused=%2d wrong=%2d acc=%.3f (base %.3f) tokens=%.1fM (base %.1fM)" % (
                dataset, r["tau"], r["reused"], r["wrong_reuses"], r["accuracy"],
                r["baseline_accuracy"], r["input_tokens"] / 1e6, r["baseline_input_tokens"] / 1e6))
    with open(os.path.join(policy.RESULTS_ROOT, "threshold_sweep.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
